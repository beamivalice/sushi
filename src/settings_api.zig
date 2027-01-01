//! `GET/POST /v1/settings`: the settings file (`~/.sushi/model-settings.json`) as the web UI edits it. Server-wide keys
//! live under its `"server"` object, a model's under its absolute path (or `org/name` for a Hugging Face cache snapshot). A launch flag outranks the file, so a key
//! a flag pins is reported locked; the file still takes the write, for the next start without that flag.
const std = @import("std");
const io_util = @import("io_util.zig");
const http = @import("http.zig");
const log = @import("log.zig");
const model_settings = @import("model_settings.zig");
const tp = @import("tp_types.zig");
const bias_auto_mod = @import("expert_stream_types.zig").bias_auto;
const expert_plan = @import("expert_plan_types.zig");
const settings_schema = @import("settings_schema.zig");
const json_text = @import("text/json_text.zig");
const JsonWriter = json_text.JsonWriter;
const sched_policy = @import("sched_policy.zig");
const scheduler = @import("scheduler/state.zig");
const default_port = @import("default_port.zig");
const model_registry_mod = @import("model_registry.zig");
const disk_placement = @import("disk_placement_client.zig");
const http_conn = @import("http_conn.zig");
const bills_policy = @import("billing/policy.zig");
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const arch_flags = @import("arch/flags.zig");
const arch_handle = @import("arch/handle.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const static_bill = @import("billing/static_bill.zig");
const prefix_arch = @import("arch/prefix.zig");
const prefix_cache_mod = @import("prefix_cache_client.zig");
const kv_disk_cache = @import("kv_disk_client.zig");
const trunk_mod = @import("trunk.zig");
const model_discovery = @import("model_discovery.zig");
const expert_quant = @import("expert_quant.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const arch_config = @import("arch/config.zig");
const arch_kv_offload = @import("arch/kv_offload.zig");
const model_load = @import("model_load/settings.zig");
const split = @import("unit_split.zig");
const mlb_call = @import("model_load_billing_call.zig");
const models_api = @import("models_api.zig");
const request_policy = @import("request_policy.zig");
const chat = @import("text_chat.zig").chat;
const kv_quant_mod = @import("kv_quant.zig");
const effort_mod = @import("effort.zig");
const bills_machine = @import("billing/machine.zig");
const prefix_policy = @import("prefix_policy.zig");
const settings_resolve = @import("settings_resolve.zig");
const loop_spec = @import("loop_spec.zig");
const loop_catalog = @import("loop_catalog.zig");
const host_call = @import("host_http_call.zig");
const status_mod = @import("status.zig");
const script_ban = @import("text_chat.zig").script_ban;
const kv_offload_types = @import("kv_offload/types.zig");
const expectError = @import("test_expect.zig").expectError;

const Edit = model_settings.Edit;

/// A running SSD tier as the inference thread last published it.
pub const TierView = struct { cap_bytes: u64, used_bytes: u64 };

/// Per-model SSD KV-offload byte rates so the WebUI can live-calculate SSD spill for any `(ctx_size, kv_quant, mtp, max_concurrent)`.
pub const KvOffloadRates = struct {
    supported: bool = false,
    bpt_16: u64 = 0,
    bpt_8: u64 = 0,
    bpt_6: u64 = 0,
    bpt_4: u64 = 0,
    mtp_bpt_16: u64 = 0,
    slab_bytes: u64 = 0,
};

/// Live streaming budget breakdown for a ready streamed model (`GET /v1/settings` `models[].streaming_plan`).
pub const StreamingPlanView = struct {
    resident: bool,
    slots_per_layer: u16,
    total_experts: u32,
    weights_cache_bytes: u64,
    expert_cache_bytes: u64,
    serving_bytes: u64,
    total_budget_bytes: u64,
    prefill_chunk: u32,
    context_tokens: u32,
};

pub const ModelRow = struct {
    id: []const u8,
    path: []const u8,
    state: []const u8,
    bytes: ?u64,
    /// What the key gates and value limits read (`model_settings.limit`).
    fit: model_settings.Fit = .{ .arch = "", .streams_experts = false, .has_vision = false },
    /// A stub's discovery found every shard its expert index names.
    index_complete: bool = false,
    /// The file values a ready model's load stamped; null for a model that is not loaded.
    loaded: ?model_settings.Override = null,
    /// What each key resolves to with no flag and no file value, for a ready model; a null field = not knowable.
    defaults: ?model_settings.Override = null,
    tier: ?TierView = null,
    /// The RoPE the pack's own config.json declares; `native` 0 = not read.
    rope: model_discovery.RopeFacts = .{},
    /// True when discovered from the opt-in Hugging Face Hub cache (read-only for adapter installs).
    from_hf_cache: bool = false,
    /// Backbone geometry for official loop adapter catalog matching (0 = unknown).
    num_hidden_layers: u32 = 0,
    hidden_size: u32 = 0,
    /// Arch-neutral looped-decoder status for this model (loaded or stub).
    loop: models_api.LoopProps = .{},
    /// SSD KV-offload bytes-per-token rates for this model (zeroed when unsupported).
    kv_offload: KvOffloadRates = .{},
    /// Live streaming budget breakdown for a ready streamed model (null for resident or unloaded models).
    streaming_plan: ?StreamingPlanView = null,
    /// Known dynamic vision attach footprint (or resident vision tower bytes) for `limits.vision_dynamic.attach_bytes`.
    vision_attach_bytes: u64 = 0,
};

pub const ServerView = struct {
    default_models_dir: []const u8,
    boot_roots: []const []const u8,
    /// Resolved Hugging Face Hub cache path (`HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`), or null.
    hf_cache_dir: ?[]const u8 = null,
    /// The server-wide SSD ask, which loads without a number of their own start from.
    ask_bytes: u64,
    /// The server-wide RAM prefix cache ask (0 = off by default).
    ram_ask_bytes: u64 = 0,
    /// `--think <word>`, which pins each family's default word it binds.
    think: ?effort_mod.Effort = null,
    /// This Mac's RAM and the `iogpu.wired_limit_mb` this process read at start, in bytes (0 = unknown / undeclared).
    total_ram: u64 = 0,
    wired_in_use: u64 = 0,
    wire_now: bills_machine.WireLimits = .{},
    /// Workspace root passed via `--mcp-root` or auto-resolved (null when unset).
    mcp_root: ?[]const u8 = null,
    /// Resolved built-in default MCP workspace root (`<home>/.sushi/workspace`, or `""` when HOME is unset).
    default_workspace_root: []const u8 = "",
    /// True when the loopback HTTP MCP listener / Board is actively running in this server process.
    board_active: bool = false,
    /// Resolved live SSD KV-offload directory and its probed free/usable bytes (after the 4 GiB reserve).
    kv_offload_dir: ?[]const u8 = null,
    kv_offload_free_bytes: ?u64 = null,
    kv_offload_avail_bytes: ?u64 = null,
};

/// The file value of one key as a JSON value, or null when the file had none.
fn overrideValue(o: model_settings.Override, name: []const u8) ?std.json.Value {
    inline for (@typeInfo(model_settings.Override).@"struct".field_names) |fname| {
        if (comptime settings_schema.findByStructField(&model_settings.model_keys, fname)) |spec| {
            if (std.mem.eql(u8, name, spec.name)) {
                const val = @field(o, fname) orelse return null;
                const V = @TypeOf(val);
                if (comptime std.mem.eql(u8, spec.name, "memory_budget_gb") or std.mem.eql(u8, spec.name, "weight_budget_gb") or std.mem.eql(u8, spec.name, "prefix_cache_mem_gb")) {
                    return model_settings.tenthsJsonValue(val);
                } else if (comptime std.mem.eql(u8, spec.name, "yarn_factor")) {
                    return .{ .string = switch (val) {
                        1 => "1",
                        2 => "2",
                        else => "4",
                    } };
                } else if (comptime std.mem.eql(u8, spec.name, "temperature") or std.mem.eql(u8, spec.name, "top_p")) {
                    return if (@floor(val) == val and val >= 0 and val <= 2) .{ .integer = @intFromFloat(val) } else .{ .float = val };
                } else if (comptime std.mem.eql(u8, spec.name, "loop_cd_omega")) {
                    return if (@floor(val) == val and val >= 0 and val <= loop_spec.max_cd_omega) .{ .integer = @intFromFloat(val) } else .{ .float = val };
                } else if (comptime std.mem.eql(u8, spec.name, "loop_exit_cos")) {
                    return if (@floor(val) == val and val >= loop_spec.min_exit_cos and val <= loop_spec.max_exit_cos) .{ .integer = @intFromFloat(val) } else .{ .float = val };
                } else if (comptime V == bool) {
                    return .{ .bool = val };
                } else if (comptime V == model_settings.ExpertCacheBias) {
                    return val.toJsonValue();
                } else if (comptime V == model_settings.SsdPrefetchMode) {
                    return model_settings.ssdPrefetchJsonValue(val);
                } else if (comptime V == kv_quant_mod.KVQuantConfig) {
                    return .{ .string = val.wireName() };
                } else if (comptime V == loop_spec.CdRef or V == @import("flag_value.zig").EngramRows) {
                    return .{ .string = @tagName(val) };
                } else {
                    return .{ .integer = @intCast(val) };
                }
            }
        }
    }
    return null;
}

/// The settings a ready model's load stamped on its config.
fn loadedWith(config: *const model_mod.ModelConfig) model_settings.Override {
    const o: model_settings.Override = .{
        .ctx_size = if (config.overrides.ctx > 0) config.overrides.ctx else null,
        .kv_quant = config.overrides.kv_quant,
        .mtp = config.overrides.mtp,
        .memory_budget_gb = if (config.overrides.memory_budget_tenths > 0) config.overrides.memory_budget_tenths else null,
        .weight_budget_gb = if (config.overrides.weight_budget_tenths > 0) config.overrides.weight_budget_tenths else null,
        .ssd_budget_gb = if (config.overrides.ssd_budget_gb > 0) config.overrides.ssd_budget_gb else null,
        .ssd_prefetch = config.overrides.ssd_prefetch,
        .engram_cache_rows = config.overrides.engram_cache_rows,
        .engram_resident_scales = config.overrides.engram_resident_scales,
        .preserve_thinking = config.overrides.preserve_thinking,
        .vision = config.overrides.vision,
        .vision_dynamic = config.overrides.vision_dynamic,
        .max_tokens = config.overrides.max_tokens,
        .temperature = config.overrides.temperature,
        .top_p = config.overrides.top_p,
        .top_k = config.overrides.top_k,
        .yarn_factor = config.overrides.yarn_factor,
        .expert_cache_bias = config.overrides.expert_cache_bias,
        .prefill_chunk_max = config.overrides.prefill_chunk_max,
        .prefill_chunk_min = config.overrides.prefill_chunk_min,
        .max_concurrent = config.overrides.max_concurrent,
        .max_kv_tokens = config.overrides.max_kv_tokens,
        .prefix_cache_disk_gb = config.prefix_cache.modelDiskGbOr(config.overrides.prefix_cache_disk_gb),
        .prefix_cache_mem_tenths = config.overrides.prefix_cache_mem_tenths,
        .loop = config.overrides.loop,
        .loop_depth = config.overrides.loop_depth,
        .loop_cd_omega = config.overrides.loop_cd_omega,
        .loop_cd_ref = config.overrides.loop_cd_ref,
        .loop_exit_cos = config.overrides.loop_exit_cos,
    };
    return o;
}

/// What a loaded model's keys resolve to when the file and the launch flags say nothing, read from the loader's own
/// resolvers on a config with its overrides cleared. `ctx_size` and `ssd_budget_gb` stay null: they are measured at load.
/// Format-clean an f32 pack default into f64: print the f32 short, parse as f64,
/// so 0.6 serializes as 0.6 instead of the f32->f64 drift 0.6000000238418579.
fn cleanF64FromF32(v: f32) f64 {
    const clean: f32 = if (v == 0) 0.0 else v;
    var buf: [64]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{clean}) catch return @floatCast(clean);
    const parsed = std.fmt.parseFloat(f64, text) catch @as(f64, @floatCast(clean));
    return if (parsed == 0) 0.0 else parsed;
}

pub fn resolvedDefaults(config: *const model_mod.ModelConfig) model_settings.Override {
    var bare = config.snapshot();
    model_load.applyModelSettings(&bare, .{});
    bare.ssd_prefetch = null;
    var o: model_settings.Override = .{
        .kv_quant = bills_policy.kvCacheForLaunch(&bare, null).config,
        .mtp = model_load.mtpChoiceFor(null, &bare).on,
        .ssd_prefetch = bare.ssdPrefetchMode(),
        .preserve_thinking = model_settings.default_preserve_thinking,
        .vision = model_settings.VisionChoice.resolve(null, null, model_load.visionDefaultOn(&bare, bare.expert_streaming)).on,
        .vision_dynamic = arch_config.fact(&bare, "vision_dynamic_default"),
        .max_tokens = request_policy.filledMaxTokensWith(0, bare.defaultMaxTokens()),
        .temperature = cleanF64FromF32(bare.gen_temperature orelse 1.0),
        .top_p = cleanF64FromF32(bare.gen_top_p orelse 1.0),
        .top_k = bare.gen_top_k orelse 0,
        .expert_cache_bias = .off,
        .loop = false,
        .loop_cd_omega = 0,
        .loop_cd_ref = .prev,
        .loop_exit_cos = 1,
    };
    const widest = settings_resolve.defaultChunkMax(&bare);
    o.prefill_chunk_max = widest;
    o.prefill_chunk_min = settings_resolve.defaultChunkMin(widest);
    o.max_concurrent = bare.max_concurrent;
    o.max_kv_tokens = bare.max_kv_tokens;
    const bare_disk = bare.prefix_cache.diskAsk();
    o.prefix_cache_disk_gb = switch (bare_disk.mode) {
        .off => 0,
        .auto, .cap => blk: {
            const b = bare_disk.bytes;
            // A cap the key cannot hold saturates at its widest, never traps on the cast.
            break :blk if (b >= (1 << 30)) @intCast(@min(b >> 30, std.math.maxInt(u32))) else null;
        },
    };
    o.prefix_cache_mem_tenths = if (!bare.prefix_cache.plan.ram.enabled)
        0
    else if (runtime_state.shared().prefix_cache_mem_flag == null)
        server_state.serverRamCacheTenths()
    else blk: {
        const tenths_u64 = (bare.prefix_cache.plan.ram.bytes * 10 + (1 << 29)) >> 30;
        break :blk @intCast(@min(@as(u64, 5120), @max(@as(u64, 1), tenths_u64)));
    };
    return o;
}

fn writeSpec(jw: *JsonWriter, spec: model_settings.KeySpec) !void {
    try jw.beginObject();
    try jw.fieldStr("name", spec.name);
    try jw.fieldStr("type", @tagName(spec.kind));
    if (!spec.reaches_load) try jw.fieldBool("reaches_load", false);
    switch (spec.kind) {
        .int, .number => {
            try jw.fieldFloat("min", spec.min);
            try jw.fieldFloat("max", spec.max);
            if (spec.min_exclusive) try jw.fieldBool("min_exclusive", true);
            if (spec.max_decimals) |d| try jw.fieldInt("max_decimals", d);
        },
        .choice => if (spec.choices.len > 0) {
            try jw.fieldValue("choices", spec.choices);
            if (spec.allow_number or spec.allow_int) {
                try jw.fieldFloat("min", spec.min);
                try jw.fieldFloat("max", spec.max);
            }
            if (spec.allow_int) try jw.fieldBool("allow_int", true);
        } else try jw.fieldBool("path", true),
        .bool, .string => {},
    }
    try jw.endObject();
}

/// One key's state: the file's value (if the loader would read it), the flag pinning it, and which wins.
fn writeKey(jw: *JsonWriter, spec: model_settings.KeySpec, file_value: ?std.json.Value, lock: ?*const model_settings.Lock) !void {
    const valid = if (file_value) |v| (if (model_settings.validate(spec, v)) true else |_| false) else false;
    const pinned = if (lock) |l| l.set else false;
    try jw.beginObject();
    if (valid) try jw.fieldValue("file", model_settings.canonicalValue(spec, file_value.?)) else try jw.fieldNull("file");
    if (pinned) try jw.fieldStr("flag", lock.?.text()) else try jw.fieldNull("flag");
    try jw.fieldStr("source", if (pinned) "flag" else if (valid) "file" else "default");
    try jw.fieldBool("locked", pinned);
    // A saved value the loader ignores is named where the person sets it: the key, the value and what the key takes.
    if (file_value) |v| if (!valid and v != .null) {
        var expected_buf: [160]u8 = undefined;
        try jw.beginObjectField("invalid");
        try jw.fieldStr("key", spec.name);
        try jw.fieldValue("value", v);
        try jw.fieldStr("expected", model_settings.expectedText(&expected_buf, spec));
        try jw.endObject();
    };
    try jw.endObject();
}

/// What a model's keys may be set to, for every key with a constraint: `disabled` (the key does nothing), `choices` (the
/// subset it stores), `max` and `unset` (keys that must stay unset), each with a `why`.
fn writeLimits(jw: *JsonWriter, fit: model_settings.Fit, vision_attach_bytes: u64) !void {
    try jw.beginObject();
    for (model_settings.model_keys) |k| {
        const l = model_settings.limit(k.name, fit);
        var kept: [8][]const u8 = undefined;
        var n_kept: usize = 0;
        for (k.choices) |c| {
            const allowed = model_settings.choiceAllowed(k.name, c, fit) and
                !(std.mem.eql(u8, k.name, "prefill_chunk_min") and l.max > 0 and (std.fmt.parseInt(u32, c, 10) catch 0) > l.max);
            if (allowed and n_kept < kept.len) {
                kept[n_kept] = c;
                n_kept += 1;
            }
        }
        const narrowed = k.choices.len > 0 and n_kept < k.choices.len;
        const rows = fit.has_engram and std.mem.eql(u8, k.name, "engram_cache_rows");
        const scales = fit.has_engram_scales and std.mem.eql(u8, k.name, "engram_resident_scales");
        const dyn_attach = fit.has_vision and vision_attach_bytes > 0 and std.mem.eql(u8, k.name, "vision_dynamic");
        if (l.isEmpty() and !narrowed and !rows and !scales and !dyn_attach) continue;
        try jw.beginObjectField(k.name);
        const geo = fit.engram_geometry;
        if (rows) {
            if (fit.has_engram_scales) {
                try jw.beginObjectField("auto_scales");
                for (kept[0..n_kept]) |choice| {
                    const cap = @import("flag_value.zig").EngramRows.parse(choice).?.value().?;
                    try jw.fieldBool(choice, geo.autoScales(cap));
                }
                try jw.endObject();
            }
            for ([_]bool{ true, false }) |resident| {
                if (!resident and !fit.has_engram_scales) continue;
                try jw.beginObjectField(if (resident) "bytes" else "disk_bytes");
                try jw.fieldInt("auto", geo.bytes(geo.auto_rows, resident));
                for (kept[0..n_kept]) |choice| {
                    const cap = @import("flag_value.zig").EngramRows.parse(choice).?.value().?;
                    try jw.fieldInt(choice, geo.bytes(cap, resident));
                }
                try jw.endObject();
            }
        }
        if (scales) {
            try jw.fieldInt("on_bytes", geo.scale_bytes);
            try jw.fieldBool("auto_on", geo.autoScales(geo.auto_rows));
        }
        if (dyn_attach) {
            try jw.fieldInt("attach_bytes", vision_attach_bytes);
        }
        if (l.disabled) try jw.fieldBool("disabled", true);
        if (narrowed) try jw.fieldValue("choices", kept[0..n_kept]);
        if (l.max > 0) try jw.fieldInt("max", l.max);
        if (l.unset.len > 0) try jw.fieldValue("unset", l.unset);
        var buf: [96]u8 = undefined;
        const why = if (l.why.len > 0) l.why else if (l.max > 0) model_settings.maxWhyFor(&buf, k.name, l.max) else model_settings.narrowedWhy(k.name);
        if (!rows and !scales and !dyn_attach) try jw.fieldStr("why", why);
        try jw.endObject();
    }
    try jw.endObject();
}

const port_applies = "the next start; a running server keeps its port";

fn writeLockMeta(jw: *JsonWriter, lock: *const model_settings.Lock, has_file: bool) !void {
    if (lock.set) try jw.fieldStr("flag", lock.text()) else try jw.fieldNull("flag");
    try jw.fieldStr("source", if (lock.set) "flag" else if (has_file) "file" else "default");
    try jw.fieldBool("locked", lock.set);
}

/// A server-wide on/off key: the file's value, the pinning flag, and the default it falls back to.
fn writeToggle(jw: *JsonWriter, name: []const u8, file: ?bool, lock: *const model_settings.Lock, default: bool) !void {
    try jw.beginObjectField(name);
    try jw.fieldValue("file", file);
    if (lock.set) try jw.fieldStr("flag", lock.text()) else try jw.fieldNull("flag");
    try jw.fieldBool("default", default);
    try jw.fieldStr("source", if (lock.set) "flag" else if (file != null) "file" else "default");
    try jw.fieldBool("locked", lock.set);
    try jw.fieldStr("applies", "applies at once");
    try jw.endObject();
}

fn writeRow(jw: *JsonWriter, r: effort_mod.Row) !void {
    try jw.beginObject();
    try jw.fieldBool("offered", r.offered);
    switch (r.sends) {
        .none => try jw.fieldNull("sends"),
        .word => |x| try jw.fieldStr("sends", @tagName(x)),
        .scale => |n| try jw.fieldInt("sends", n),
    }
    try jw.fieldValue("cap", r.cap);
    try jw.fieldOptStr("fold_to", if (r.fold_to) |f| @tagName(f) else null);
    try jw.endObject();
}

/// The three wire limits now, the GPU limit this process uses, and the one command that sets the standard one
/// (all three limits, `bills_machine.wireLimitsCommand`).
fn writeGpuLimit(jw: *JsonWriter, view: ServerView) !void {
    const standard = bills_machine.standardWiredLimitMb(view.total_ram);
    if (standard == 0) return jw.fieldNull("gpu_limit");
    var cmd: [192]u8 = undefined;
    const now = view.wire_now;
    try jw.beginObjectField("gpu_limit");
    try jw.fieldInt("total_ram_bytes", view.total_ram);
    try jw.fieldInt("iogpu_mb", now.iogpu_mb);
    try jw.fieldInt("global_user_wire_bytes", now.global_user_bytes);
    try jw.fieldInt("user_wire_bytes", now.user_bytes);
    try jw.fieldInt("in_use_mb", view.wired_in_use >> 20);
    try jw.fieldInt("standard_mb", standard);
    try jw.fieldStr("command", bills_machine.wireLimitsCommand(&cmd, standard));
    try jw.fieldStr("applies", "run it in Terminal, then restart sushi: the limit is read at start, and macOS resets it at reboot");
    try jw.endObject();
}

/// True iff `f`'s architecture chat vtable is registered at runtime (guards `-Dunits=true -Darchs=<subset>`
/// where `server_api.o` compiles with all archs in `effort_mod.families` while the link root registers a subset).
fn familyRegistered(f: effort_mod.Family) bool {
    return effort_mod.isRegistered(f);
}

/// The effort tables as the page edits them: per family the built-in row, the stored fields and the served row, the
/// default word and the `--think` that pins it. Read from the served tables, so a save shows at once.
fn writeEffort(jw: *JsonWriter, view: ServerView) !void {
    return writeEffortWith(jw, view, familyRegistered);
}

fn writeEffortWith(jw: *JsonWriter, view: ServerView, is_registered: *const fn (effort_mod.Family) bool) !void {
    try jw.beginObjectField("effort");
    try jw.fieldStr("applies", "applies at once");
    try jw.beginArrayField("families");
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    for (effort_mod.families) |f| {
        if (!is_registered(f)) continue;
        const edits = effort_mod.publishedEdits(f);
        const b = effort_mod.builtin(f);
        const t = effort_mod.merge(f, edits);
        try jw.beginObject();
        try jw.fieldStr("family", @tagName(f));
        try jw.beginObjectField("sends");
        if (f.takesScale()) {
            try jw.fieldStr("kind", "scale");
            try jw.fieldInt("min", @as(u32, 1));
            try jw.fieldInt("max", @as(u32, 100));
            try jw.beginObjectField("presets");
            for (f.spec().presets) |p| try jw.fieldInt(@tagName(p.word), p.value);
            try jw.endObject();
        } else {
            try jw.fieldStr("kind", "word");
            try jw.beginArrayField("choices");
            for (f.sendsWords()) |x| try jw.elemStr(@tagName(x));
            try jw.endArray();
        }
        try jw.endObject();
        const flag_arm: ?effort_mod.EffortArm = if (view.think) |e| blk: {
            const arms = t.offeredArms();
            break :blk effort_mod.armForWord(arms.slice(), @tagName(e));
        } else null;
        try jw.fieldBool("off_offerable", f.offOfferable());
        try jw.beginObjectField("default");
        try jw.fieldStr("builtin", @tagName(b.default));
        try jw.fieldOptStr("file", if (edits.default) |d| @tagName(d) else null);
        try jw.fieldStr("value", @tagName(if (flag_arm) |a| a.effort else t.default));
        if (flag_arm != null) {
            try jw.fieldPrintStr("flag", "--think {s}", .{@tagName(view.think.?)});
        } else try jw.fieldNull("flag");
        try jw.fieldBool("locked", flag_arm != null);
        try jw.fieldStr("source", if (flag_arm != null) "flag" else if (edits.default != null) "file" else "default");
        try jw.endObject();
        try jw.beginArrayField("rows");
        for (effort_mod.table_words, 0..) |word, i| {
            try jw.beginObject();
            try jw.fieldStr("word", @tagName(word));
            try jw.key("builtin");
            try writeRow(jw, b.rows[i]);
            if (edits.rows[i].isEmpty()) {
                try jw.fieldNull("file");
            } else {
                try jw.fieldValue("file", try effort_mod.rowJson(arena_state.allocator(), f, edits.rows[i]));
            }
            try jw.key("value");
            try writeRow(jw, t.rows[i]);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();
}

pub fn render(
    allocator: std.mem.Allocator,
    file_path: []const u8,
    file: *const model_settings.Settings,
    rows: []const ModelRow,
    locks: *const model_settings.LaunchLocks,
    view: ServerView,
) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    _ = try json_text.writeAllocating(&out, .{ file_path, file, rows, locks, view }, struct {
        fn build(
            jw: *JsonWriter,
            path_arg: []const u8,
            file_arg: *const model_settings.Settings,
            rows_arg: []const ModelRow,
            locks_arg: *const model_settings.LaunchLocks,
            view_arg: ServerView,
        ) (std.Io.Writer.Error || std.mem.Allocator.Error)!void {
            try jw.beginObject();
            try jw.fieldStr("file", path_arg);
            try jw.beginArrayField("model_keys");
            for (model_settings.model_keys) |k| try writeSpec(jw, k);
            try jw.endArray();
            try jw.fieldStr("applies", "next load of the model");

            const srv = model_settings.server(file_arg);
            try jw.beginObjectField("server");

            try jw.beginObjectField("models_dir");
            try jw.fieldStr("default", view_arg.default_models_dir);
            try jw.fieldValue("boot_roots", view_arg.boot_roots);
            try jw.fieldOptStr("file", srv.models_dir);
            try writeLockMeta(jw, &locks_arg.models_dir, srv.models_dir != null);
            try jw.fieldStr("applies", "models are rescanned at once; the next start discovers from it");
            try jw.endObject();

            try jw.beginObjectField("prefix_cache_disk_gb");
            try jw.fieldOptInt("file", srv.prefix_cache_disk_gb);
            try writeLockMeta(jw, &locks_arg.prefix_cache_disk_gb, srv.prefix_cache_disk_gb != null);
            var effective = view_arg.ask_bytes;
            var running = false;
            for (rows_arg) |row| if (row.tier) |t| {
                effective = if (running) @max(effective, t.cap_bytes) else t.cap_bytes;
                running = true;
            };
            try jw.fieldInt("effective_bytes", effective);
            try jw.fieldInt("ask_bytes", view_arg.ask_bytes);
            try jw.fieldInt("default_bytes", disk_placement.DEFAULT_DISK_CAP);
            try jw.beginArrayField("running_tiers");
            for (rows_arg) |row| if (row.tier) |t| {
                try jw.beginObject();
                try jw.fieldStr("model", row.id);
                try jw.fieldInt("cap_bytes", t.cap_bytes);
                try jw.fieldInt("used_bytes", t.used_bytes);
                try jw.endObject();
            };
            try jw.endArray();
            try jw.fieldStr("applies", "a running tier takes a new size at once and evicts down to it; 0 (off) and removing the key apply at the next load");
            try jw.endObject();

            try jw.beginObjectField("prefix_cache_mem_gb");
            try jw.fieldValue("file", if (srv.prefix_cache_mem_tenths) |t| model_settings.tenthsJsonValue(t) else @as(?std.json.Value, null));
            try writeLockMeta(jw, &locks_arg.prefix_cache_mem_gb, srv.prefix_cache_mem_tenths != null);
            try jw.fieldInt("ask_bytes", view_arg.ram_ask_bytes);
            try jw.fieldInt("default_bytes", @as(u32, 0));
            try jw.fieldInt("min", @as(u32, 0));
            try jw.fieldInt("max", @as(u32, 512));
            try jw.fieldInt("max_decimals", @as(u32, 1));
            try jw.fieldStr("applies", "applies at each model's next load; a model's own value outranks it");
            try jw.endObject();

            try writeToggle(jw, "update_check", srv.update_check, &locks_arg.update_check, true);
            try writeToggle(jw, "pack_update_check", srv.pack_update_check, &locks_arg.pack_update_check, true);
            try writeToggle(jw, "skip_mem_preflight", srv.skip_mem_preflight, &locks_arg.skip_mem_preflight, false);
            try writeToggle(jw, "continue_after_thought", srv.continue_after_thought, &locks_arg.continue_after_thought, true);

            try jw.beginObjectField("hf_cache");
            try jw.fieldValue("file", srv.hf_cache);
            if (locks_arg.hf_cache.set) try jw.fieldStr("flag", locks_arg.hf_cache.text()) else try jw.fieldNull("flag");
            try jw.fieldOptStr("path", view_arg.hf_cache_dir);
            try jw.fieldBool("default", false);
            try jw.fieldStr("source", if (locks_arg.hf_cache.set) "flag" else if (srv.hf_cache != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.hf_cache.set);
            try jw.fieldStr("applies", "models are rescanned at once");
            try jw.endObject();

            try jw.beginObjectField("max_request_mb");
            try jw.fieldOptInt("file", srv.max_request_mb);
            try jw.fieldInt("default", model_settings.default_max_request_mb);
            try jw.fieldInt("min", @as(u32, 1));
            try jw.fieldInt("max", model_settings.max_request_mb_limit);
            try jw.fieldStr("source", if (srv.max_request_mb != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies at once to new requests; uploads already in progress keep their limit");
            try jw.endObject();

            try jw.beginObjectField("download_connections");
            try jw.fieldOptInt("file", srv.download_connections);
            try jw.fieldInt("default", model_settings.default_download_connections);
            try jw.fieldInt("min", model_settings.min_download_connections);
            try jw.fieldInt("max", model_settings.max_download_connections);
            try jw.fieldStr("source", if (srv.download_connections != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies to new and queued downloads");
            try jw.endObject();

            try jw.beginObjectField("wired_margin_gib");
            try jw.fieldOptInt("file", srv.wired_margin_gib);
            if (locks_arg.wired_margin_gib.set) try jw.fieldStr("flag", locks_arg.wired_margin_gib.text()) else try jw.fieldNull("flag");
            try jw.fieldInt("default", model_settings.default_wired_margin_gib);
            try jw.fieldInt("min", model_settings.wired_margin_gib_min);
            try jw.fieldInt("max", model_settings.wired_margin_gib_max);
            try jw.fieldStr("source", if (locks_arg.wired_margin_gib.set) "flag" else if (srv.wired_margin_gib != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.wired_margin_gib.set);
            try jw.fieldStr("applies", if (locks_arg.wired_margin_gib.set) wired_margin_flag_applies else wired_margin_applies);
            try jw.endObject();

            try jw.beginObjectField("max_concurrent");
            try jw.fieldOptInt("file", srv.max_concurrent);
            if (locks_arg.max_concurrent.set) try jw.fieldStr("flag", locks_arg.max_concurrent.text()) else try jw.fieldNull("flag");
            try jw.fieldInt("default", default_max_concurrent);
            try jw.fieldInt("min", @as(u32, 1));
            try jw.fieldInt("max", sched_policy.MAX_BATCH_GROUP);
            try jw.fieldStr("source", if (locks_arg.max_concurrent.set) "flag" else if (srv.max_concurrent != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.max_concurrent.set);
            try jw.fieldStr("applies", if (locks_arg.max_concurrent.set) max_concurrent_flag_applies else max_concurrent_applies);
            try jw.endObject();

            try jw.beginObjectField("ban_script");
            try jw.fieldOptStr("file", if (srv.ban_script) |s| s.wireName() else null);
            if (locks_arg.ban_script.set) try jw.fieldStr("flag", locks_arg.ban_script.text()) else try jw.fieldNull("flag");
            try jw.fieldStr("default", script_ban.Script.off.wireName());
            try jw.beginArrayField("choices");
            for (script_ban.Script.choices) |c| try jw.elemStr(c);
            try jw.endArray();
            try jw.fieldStr("source", if (locks_arg.ban_script.set) "flag" else if (srv.ban_script != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.ban_script.set);
            try jw.fieldStr("applies", if (locks_arg.ban_script.set) ban_script_flag_applies else ban_script_applies);
            try jw.endObject();

            try jw.beginObjectField("kv_offload");
            try jw.fieldOptStr("file", if (srv.kv_offload) |m| @tagName(m) else null);
            if (locks_arg.kv_offload.set) try jw.fieldStr("flag", locks_arg.kv_offload.text()) else try jw.fieldNull("flag");
            try jw.fieldStr("default", @tagName(kv_offload_types.Mode.off));
            try jw.beginArrayField("choices");
            for (settings_schema.kv_offload_mode_choices) |c| try jw.elemStr(c);
            try jw.endArray();
            try jw.fieldStr("source", if (locks_arg.kv_offload.set) "flag" else if (srv.kv_offload != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.kv_offload.set);
            try jw.fieldStr("applies", if (locks_arg.kv_offload.set) kv_offload_flag_applies else kv_offload_applies);
            if (view_arg.kv_offload_dir) |d| try jw.fieldStr("dir", d);
            if (view_arg.kv_offload_free_bytes) |f| try jw.fieldInt("free_bytes", f);
            if (view_arg.kv_offload_avail_bytes) |a| try jw.fieldInt("avail_bytes", a);
            try jw.endObject();

            try jw.beginObjectField("kv_offload_dir");
            try jw.fieldOptStr("file", srv.kv_offload_dir);
            try writeLockMeta(jw, &locks_arg.kv_offload_dir, srv.kv_offload_dir != null);
            try jw.fieldStr("applies", if (locks_arg.kv_offload_dir.set) kv_offload_flag_applies else kv_offload_applies);
            try jw.endObject();

            try jw.beginObjectField("port");
            try jw.fieldOptInt("file", srv.port);
            if (locks_arg.port.set) try jw.fieldStr("flag", locks_arg.port.text()) else try jw.fieldNull("flag");
            try jw.fieldInt("default", default_port.port);
            try jw.fieldStr("source", if (locks_arg.port.set) "flag" else if (srv.port != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.port.set);
            try jw.fieldStr("applies", port_applies);
            try jw.endObject();

            try jw.beginObjectField("mcp_port");
            try jw.fieldOptInt("file", srv.mcp_port);
            if (locks_arg.mcp_port.set) try jw.fieldStr("flag", locks_arg.mcp_port.text()) else try jw.fieldNull("flag");
            try jw.fieldInt("default", @as(u32, 0));
            try jw.fieldInt("suggested", @as(u32, 12346));
            try jw.fieldInt("min", @as(u32, 0));
            try jw.fieldInt("max", @as(u32, 65535));
            try jw.fieldStr("source", if (locks_arg.mcp_port.set) "flag" else if (srv.mcp_port != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.mcp_port.set);
            try jw.fieldStr("applies", port_applies);
            try jw.endObject();

            try jw.beginObjectField("board");
            try jw.fieldOptStr("mcp_root", view_arg.mcp_root);
            try jw.fieldBool("active", view_arg.board_active);

            const board_enabled_default = (srv.mcp_port orelse 0) > 0;
            try jw.beginObjectField("enabled");
            try jw.fieldValue("file", srv.board.enabled);
            if (locks_arg.mcp_port.set) try jw.fieldStr("flag", locks_arg.mcp_port.text()) else try jw.fieldNull("flag");
            try jw.fieldBool("default", board_enabled_default);
            try jw.fieldBool("active", view_arg.board_active);
            try jw.fieldStr("source", if (locks_arg.mcp_port.set) "flag" else if (srv.board.enabled != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.mcp_port.set);
            try jw.fieldStr("applies", if (locks_arg.mcp_port.set) board_enabled_flag_applies else board_enabled_applies);
            try jw.endObject();

            try jw.beginObjectField("fast_model");
            try jw.fieldOptStr("file", srv.board.fast_model);
            if (locks_arg.fast_model.set) try jw.fieldStr("flag", locks_arg.fast_model.text()) else try jw.fieldNull("flag");
            try jw.fieldNull("default");
            try jw.fieldStr("source", if (locks_arg.fast_model.set) "flag" else if (srv.board.fast_model != null) "file" else "default");
            try jw.fieldBool("locked", locks_arg.fast_model.set);
            try jw.fieldStr("applies", if (locks_arg.fast_model.set) fast_model_flag_applies else "applies at once");
            try jw.endObject();

            const ws_locked = locks_arg.mcp_root.set;
            const ws_flag: ?[]const u8 = if (ws_locked) locks_arg.mcp_root.text() else null;
            try jw.beginObjectField("workspace_root");
            try jw.fieldOptStr("file", srv.board.workspace_root);
            try jw.fieldOptStr("flag", ws_flag);
            try jw.fieldStr("default", view_arg.default_workspace_root);
            try jw.fieldStr("source", if (ws_locked) "flag" else if (srv.board.workspace_root != null) "file" else "default");
            try jw.fieldBool("locked", ws_locked);
            try jw.fieldStr("applies", if (ws_locked) workspace_root_flag_applies else workspace_root_applies);
            try jw.endObject();

            try jw.beginObjectField("default_compact_pct");
            try jw.fieldOptInt("file", srv.board.default_compact_pct);
            try jw.fieldInt("default", model_settings.default_board_compact_pct);
            try jw.fieldInt("min", model_settings.board_compact_pct_min);
            try jw.fieldInt("max", model_settings.board_compact_pct_max);
            try jw.fieldInt("off", @as(u8, 0));
            try jw.fieldStr("source", if (srv.board.default_compact_pct != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies to new workers at once");
            try jw.endObject();

            try jw.beginObjectField("default_max_turns");
            try jw.fieldOptInt("file", srv.board.default_max_turns);
            try jw.fieldInt("default", model_settings.default_board_max_turns);
            try jw.fieldInt("min", model_settings.board_max_turns_min);
            try jw.fieldInt("max", model_settings.board_max_turns_max);
            try jw.fieldStr("source", if (srv.board.default_max_turns != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies to new workers at once");
            try jw.endObject();

            try jw.beginObjectField("thinking_watchdog_chars");
            try jw.fieldOptInt("file", srv.board.thinking_watchdog_chars);
            try jw.fieldInt("default", server_state.default_thinking_watchdog_chars);
            try jw.fieldInt("min", 0);
            try jw.fieldInt("max", settings_schema.board_thinking_watchdog_max);
            try jw.fieldStr("source", if (srv.board.thinking_watchdog_chars != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies on the next worker turn");
            try jw.endObject();

            try jw.beginObjectField("default_access");
            try jw.fieldOptStr("file", if (srv.board.default_access) |a| a.wireName() else null);
            try jw.fieldStr("default", model_settings.default_board_access);
            try jw.fieldValue("choices", model_settings.board_access_choices);
            try jw.fieldStr("source", if (srv.board.default_access != null) "file" else "default");
            try jw.fieldBool("locked", false);
            try jw.fieldStr("applies", "applies to new workers at once");
            try jw.endObject();

            try jw.endObject();

            try jw.endObject();
            try writeEffort(jw, view_arg);
            try writeGpuLimit(jw, view_arg);

            try jw.beginArrayField("models");
            for (rows_arg) |row| {
                try jw.beginObject();
                try jw.fieldStr("id", row.id);
                try jw.fieldStr("path", row.path);
                try jw.fieldStr("state", row.state);
                try jw.fieldBool("from_hf_cache", row.from_hf_cache);
                try jw.fieldOptInt("bytes_on_disk", row.bytes);
                try jw.beginArrayField("keys");
                for (model_settings.model_keys) |k| if (model_settings.applies(k.name, row.fit)) try jw.elemStr(k.name);
                try jw.endArray();
                try jw.key("limits");
                try writeLimits(jw, row.fit, row.vision_attach_bytes);
                if (row.rope.native == 0) {
                    try jw.fieldNull("rope");
                } else {
                    try jw.beginObjectField("rope");
                    try jw.fieldStr("method", if (row.rope.yarn) "yarn" else "native");
                    try jw.fieldInt("factor", row.rope.factor);
                    try jw.fieldInt("native", row.rope.native);
                    try jw.fieldInt("window", row.rope.window);
                    try jw.endObject();
                }
                try jw.key("loop");
                try models_api.writeLoopPropsJson(jw.w, row.loop);
                jw.markValueWritten();
                if (row.kv_offload.supported) {
                    try jw.beginObjectField("kv_offload");
                    try jw.fieldBool("supported", true);
                    try jw.beginObjectField("bytes_per_token");
                    try jw.fieldInt("16", row.kv_offload.bpt_16);
                    try jw.fieldInt("8", row.kv_offload.bpt_8);
                    try jw.fieldInt("6", row.kv_offload.bpt_6);
                    try jw.fieldInt("4", row.kv_offload.bpt_4);
                    try jw.endObject();
                    try jw.fieldInt("mtp_bytes_per_token", row.kv_offload.mtp_bpt_16);
                    try jw.fieldInt("slab_bytes", row.kv_offload.slab_bytes);
                    try jw.endObject();
                } else try jw.fieldNull("kv_offload");
                if (row.streaming_plan) |sp| {
                    try jw.beginObjectField("streaming_plan");
                    try jw.fieldBool("resident", sp.resident);
                    try jw.fieldInt("slots_per_layer", sp.slots_per_layer);
                    try jw.fieldInt("total_experts", sp.total_experts);
                    try jw.fieldInt("weights_cache_bytes", sp.weights_cache_bytes);
                    try jw.fieldInt("expert_cache_bytes", sp.expert_cache_bytes);
                    try jw.fieldInt("serving_bytes", sp.serving_bytes);
                    try jw.fieldInt("total_budget_bytes", sp.total_budget_bytes);
                    try jw.fieldInt("prefill_chunk", sp.prefill_chunk);
                    try jw.fieldInt("context_tokens", sp.context_tokens);
                    try jw.endObject();
                } else try jw.fieldNull("streaming_plan");
                if (row.loaded) |o| {
                    try jw.beginObjectField("loaded_with");
                    for (model_settings.model_keys) |k| try jw.fieldValue(k.name, overrideValue(o, k.name));
                    try jw.endObject();
                } else try jw.fieldNull("loaded_with");
                if (row.defaults) |o| {
                    try jw.beginObjectField("defaults");
                    for (model_settings.model_keys) |k| if (overrideValue(o, k.name)) |v| try jw.fieldValue(k.name, v);
                    try jw.endObject();
                } else try jw.fieldNull("defaults");
                try jw.beginObjectField("settings");
                const obj = model_settings.modelObject(file_arg, row.path);
                for (model_settings.model_keys, 0..) |k, ki| {
                    try jw.key(k.name);
                    try writeKey(jw, k, if (obj) |o| o.get(k.name) else null, &locks_arg.models[ki]);
                }
                try jw.endObject();
                try jw.endObject();
            }
            try jw.endArray();
            try jw.endObject();
        }
    }.build);
    return out.toOwnedSlice();
}

pub const Rejection = struct { status: u16, err_type: []const u8, message: []const u8 };

/// One family's part of a save. A named row or default replaces the stored one; null takes the built-in back.
pub const EffortPlan = struct {
    named: bool = false,
    /// The whole table back to built-in.
    reset: bool = false,
    /// Outer null: not named.
    default: ??effort_mod.Effort = null,
    rows: [effort_mod.table_words.len]??effort_mod.RowEdit = @splat(null),
};

pub const Plan = struct {
    server_edits: []const Edit = &.{},
    board_edits: []const Edit = &.{},
    board_reset: bool = false,
    model_id: ?[]const u8 = null,
    model_edits: []const Edit = &.{},
    effort: [effort_mod.family_count]EffortPlan = @splat(.{}),

    fn namesEffort(self: Plan) bool {
        for (self.effort) |e| if (e.named) return true;
        return false;
    }

    fn hasBoard(self: Plan) bool {
        return self.board_reset or self.board_edits.len > 0;
    }
};

pub const Parsed = union(enum) { ok: Plan, rejected: Rejection };

fn reject(arena: std.mem.Allocator, status: u16, err_type: []const u8, comptime fmt: []const u8, args: anytype) Parsed {
    const msg = std.fmt.allocPrint(arena, fmt, args) catch "invalid request";
    return .{ .rejected = .{ .status = status, .err_type = err_type, .message = msg } };
}

fn collect(arena: std.mem.Allocator, specs: []const model_settings.KeySpec, obj: std.json.ObjectMap, edits: *std.ArrayList(Edit)) ?Parsed {
    var it = obj.iterator();
    while (it.next()) |kv| {
        const spec = model_settings.findKey(specs, kv.key_ptr.*) orelse {
            if (model_settings.removedWhy(kv.key_ptr.*)) |why| return reject(arena, 400, "unknown_setting", "\"{s}\" is removed: {s}", .{ kv.key_ptr.*, why });
            return reject(arena, 400, "unknown_setting", "\"{s}\" is not a setting this server has", .{kv.key_ptr.*});
        };
        if (kv.value_ptr.* == .null) {
            edits.append(arena, .{ .key = spec.name, .value = null }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
            continue;
        }
        model_settings.validate(spec, kv.value_ptr.*) catch
            return reject(arena, 400, "invalid_setting", "\"{s}\" does not take that value", .{spec.name});
        edits.append(arena, .{ .key = spec.name, .value = model_settings.canonicalValue(spec, kv.value_ptr.*) }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
    }
    return null;
}

fn effortRejection(arena: std.mem.Allocator, f: effort_mod.Family, p: effort_mod.Problem) Parsed {
    return reject(arena, 400, "invalid_setting", "effort {s}.{s}{s}{s}: {s}", .{ @tagName(f), p.key, if (p.field.len > 0) "." else "", p.field, p.why });
}

/// `{"<family>": null | {"default": word|null, "<word>": row|null}}`, each value checked against the family's template.
fn collectEffort(arena: std.mem.Allocator, obj: std.json.ObjectMap, plan: *Plan) ?Parsed {
    var it = obj.iterator();
    while (it.next()) |kv| {
        const f = effort_mod.Family.of(kv.key_ptr.*) orelse
            return reject(arena, 400, "unknown_setting", "\"{s}\" has no effort table", .{kv.key_ptr.*});
        const fp = &plan.effort[@backingInt(f)];
        fp.named = true;
        const v = kv.value_ptr.*;
        if (v == .null) {
            fp.reset = true;
            continue;
        }
        if (v != .object) return reject(arena, 400, "invalid_request_error", "\"effort.{s}\" must be an object or null", .{@tagName(f)});
        var rows = v.object.iterator();
        while (rows.next()) |r| {
            const name = r.key_ptr.*;
            var problem: ?effort_mod.Problem = null;
            if (std.mem.eql(u8, name, "default")) {
                fp.default = if (r.value_ptr.* == .null) @as(?effort_mod.Effort, null) else effort_mod.parseDefault(r.value_ptr.*, &problem);
            } else if (std.meta.stringToEnum(effort_mod.Effort, name)) |word| {
                const i = effort_mod.rowIndex(word) orelse return effortRejection(arena, f, .{ .key = name, .why = "not an effort word" });
                fp.rows[i] = if (r.value_ptr.* == .null) @as(?effort_mod.RowEdit, null) else effort_mod.parseRow(f, word, r.value_ptr.*, &problem);
            } else problem = .{ .key = name, .why = "not an effort word" };
            if (problem) |p| return effortRejection(arena, f, p);
        }
    }
    return null;
}

fn collectBoard(arena: std.mem.Allocator, obj: std.json.ObjectMap, edits: *std.ArrayList(Edit)) ?Parsed {
    var it = obj.iterator();
    while (it.next()) |kv| {
        const spec = model_settings.findKey(&model_settings.board_keys, kv.key_ptr.*) orelse
            return reject(arena, 400, "unknown_setting", "\"board.{s}\" is not a setting this server has", .{kv.key_ptr.*});
        if (kv.value_ptr.* == .null) {
            edits.append(arena, .{ .key = spec.name, .value = null }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
            continue;
        }
        // Empty string for fast_model / workspace_root clears it back to default.
        if ((std.mem.eql(u8, spec.name, "fast_model") or std.mem.eql(u8, spec.name, "workspace_root")) and kv.value_ptr.* == .string and kv.value_ptr.string.len == 0) {
            edits.append(arena, .{ .key = spec.name, .value = null }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
            continue;
        }
        model_settings.validate(spec, kv.value_ptr.*) catch {
            if (std.mem.eql(u8, spec.name, "workspace_root")) {
                return reject(arena, 400, "invalid_setting", "\"board.workspace_root\" must be an absolute path or ~/... without '..' or control characters", .{});
            }
            return reject(arena, 400, "invalid_setting", "\"board.{s}\" does not take that value", .{spec.name});
        };
        edits.append(arena, .{ .key = spec.name, .value = model_settings.canonicalValue(spec, kv.value_ptr.*) }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
    }
    return null;
}

fn collectServer(arena: std.mem.Allocator, obj: std.json.ObjectMap, plan: *Plan) ?Parsed {
    var edits = std.ArrayList(Edit).empty;
    var board_edits = std.ArrayList(Edit).empty;
    var it = obj.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, model_settings.board_subsection)) {
            if (kv.value_ptr.* == .null) {
                plan.board_reset = true;
                continue;
            }
            if (kv.value_ptr.* != .object) {
                return reject(arena, 400, "invalid_request_error", "\"server.board\" must be an object or null", .{});
            }
            if (collectBoard(arena, kv.value_ptr.object, &board_edits)) |r| return r;
            continue;
        }
        const spec = model_settings.findKey(&model_settings.server_keys, kv.key_ptr.*) orelse {
            if (model_settings.removedWhy(kv.key_ptr.*)) |why| return reject(arena, 400, "unknown_setting", "\"{s}\" is removed: {s}", .{ kv.key_ptr.*, why });
            return reject(arena, 400, "unknown_setting", "\"{s}\" is not a setting this server has", .{kv.key_ptr.*});
        };
        if (kv.value_ptr.* == .null) {
            edits.append(arena, .{ .key = spec.name, .value = null }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
            continue;
        }
        model_settings.validate(spec, kv.value_ptr.*) catch
            return reject(arena, 400, "invalid_setting", "\"{s}\" does not take that value", .{spec.name});
        edits.append(arena, .{ .key = spec.name, .value = model_settings.canonicalValue(spec, kv.value_ptr.*) }) catch return reject(arena, 500, "internal_error", "out of memory", .{});
    }
    plan.server_edits = edits.items;
    plan.board_edits = board_edits.items;
    return null;
}

/// `{"server": {key: value|null}, "model": "<id>", "set": {key: value|null}, "effort": {...}}`; every key is checked before anything is written.
pub fn parseRequest(arena: std.mem.Allocator, body: []const u8) Parsed {
    const tree = std.json.parseFromSliceLeaky(std.json.Value, arena, body, .{}) catch
        return reject(arena, 400, "invalid_request_error", "Body must be JSON", .{});
    if (tree != .object) return reject(arena, 400, "invalid_request_error", "Body must be a JSON object", .{});
    var plan: Plan = .{};
    var it = tree.object.iterator();
    var set_obj: ?std.json.ObjectMap = null;
    while (it.next()) |kv| {
        const k = kv.key_ptr.*;
        const v = kv.value_ptr.*;
        if (std.mem.eql(u8, k, "server")) {
            if (v != .object) return reject(arena, 400, "invalid_request_error", "\"server\" must be an object", .{});
            if (collectServer(arena, v.object, &plan)) |r| return r;
        } else if (std.mem.eql(u8, k, "model")) {
            if (v != .string or v.string.len == 0) return reject(arena, 400, "invalid_request_error", "\"model\" must be a model id", .{});
            plan.model_id = v.string;
        } else if (std.mem.eql(u8, k, "set")) {
            if (v != .object) return reject(arena, 400, "invalid_request_error", "\"set\" must be an object", .{});
            set_obj = v.object;
        } else if (std.mem.eql(u8, k, "effort")) {
            if (v != .object) return reject(arena, 400, "invalid_request_error", "\"effort\" must be an object", .{});
            if (collectEffort(arena, v.object, &plan)) |r| return r;
        } else {
            return reject(arena, 400, "unknown_setting", "\"{s}\" is not a field of this request", .{k});
        }
    }
    if (set_obj) |obj| {
        if (plan.model_id == null) return reject(arena, 400, "invalid_request_error", "\"set\" needs a \"model\"", .{});
        var edits = std.ArrayList(Edit).empty;
        if (collect(arena, &model_settings.model_keys, obj, &edits)) |r| return r;
        plan.model_edits = edits.items;
    }
    if (plan.server_edits.len == 0 and !plan.hasBoard() and plan.model_edits.len == 0 and !plan.namesEffort()) return reject(arena, 400, "invalid_request_error", "Nothing to change", .{});
    return .{ .ok = plan };
}

/// Checks every named family's table against the file `file` holds and builds the sections that write it (only what
/// differs from built-in); returns the refusal text, or null with `next` and `sections` filled.
fn effortSections(
    arena: std.mem.Allocator,
    file: *const model_settings.Settings,
    plans: [effort_mod.family_count]EffortPlan,
    next: *[effort_mod.family_count]effort_mod.Edits,
    sections: *std.ArrayList(model_settings.SectionEdits),
) !?[]const u8 {
    return effortSectionsWith(arena, file, plans, next, sections, familyRegistered);
}

fn effortSectionsWith(
    arena: std.mem.Allocator,
    file: *const model_settings.Settings,
    plans: [effort_mod.family_count]EffortPlan,
    next: *[effort_mod.family_count]effort_mod.Edits,
    sections: *std.ArrayList(model_settings.SectionEdits),
    is_registered: *const fn (effort_mod.Family) bool,
) !?[]const u8 {
    for (effort_mod.families) |f| {
        if (!is_registered(f)) continue;
        const p = plans[@backingInt(f)];
        const n = &next[@backingInt(f)];
        n.* = model_settings.effortEdits(file, f, false);
        if (!p.named) continue;
        if (p.reset) n.* = .{};
        if (p.default) |d| n.default = d;
        for (p.rows, &n.rows) |r, *row| if (r) |given| {
            row.* = given orelse .{};
        };
        if (effort_mod.checkTable(effort_mod.merge(f, n.*))) |problem| return try std.fmt.allocPrint(arena, "effort {s}.{s}: {s}", .{ @tagName(f), problem.key, problem.why });
        // An unoffered --think word would stop binding now and refuse the next start with the same flag.
        if (effort_mod.shared().think_effort_flag) |think| if (effort_mod.servedArms(@tagName(f))) |served| {
            const merged = effort_mod.merge(f, n.*).offeredArms();
            if (effort_mod.resolve(served.slice(), think) != null and effort_mod.resolve(merged.slice(), think) == null)
                return try std.fmt.allocPrint(arena, "effort {s}.{s}: --think serves this word; a start without --think may unoffer it", .{ @tagName(f), @tagName(think) });
        };
        n.* = effort_mod.normalize(f, n.*);
    }
    for (effort_mod.families) |f| {
        if (!is_registered(f)) continue;
        if (!plans[@backingInt(f)].named) continue;
        const n = next[@backingInt(f)];
        const edits = try arena.alloc(Edit, effort_mod.table_words.len + 1);
        edits[0] = .{ .key = "default", .value = if (n.default) |d| .{ .string = @tagName(d) } else null };
        for (effort_mod.table_words, n.rows, 1..) |word, row, i| edits[i] = .{ .key = @tagName(word), .value = if (row.isEmpty()) null else try effort_mod.rowJson(arena, f, row) };
        var buf: [64]u8 = undefined;
        const name = try arena.dupe(u8, effort_mod.sectionName(&buf, f));
        try sections.append(arena, .{ .section = name, .edits = edits });
    }
    return null;
}

fn effortMessage(think: ?effort_mod.Effort, plans: [effort_mod.family_count]EffortPlan) []const u8 {
    if (think != null) for (plans) |p| if (p.default != null) return "applies at once, from the next request; --think still picks the default word until a start without it";
    return "applies at once, from the next request";
}

// ── HTTP ──

fn stateName(s: model_registry_mod.LoadState) []const u8 {
    return @tagName(s);
}

/// What an unloaded model's config.json says, read without the registry lock.
fn stubFitFrom(row: *const ModelRow, sm: *const model_discovery.StubMeta, override: model_settings.Override) model_settings.Fit {
    const arch = if (row.fit.arch.len > 0) row.fit.arch else sm.modelType();
    const geometry = sm.found and sm.hidden_size > 0 and sm.num_hidden_layers > 0 and sm.num_experts > 0 and
        sm.num_experts_per_tok > 0 and sm.moe_intermediate_size > 0;
    const probe = models_api.stubProbeConfig(arch, sm, override);
    var fit = arch_flags.stubSettingsFit(&probe);
    // `fit.arch` must outlive the stack-allocated `StubMeta`; keep the entry's own slice.
    fit.arch = row.fit.arch;
    fit.streams_experts = geometry and expert_quant.isExpertStreamingArch(arch);
    fit.has_vision = sm.has_vision;
    fit.engram_geometry = sm.engram_geometry;
    fit.has_engram = sm.engram_kind != .none;
    fit.has_engram_scales = sm.engram_kind == .scaled;
    fit.streaming_required = arch_config.fact(&probe, "streams_experts") or models_api.streamingRequiredMarker(arch, sm.quant_bits, sm.quantized_experts, geometry, row.index_complete);
    fit.stq_experts = sm.quantized_experts;
    fit.context_cap = sm.context_cap;
    // An unloaded pack's score geometry is unread: its load refuses a min above its width, and retries the file.
    fit.prefill_chunk_ceiling = 0;
    return fit;
}

fn stubFit(io: std.Io, allocator: std.mem.Allocator, row: *const ModelRow) model_settings.Fit {
    const sm = model_discovery.readStubMeta(io, allocator, row.path);
    return stubFitFrom(row, &sm, .{});
}

/// The facts only the pack's files hold, read for a loaded model as for a stub: its head, baked loop adapter, and for a stub its chat template.
fn kvOffloadRatesFromConfig(cfg: *const model_mod.ModelConfig) KvOffloadRates {
    if (!arch_kv_offload.supported(cfg)) return .{};
    var no_mtp = cfg.*;
    no_mtp.stream_mtp_head = false;
    var with_mtp = cfg.*;
    with_mtp.stream_mtp_head = true;
    const b16 = arch_kv_offload.bytesPerTokenRate(&no_mtp, 16);
    const b8 = arch_kv_offload.bytesPerTokenRate(&no_mtp, 8);
    const b6 = arch_kv_offload.bytesPerTokenRate(&no_mtp, 6);
    const b4 = arch_kv_offload.bytesPerTokenRate(&no_mtp, 4);
    const mtp_b16 = arch_kv_offload.bytesPerTokenRate(&with_mtp, 16) -| b16;
    return .{
        .supported = b16 > 0 or b8 > 0 or b4 > 0,
        .bpt_16 = b16,
        .bpt_8 = b8,
        .bpt_6 = b6,
        .bpt_4 = b4,
        .mtp_bpt_16 = mtp_b16,
        .slab_bytes = cfg.kv_offload_slab_bytes,
    };
}

fn readPackFacts(io: std.Io, allocator: std.mem.Allocator, row: *ModelRow, override: model_settings.Override) void {
    var sm_buf: model_discovery.StubMeta = .{};
    const arch: []const u8 = if (row.loaded == null) blk: {
        sm_buf = model_discovery.readStubMeta(io, allocator, row.path);
        row.fit = stubFitFrom(row, &sm_buf, override);
        row.num_hidden_layers = sm_buf.num_hidden_layers;
        row.hidden_size = sm_buf.hidden_size;
        break :blk if (row.fit.arch.len > 0) row.fit.arch else sm_buf.modelType();
    } else row.fit.arch;
    row.fit.mtp_head = if (comptime split.call_model_load_billing_extern)
        mlb_call.modelLoadPackShipsMtpHead(io, allocator, arch, row.path)
    else
        @import("module_root").model_load_billing_backend.model_load.packShipsMtpHead(io, allocator, arch, row.path);
    if (row.fit.supports_loop) {
        const baked = loop_catalog.hasBakedAdapter(io, row.path);
        if (row.loaded == null) {
            row.loop = .{ .supported = true, .exit_supported = row.fit.supports_loop_exit, .baked_available = baked };
        } else {
            row.loop.supported = true;
            row.loop.exit_supported = row.fit.supports_loop_exit;
            row.loop.baked_available = row.loop.baked_available or baked;
        }
        row.fit.loop_available = row.loop.baked_available or row.loop.active;
        host_call.loopDownloadPopulateLoopProps(
            allocator,
            io,
            &row.loop,
            arch,
            row.num_hidden_layers,
            row.hidden_size,
            row.path,
            row.from_hf_cache,
        );
    }
    row.rope = model_discovery.readRopeFacts(io, allocator, row.path);
    row.fit.window_native = row.rope.native;
    row.fit.window_default = row.rope.cap();
    if (row.loaded != null) return;
    if (!row.kv_offload.supported and arch_kv_offload.archDeclared(arch)) {
        if (model_parse.parseConfig(io, allocator, row.path)) |parsed_val| {
            var parsed = parsed_val;
            defer parsed.deinit(allocator);
            row.kv_offload = kvOffloadRatesFromConfig(&parsed);
        } else |_| {}
    }
    var chat_config = chat.peekChatConfig(io, allocator, row.path, if (arch.len > 0) arch else null) catch return;
    defer chat_config.deinit();
    row.fit.template_preserves_thinking = chat.templateTakesPreserveThinking(&chat_config);
}

/// Computes the live `streaming_plan` view for a ready streamed model under `registry.mutex` (zero disk I/O).
fn streamingPlanFor(c: *const model_mod.ModelConfig, bytes_resident: u64) ?StreamingPlanView {
    if (!c.expert_streaming) return null;
    if (c.static_ledger) |l| {
        const snap = l.snapshot();
        const aliased_credit = if (c.tail_alias_wide_arena and bills_ledger.tailAliasesWideArena(c) and l.openSoleArena()) c.expert_cache_bytes -| snap.of(.slots) else 0;
        const total_budget_bytes = snap.budget;
        const weights_cache_bytes = @min(total_budget_bytes, snap.of(.weights) +| snap.of(.slots) +| aliased_credit);
        return .{
            .resident = c.expert_resident,
            .slots_per_layer = c.expert_cache_slots,
            .total_experts = c.keptExperts(),
            .weights_cache_bytes = weights_cache_bytes,
            .expert_cache_bytes = c.expert_cache_bytes,
            .serving_bytes = total_budget_bytes -| weights_cache_bytes,
            .total_budget_bytes = total_budget_bytes,
            .prefill_chunk = c.static_prefill_chunk,
            .context_tokens = bills_ledger.getEffectiveContextLength(c),
        };
    }
    const weights_cache_bytes = if (c.expert_ssd_budget_bytes > 0) c.expert_ssd_budget_bytes else bytes_resident;
    const limits = bills_machine.defaultBudgetLimitsFor(false);
    const machine_ceiling = @min(limits.ceiling -| limits.margin, limits.wireCap());
    const total_budget_bytes = bills_policy.effectiveCeilingForConfigWithOthers(c, machine_ceiling, 0);
    return .{
        .resident = c.expert_resident,
        .slots_per_layer = c.expert_cache_slots,
        .total_experts = c.keptExperts(),
        .weights_cache_bytes = weights_cache_bytes,
        .expert_cache_bytes = c.expert_cache_bytes,
        .serving_bytes = total_budget_bytes -| weights_cache_bytes,
        .total_budget_bytes = total_budget_bytes,
        .prefill_chunk = c.pinned_prefill_chunk,
        .context_tokens = bills_ledger.getEffectiveContextLength(c),
    };
}

/// An entry's row from what the registry holds; the caller holds its lock. `fit.arch` is copied into `allocator`: the
/// row outlives the lock, and the config the slice points into is freed when the entry is retired or reloaded.
fn heldRow(allocator: std.mem.Allocator, e: *model_registry_mod.LoadedModel) !ModelRow {
    var row: ModelRow = .{ .id = e.id, .path = e.path, .state = stateName(e.state), .bytes = e.bytes_on_disk, .index_complete = e.streaming_index_complete, .from_hf_cache = e.from_hf_cache };
    row.fit.arch = e.archHint();
    if (e.state == .ready and e.config != null) {
        const c = e.config.?;
        row.fit = arch_flags.settingsFit(c);
        row.loaded = loadedWith(c);
        row.defaults = resolvedDefaults(c);
        row.num_hidden_layers = std.math.cast(u32, c.num_hidden_layers) orelse 0;
        row.hidden_size = std.math.cast(u32, c.hidden_size) orelse 0;
        row.loop = models_api.loopPropsFor(c);
        row.kv_offload = kvOffloadRatesFromConfig(c);
        row.vision_attach_bytes = if (c.vision_attach_bytes > 0) c.vision_attach_bytes else c.expert_vision_tower_bytes;
        row.streaming_plan = streamingPlanFor(c, e.bytes_resident);
        if (e.chat_config) |cc| {
            row.fit.template_preserves_thinking = chat.templateTakesPreserveThinking(cc);
        }
        const snap = e.disk_stats.snapshot();
        if (snap.namespace != 0) row.tier = .{ .cap_bytes = snap.budget, .used_bytes = snap.used };
    }
    row.fit.arch = try allocator.dupe(u8, row.fit.arch);
    return row;
}

/// Frees the arch copies of rows from `collectRows` (the slice itself is the caller's to free).
fn freeRowArches(allocator: std.mem.Allocator, rows: []ModelRow) void {
    for (rows) |row| allocator.free(row.fit.arch);
}

fn collectRows(allocator: std.mem.Allocator, registry: *model_registry_mod.ModelRegistry, file: *const model_settings.Settings) ![]ModelRow {
    var rows = std.ArrayList(ModelRow).empty;
    errdefer {
        freeRowArches(allocator, rows.items);
        rows.deinit(allocator);
    }
    const io = io_util.local(registry.io);
    {
        registry.mutex.lockUncancelable(io);
        defer registry.mutex.unlock(io);
        var it = registry.entries.valueIterator();
        while (it.next()) |p| {
            const row = try heldRow(allocator, p.*);
            errdefer allocator.free(row.fit.arch);
            try rows.append(allocator, row);
        }
    }
    for (rows.items) |*row| readPackFacts(io, allocator, row, file.lookup(row.path));
    std.mem.sortUnstable(ModelRow, rows.items, {}, struct {
        fn lt(_: void, a: ModelRow, b: ModelRow) bool {
            const ord = std.mem.order(u8, a.id, b.id);
            return if (ord != .eq) ord == .lt else std.mem.lessThan(u8, a.path, b.path);
        }
    }.lt);
    return rows.toOwnedSlice(allocator);
}

pub fn handleGet(allocator: std.mem.Allocator, stream: *http_conn.Conn) !void {
    const registry = server_state.shared().global_registry orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    _ = registry.pruneVanishedOnDisk(false);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = model_settings.defaultPath(&path_buf);
    var file = model_settings.load(allocator, stream.io, path);
    defer file.deinit();
    const rows = try collectRows(allocator, registry, &file);
    defer {
        freeRowArches(allocator, rows);
        allocator.free(rows);
    }
    const default_dir = if (io_util.homeDir()) |home|
        try std.fmt.allocPrint(allocator, "{s}/.sushi/models", .{home})
    else
        try allocator.dupe(u8, "");
    defer allocator.free(default_dir);
    const hf_dir = model_discovery.hfHubCacheRoot(allocator) catch null;
    defer if (hf_dir) |p| allocator.free(p);
    var default_ws_buf: [std.fs.max_path_bytes]u8 = undefined;
    const default_ws = model_settings.defaultWorkspaceRoot(&default_ws_buf);
    const roots: []const []const u8 = if (registry.discovery) |d| d.roots else &.{};
    var offload_ovr_buf: [std.fs.max_path_bytes]u8 = undefined;
    var offload_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const offload_dir = disk_placement.kvOffloadDir(server_state.activeKvOffloadDir(stream.io, &offload_ovr_buf), &offload_dir_buf);
    const offload_space = disk_placement.volumeSpaceNear(offload_dir);
    const body = try render(allocator, path, &file, rows, &model_settings.shared().launch_locks, .{
        .default_models_dir = default_dir,
        .boot_roots = roots,
        .hf_cache_dir = hf_dir,
        .ask_bytes = bills_policy.serverDiskAsk().bytes,
        .ram_ask_bytes = bills_policy.serverRamAsk().bytes,
        .think = effort_mod.shared().think_effort_flag,
        .total_ram = status_mod.getTotalMemBytes(),
        .wired_in_use = bills_machine.ceilingNow().declared orelse 0,
        .wire_now = bills_machine.wireLimitsNow(),
        .mcp_root = server_state.shared().mcp_root,
        .default_workspace_root = default_ws,
        .board_active = server_state.boardActive(),
        .kv_offload_dir = offload_dir,
        .kv_offload_free_bytes = if (offload_space) |sp| sp.free else null,
        .kv_offload_avail_bytes = if (offload_space) |sp| disk_placement.freeDiskRoom(sp.free) else null,
    });
    defer allocator.free(body);
    try http_conn.sendResponse(stream, "200 OK", "application/json", body);
}

/// Why `path` cannot be the models folder, by name, or null when it can be listed.
fn modelsDirRefusal(io: std.Io, path: []const u8) error{Canceled}!?[]const u8 {
    const local_io = io_util.local(io);
    var d = std.Io.Dir.openDirAbsolute(local_io, path, .{ .iterate = true }) catch |err| return try io_util.folderOpenRefusal(err);
    d.close(local_io);
    return null;
}

/// The 400 text for the first edit this model cannot honour, or null.
fn refusalMessage(arena: std.mem.Allocator, fit: model_settings.Fit, existing: ?std.json.ObjectMap, edits: []const Edit) ?[]const u8 {
    var why_buf: [192]u8 = undefined;
    const r = model_settings.refuseEdits(fit, existing, edits, &why_buf) orelse return null;
    return std.fmt.allocPrint(arena, "\"{s}\" cannot be set for this model: {s}", .{ r.key, r.why }) catch "a setting this model cannot honour";
}

pub fn handlePost(allocator: std.mem.Allocator, stream: *http_conn.Conn, request_body: []const u8) !void {
    const sch = server_state.shared().global_scheduler orelse {
        try http_conn.sendErrorResponse(allocator, stream, "503 Service Unavailable", "internal_error", http.not_ready_message, 503);
        return;
    };
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const plan = switch (parseRequest(arena, request_body)) {
        .ok => |p| p,
        .rejected => |r| {
            var status_buf: [32]u8 = undefined;
            const status = std.fmt.bufPrint(&status_buf, "{d} Bad Request", .{r.status}) catch "400 Bad Request";
            try http_conn.sendErrorResponse(allocator, stream, status, r.err_type, r.message, r.status);
            return;
        },
    };

    for (plan.server_edits) |e| if (std.mem.eql(u8, e.key, "models_dir")) if (e.value) |v| {
        if (try modelsDirRefusal(stream.io, v.string)) |why| {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_setting", try std.fmt.allocPrint(arena, "models_dir: {s}", .{why}), 400);
            return;
        }
    };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = model_settings.defaultPath(&path_buf);
    if (path.len == 0) {
        try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_request_error", "HOME is not set; cannot persist settings", 400);
        return;
    }
    var model_path: []const u8 = "";
    var model_entry: ?*model_registry_mod.LoadedModel = null;
    var model_loaded = false;
    var model_fit: ?model_settings.Fit = null;
    if (plan.model_id) |id| {
        const entry = sch.registry.resolveEntry(id) catch {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        };
        model_path = entry.path;
        model_entry = entry;
        var current_file = model_settings.load(allocator, stream.io, path);
        defer current_file.deinit();
        const current = current_file.lookup(entry.path);
        // `heldRow` copies the arch out of the entry's config, which a retire or reload frees: it runs under the lock,
        // and the lock is scoped here so an allocation failure cannot leave it held.
        var row = blk: {
            sch.registry.mutex.lockUncancelable(sch.localIo());
            defer sch.registry.mutex.unlock(sch.localIo());
            if (!sch.registry.listsLocked(entry) or entry.deleting) break :blk null;
            model_loaded = entry.state == .ready;
            const row = try heldRow(arena, entry);
            break :blk row;
        } orelse {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        };
        if (plan.model_edits.len > 0) {
            readPackFacts(stream.io, allocator, &row, current);
            model_fit = row.fit;
        }
    }

    var live: Live = .{ .sch = sch, .io = stream.io, .path = path, .model = model_entry };
    const saved = save(&live, arena, stream.io, path, plan, model_path, model_fit) catch |err| {
        if (err == error.ModelDeleting) {
            try http_conn.sendErrorResponse(allocator, stream, "404 Not Found", "model_not_found", "Unknown model id", 404);
            return;
        }
        return writeFailed(allocator, stream, err);
    };
    const messages = switch (saved) {
        .refused => |message| {
            try http_conn.sendErrorResponse(allocator, stream, "400 Bad Request", "invalid_setting", message, 400);
            return;
        },
        .saved => |m| m,
    };

    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    const response = try json_text.writeAllocating(&out, .{ plan, messages, live.model_apply, model_loaded }, struct {
        fn build(jw: *JsonWriter, p: Plan, msgs: []const []const u8, model_apply: LiveModelApply, loaded: bool) std.Io.Writer.Error!void {
            try jw.beginObject();
            try jw.fieldBool("ok", true);
            try jw.beginObjectField("applied");
            for (p.server_edits, msgs) |e, message| try jw.fieldStr(e.key, message);
            if (p.hasBoard()) try jw.fieldStr("board", boardMessage(&model_settings.shared().launch_locks, p));
            if (p.namesEffort()) try jw.fieldStr("effort", effortMessage(effort_mod.shared().think_effort_flag, p.effort));
            if (p.model_edits.len > 0) {
                try jw.fieldStr("model", modelApplyMessage(loaded, model_apply, p.model_edits.len));
            }
            try jw.endObject();
            try jw.fieldBool("model_loaded", loaded);
            try jw.endObject();
        }
    }.build);
    try http_conn.sendResponse(stream, "200 OK", "application/json", response);
}

pub const LiveModelApply = struct {
    applied_count: usize = 0,
    disk_resized: bool = false,
    /// True when a per-model `prefix_cache_disk_gb` edit was applied synchronously on the running
    /// model (`disk_resized` or live `0` detach/decline-clear), so `save()` skips waking `rearmDisk()`.
    disk_settled: bool = false,
};

fn modelApplyMessage(loaded: bool, model_apply: LiveModelApply, edit_count: usize) []const u8 {
    return if (!loaded)
        "saved; applies at the model's next load"
    else if (model_apply.applied_count >= edit_count)
        (if (model_apply.disk_resized and edit_count == 1) "applied to the running tier" else "applied to the running model")
    else if (model_apply.disk_resized and model_apply.applied_count == 1)
        "saved; the SSD cache resized now, other settings apply after a reload"
    else if (model_apply.applied_count > 0)
        "saved; live settings applied now, other settings apply after a reload"
    else
        "saved; the loaded model uses it after a reload";
}

/// What a save reaches beyond its own file: the scheduler's SSD tiers and model rescan, and the registry's stored load
/// failures. `Live` is the running server's; a test stands in its own.
const Live = struct {
    sch: *scheduler.Scheduler,
    io: std.Io,
    path: []const u8,
    /// The entry the request resolved: a save reaches it with no second lookup by path.
    model: ?*model_registry_mod.LoadedModel,
    model_apply: LiveModelApply = .{},

    fn write(self: *Live, arena: std.mem.Allocator, sections: []const model_settings.SectionEdits) !void {
        if (self.model) |entry| {
            const io = self.sch.localIo();
            self.sch.registry.mutex.lockUncancelable(io);
            const live = self.sch.registry.listsLocked(entry) and !entry.deleting;
            self.sch.registry.mutex.unlock(io);
            if (!live) return error.ModelDeleting;
        }
        return model_settings.writeSectionsLocked(arena, self.io, self.path, sections);
    }

    fn forgetAll(self: *Live) void {
        self.sch.registry.forgetLoadFailures();
    }

    fn forgetModel(self: *Live) void {
        if (self.model) |entry| self.sch.registry.forgetLoadFailure(entry);
    }

    fn cacheBudget(self: *Live, value: ?std.json.Value) []const u8 {
        return applyCacheBudget(self.sch, value);
    }

    pub fn applyModelEdits(self: *Live, edits: []const Edit) void {
        const entry = self.model orelse return;
        self.model_apply = applyModelEditsLive(self.sch, entry, edits);
    }

    fn modelsDir(self: *Live, arena: std.mem.Allocator) []const u8 {
        return applyModelsDir(self.sch, arena.alloc(u8, 160) catch return "saved; models rescanned");
    }

    fn hfCache(self: *Live, arena: std.mem.Allocator) []const u8 {
        return applyHfCache(self.sch, arena.alloc(u8, 160) catch return "saved; models rescanned");
    }

    fn rearmDisk(self: *Live) void {
        self.sch.requestDiskRearm();
    }
};

pub const Outcome = union(enum) {
    /// The save broke a rule of the effort tables or of the model's settings; nothing was written.
    refused: []const u8,
    /// One answer per server edit, in the plan's order.
    saved: []const []const u8,
};

fn differs(comptime T: type, was: ?T, now: ?T, default: T) bool {
    return (was orelse default) != (now orelse default);
}

fn sameText(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null or b == null) return a == null and b == null;
    return std.mem.eql(u8, a.?, b.?);
}

/// Whether saving `e` moves what the server runs on: a value other than the one the file held (an absent key is its
/// default), and never under a flag that pins the key. Keys no load reads never move one.
fn serverKeyMoves(locks: *const model_settings.LaunchLocks, was: model_settings.Server, e: Edit) bool {
    const eql = std.mem.eql;
    const now_int: ?u32 = if (e.value) |v| if (v == .integer) std.math.cast(u32, v.integer) else null else null;
    if (eql(u8, e.key, "models_dir")) return !locks.models_dir.set and !sameText(was.models_dir, if (e.value) |v| v.string else null);
    if (eql(u8, e.key, "prefix_cache_disk_gb")) return !locks.prefix_cache_disk_gb.set and differs(u32, was.prefix_cache_disk_gb, now_int, @intCast(disk_placement.DEFAULT_DISK_CAP >> 30));
    if (eql(u8, e.key, "prefix_cache_mem_gb")) {
        const now_tenths: ?u32 = if (e.value) |v| model_settings.parsePrefixCacheMemJsonTenths(v) else null;
        return !locks.prefix_cache_mem_gb.set and differs(u32, was.prefix_cache_mem_tenths, now_tenths, 0);
    }
    if (eql(u8, e.key, "skip_mem_preflight")) return !locks.skip_mem_preflight.set and differs(bool, was.skip_mem_preflight, if (e.value) |v| v.bool else null, false);
    if (eql(u8, e.key, "max_request_mb")) return differs(u32, was.max_request_mb, now_int, model_settings.default_max_request_mb);
    if (eql(u8, e.key, "download_connections")) return differs(u8, was.download_connections, if (now_int) |n| std.math.cast(u8, n) else null, model_settings.default_download_connections);
    if (eql(u8, e.key, "wired_margin_gib")) return !locks.wired_margin_gib.set and differs(u32, was.wired_margin_gib, now_int, model_settings.default_wired_margin_gib);
    if (eql(u8, e.key, "max_concurrent")) return !locks.max_concurrent.set and differs(u32, was.max_concurrent, now_int, default_max_concurrent);
    if (eql(u8, e.key, "ban_script")) {
        const now_script: ?script_ban.Script = if (e.value) |v| script_ban.Script.parse(v.string) else null;
        return !locks.ban_script.set and differs(script_ban.Script, was.ban_script, now_script, .off);
    }
    if (eql(u8, e.key, "kv_offload")) {
        const now_mode: ?kv_offload_types.Mode = if (e.value) |v| settings_schema.parseKvOffloadMode(v.string) else null;
        return !locks.kv_offload.set and differs(kv_offload_types.Mode, was.kv_offload, now_mode, .off);
    }
    if (eql(u8, e.key, "kv_offload_dir")) return !locks.kv_offload_dir.set and !sameText(was.kv_offload_dir, if (e.value) |v| v.string else null);
    if (eql(u8, e.key, "hf_cache")) return !locks.hf_cache.set and differs(bool, was.hf_cache, if (e.value) |v| v.bool else null, false);
    return false;
}

/// A model's key moves what its next load reads when the file's value changes and no flag pins the key; a key left
/// out of the file reads as the model's own default, so only the file's text is compared.
fn modelKeyMoves(arena: std.mem.Allocator, locks: *const model_settings.LaunchLocks, was: ?std.json.ObjectMap, e: Edit) bool {
    if (locks.model(e.key)) |lock| if (lock.set) return false;
    const old: ?std.json.Value = if (was) |o| o.get(e.key) else null;
    if (old == null or e.value == null) return old != null or e.value != null;
    const a = std.json.Stringify.valueAlloc(arena, old.?, .{}) catch return true;
    const b = std.json.Stringify.valueAlloc(arena, e.value.?, .{}) catch return true;
    return !std.mem.eql(u8, a, b);
}

/// Applies one saved server key; `parseRequest` has checked its value, so nothing here fails after the write.
fn applyServerEdit(host: anytype, io: std.Io, arena: std.mem.Allocator, locks: *const model_settings.LaunchLocks, e: Edit, moved: bool) []const u8 {
    const eql = std.mem.eql;
    if (eql(u8, e.key, "prefix_cache_disk_gb")) return host.cacheBudget(e.value);
    if (eql(u8, e.key, "prefix_cache_mem_gb")) return applyServerRamCache(locks, e.value);
    if (eql(u8, e.key, "update_check") or eql(u8, e.key, "pack_update_check")) return applyUpdateCheck(locks, e.key, e.value);
    if (eql(u8, e.key, "skip_mem_preflight")) return applySkipMemPreflight(locks, e.value);
    if (eql(u8, e.key, "continue_after_thought")) return applyContinueAfterThought(locks, e.value);
    if (eql(u8, e.key, "max_request_mb")) {
        server_state.setMaxRequestMb(if (e.value) |v| std.math.cast(u32, v.integer) orelse unreachable else null);
        return "applies to the next request";
    }
    if (eql(u8, e.key, "wired_margin_gib")) return applyWiredMargin(locks, e.value, moved);
    if (eql(u8, e.key, "port")) return portMessage(locks);
    if (eql(u8, e.key, "mcp_port")) return mcpPortMessage(locks);
    if (eql(u8, e.key, "max_concurrent")) return applyMaxConcurrent(locks, e.value);
    if (eql(u8, e.key, "ban_script")) return applyBanScript(locks, e.value);
    if (eql(u8, e.key, "kv_offload")) return applyKvOffloadMode(locks, e.value);
    if (eql(u8, e.key, "kv_offload_dir")) return applyKvOffloadDir(locks, io, e.value);
    if (eql(u8, e.key, "hf_cache")) return host.hfCache(arena);
    if (eql(u8, e.key, "download_connections")) return "applies to new and queued downloads";
    return host.modelsDir(arena);
}

fn parseWeightBudgetLockTenths(text: []const u8) u32 {
    const ssd_prefix = "--ssd-budget-gb ";
    const w_prefix = "--weight-budget-gb ";
    const raw = if (std.mem.startsWith(u8, text, ssd_prefix))
        text[ssd_prefix.len..]
    else if (std.mem.startsWith(u8, text, w_prefix))
        text[w_prefix.len..]
    else
        text;
    return settings_schema.parseWeightBudgetCli(raw) orelse 0;
}

/// The one save path: every section in one rewrite of the file, then each server key applied to the running server,
/// then the stored load failures its moved keys end. A write that fails returns before anything is applied.
/// `fit`: the model's, when the plan edits a model: its edits are judged against the file this save rewrites.
fn save(host: anytype, arena: std.mem.Allocator, io: std.Io, path: []const u8, plan: Plan, model_path: []const u8, fit: ?model_settings.Fit) !Outcome {
    const locks = &model_settings.shared().launch_locks;
    // Read, check, write and apply under the write lock: a save never merges into a file another one is rewriting,
    // and the file's last save is the server's last apply.
    model_settings.lockWrites(io);
    defer model_settings.unlockWrites(io);
    var file = model_settings.load(arena, io, path);
    defer file.deinit();
    // Under the lock: a save checked against a file another save then rewrote could land a pair either alone is refused.
    if (fit) |f| if (plan.model_edits.len > 0) {
        var judged = f;
        if (locks.model("ctx_size")) |lock| if (lock.set) {
            judged.ctx_flag = std.fmt.parseInt(u32, lock.text(), 10) catch 0;
        };
        if (locks.model("memory_budget_gb")) |lock| if (lock.set) {
            judged.memory_budget_flag_tenths = settings_schema.parseMemoryBudgetCli(lock.text()) orelse 0;
        };
        if (locks.model("weight_budget_gb")) |lock| if (lock.set) {
            judged.weight_budget_flag_tenths = parseWeightBudgetLockTenths(lock.text());
        };
        if (judged.weight_budget_flag_tenths == 0) if (locks.model("ssd_budget_gb")) |lock| if (lock.set) {
            judged.weight_budget_flag_tenths = parseWeightBudgetLockTenths(lock.text());
        };
        if (refusalMessage(arena, judged, model_settings.modelObject(&file, model_path), plan.model_edits)) |message| return .{ .refused = message };
    };
    var next: [effort_mod.family_count]effort_mod.Edits = undefined;
    var sections = std.ArrayList(model_settings.SectionEdits).empty;
    if (plan.namesEffort()) {
        if (try effortSections(arena, &file, plan.effort, &next, &sections)) |refused| return .{ .refused = refused };
    }
    if (plan.board_reset and (locks.mcp_root.set or server_state.shared().mcp_root_locked)) {
        return .{ .refused = "workspace_root is locked by --mcp-root; restart without --mcp-root to reset board settings" };
    }
    const board_edits = switch (try resolveBoardEditsForSave(arena, io, locks, plan.board_edits)) {
        .ok => |edits| edits,
        .refused => |message| return .{ .refused = message },
    };
    if (plan.server_edits.len > 0) try sections.append(arena, .{ .section = model_settings.server_section, .edits = plan.server_edits });
    if (plan.board_reset) {
        try sections.append(arena, .{ .section = model_settings.server_section, .edits = &.{.{ .key = model_settings.board_subsection, .value = null }} });
    } else if (board_edits.len > 0) {
        try sections.append(arena, .{ .section = model_settings.server_section, .subsection = model_settings.board_subsection, .edits = board_edits });
    }
    if (plan.model_edits.len > 0) try sections.append(arena, .{ .section = model_path, .edits = plan.model_edits });

    const messages = try arena.alloc([]const u8, plan.server_edits.len);
    try host.write(arena, sections.items);

    const was = model_settings.server(&file);
    var forget_all = false;
    for (plan.server_edits, messages) |e, *message| {
        const moved = serverKeyMoves(locks, was, e);
        message.* = applyServerEdit(host, io, arena, locks, e, moved);
        if (moved and reachesLoad(e.key)) forget_all = true;
    }
    if (plan.board_reset) {
        server_state.applyBoardSettings(io, .{});
    } else {
        for (plan.board_edits) |e| applyBoardEdit(io, e);
    }
    if (plan.model_edits.len > 0) {
        comptime std.debug.assert(@hasDecl(Live, "applyModelEdits"));
        if (comptime @hasDecl(@TypeOf(host.*), "applyModelEdits")) {
            host.applyModelEdits(plan.model_edits);
        } else for (plan.model_edits) |e| {
            if (std.mem.eql(u8, e.key, "prefix_cache_disk_gb")) {
                host.modelCacheBudget(e.value);
                break;
            }
        }
    }
    for (effort_mod.families) |f| {
        if (!familyRegistered(f)) continue;
        if (!plan.effort[@backingInt(f)].named) continue;
        effort_mod.publish(f, next[@backingInt(f)]);
        log.info("[effort] {s}: table saved, serving from the next request\n", .{@tagName(f)});
    }
    // Last, so a load that starts after it reads the new values, and one already running is marked to forget its failure.
    if (forget_all) {
        host.forgetAll();
    } else for (plan.model_edits) |e| {
        if (reachesLoad(e.key) and modelKeyMoves(arena, locks, model_settings.modelObject(&file, model_path), e)) {
            host.forgetModel();
            break;
        }
    }
    const model_disk_settled = if (comptime @hasField(@TypeOf(host.*), "model_apply")) host.model_apply.disk_settled else false;
    if (savesSsdTier(plan, model_disk_settled)) host.rearmDisk();
    return .{ .saved = messages };
}

/// A saved key that sizes an SSD tier: the SSD prefix cache's size, or the expert-streaming memory/SSD budget.
pub const reachesSsdTier = settings_schema.reachesSsdTier;

/// Runs after the save is applied, so the re-arm reads the new ask.
/// Skips waking `rearmDisk` for a per-model `prefix_cache_disk_gb` edit that already settled synchronously.
fn savesSsdTier(plan: Plan, model_disk_settled: bool) bool {
    for (plan.server_edits) |e| if (reachesSsdTier(e.key)) return true;
    for (plan.model_edits) |e| {
        if (model_disk_settled and std.mem.eql(u8, e.key, "prefix_cache_disk_gb")) continue;
        if (reachesSsdTier(e.key)) return true;
    }
    return false;
}

/// Whether saving `key` changes what a load or its preflight reads, so a model that failed to load deserves another try.
pub const reachesLoad = settings_schema.reachesLoad;

test "settings api: every saved key is classified, and the ones a load reads clear a stored load failure" {
    for ([_][]const u8{ "ctx_size", "kv_quant", "mtp", "vision", "vision_dynamic", "memory_budget_gb", "weight_budget_gb", "ssd_budget_gb", "ssd_prefetch", "engram_cache_rows", "engram_resident_scales", "yarn_factor", "expert_cache_bias", "prefill_chunk_max", "prefill_chunk_min", "max_concurrent", "max_kv_tokens", "models_dir", "prefix_cache_disk_gb", "prefix_cache_mem_gb", "skip_mem_preflight", "wired_margin_gib", "ban_script", "kv_offload", "kv_offload_dir", "loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos" }) |key| {
        try std.testing.expect(reachesLoad(key));
    }
    for ([_][]const u8{ "preserve_thinking", "max_tokens", "temperature", "top_p", "top_k", "update_check", "pack_update_check", "port", "mcp_port", "max_request_mb", "continue_after_thought", "hf_cache", "download_connections" }) |key| {
        try std.testing.expect(!reachesLoad(key));
    }
    // A new key must be classified above before it ships.
    for (model_settings.model_keys) |k| try std.testing.expect(classified(k.name));
    for (model_settings.server_keys) |k| try std.testing.expect(classified(k.name));
}

test "settings api: only the SSD size keys re-arm a declined SSD tier, and all reach a load" {
    for ([_][]const u8{ "prefix_cache_disk_gb", "memory_budget_gb", "weight_budget_gb", "ssd_budget_gb" }) |key| {
        try std.testing.expect(reachesSsdTier(key));
        try std.testing.expect(reachesLoad(key));
    }
    for ([_][]const u8{ "ctx_size", "kv_quant", "mtp", "models_dir", "skip_mem_preflight", "port", "prefix_cache_mem_gb" }) |key| try std.testing.expect(!reachesSsdTier(key));
}

fn classified(key: []const u8) bool {
    const known = [_][]const u8{ "ctx_size", "kv_quant", "mtp", "vision", "vision_dynamic", "memory_budget_gb", "weight_budget_gb", "ssd_budget_gb", "ssd_prefetch", "engram_cache_rows", "engram_resident_scales", "yarn_factor", "expert_cache_bias", "prefill_chunk_max", "prefill_chunk_min", "max_concurrent", "max_kv_tokens", "models_dir", "prefix_cache_disk_gb", "prefix_cache_mem_gb", "skip_mem_preflight", "preserve_thinking", "max_tokens", "temperature", "top_p", "top_k", "update_check", "pack_update_check", "port", "mcp_port", "max_request_mb", "wired_margin_gib", "continue_after_thought", "hf_cache", "ban_script", "kv_offload", "kv_offload_dir", "download_connections", "loop", "loop_depth", "loop_cd_omega", "loop_cd_ref", "loop_exit_cos" };
    for (known) |n| if (std.mem.eql(u8, n, key)) return true;
    return false;
}

fn writeFailed(allocator: std.mem.Allocator, stream: *http_conn.Conn, err: anyerror) !void {
    if (err == error.MalformedSettingsFile) {
        try http_conn.sendErrorResponse(allocator, stream, "409 Conflict", "settings_file_malformed", "The settings file is not a JSON object; fix or remove it before saving", 409);
        return;
    }
    log.warn("[settings] write failed: {s}\n", .{@errorName(err)});
    try http_conn.sendErrorResponse(allocator, stream, "500 Internal Server Error", "settings_write_failed", "Could not write the settings file; nothing was saved or applied", 500);
}

fn cacheBudgetMessage(running_tiers_resized: usize) []const u8 {
    return if (running_tiers_resized > 0) "applied to the running tiers" else "saved; applies at the next model load";
}

/// Whether a loaded model inherits `server.prefix_cache_disk_gb` for live resizes (no explicit per-model override).
fn inheritsServerDiskCap(config: ?*const model_mod.ModelConfig) bool {
    const c = config orelse return true;
    return c.prefix_cache.modelDiskGbOr(c.overrides.prefix_cache_disk_gb) == null;
}

/// The new SSD tier size reaches the running tiers that inherit from the server at once and every later load;
/// models with an explicit per-model `prefix_cache_disk_gb` keep their own cap, and a launch flag keeps its size.
fn applyCacheBudget(sch: *scheduler.Scheduler, value: ?std.json.Value) []const u8 {
    const gb: ?u32 = if (value) |v| std.math.cast(u32, v.integer) else null;
    server_state.setServerDiskCacheGb(gb);
    if (model_settings.shared().launch_locks.prefix_cache_disk_gb.set) return "saved; the --prefix-cache-disk flag still sets the size until a start without it";
    const g = gb orelse return cacheBudgetMessage(0);
    if (g == 0) return cacheBudgetMessage(0);
    const bytes = @as(u64, g) << 30;
    const ask: prefix_policy.DiskCacheAsk = .{ .mode = .cap, .bytes = bytes, .source = .server_key };
    var tiers = std.ArrayList(*model_registry_mod.LoadedModel).empty;
    defer tiers.deinit(sch.allocator);
    const io = sch.localIo();
    {
        sch.registry.mutex.lockUncancelable(io);
        defer sch.registry.mutex.unlock(io);
        var it = sch.registry.entries.valueIterator();
        while (it.next()) |p| {
            const e = p.*;
            if (e.state != .ready or e.disk_stats.snapshot().namespace == 0) continue;
            if (!inheritsServerDiskCap(e.config)) continue;
            tiers.append(sch.allocator, e) catch {};
        }
    }
    var resized: usize = 0;
    for (tiers.items) |e| {
        const r = sch.prefixAdmin(.{ .entry = e, .action = .set_cap, .cap_bytes = bytes, .disk_ask = ask }) catch break;
        if (r.outcome == .cleared) resized += 1;
    }
    return cacheBudgetMessage(resized);
}

/// The launch flag outranks the saved value inside `settings_resolve.ramCacheAsk`, so a save under it is kept and not applied.
fn applyServerRamCache(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    const tenths: ?u32 = if (value) |v| model_settings.parsePrefixCacheMemJsonTenths(v) else null;
    server_state.setServerRamCacheTenths(tenths);
    if (locks.prefix_cache_mem_gb.set) return "saved; the --prefix-cache-mem flag still sets the size until a start without it";
    return "saved; applies at each model's next load";
}

/// Resizes one ready model's running SSD tier immediately when its per-model `prefix_cache_disk_gb`
/// moves to an explicit positive cap (or clears back to an explicit positive `server.prefix_cache_disk_gb`).
/// Transitions `0 <-> >0` and clearing back to default `.auto` sizing apply at that model's next load.
/// For a ready model whose SSD tier was declined at load (`namespace == 0` and `diskDeclined()`),
/// updates its live atomic override so the following `rearmDisk()` re-resolves against the new value.
fn applyModelCacheBudget(sch: *scheduler.Scheduler, entry: *model_registry_mod.LoadedModel, value: ?std.json.Value) bool {
    if (model_settings.shared().launch_locks.prefix_cache_disk_gb.set) return false;
    const model_gb: ?u32 = if (value) |v| std.math.cast(u32, v.integer) else null;
    const probe: model_mod.ModelConfig = .{ .overrides = .{ .prefix_cache_disk_gb = model_gb } };
    const ask = settings_resolve.diskCacheAsk(&probe);
    var orig_cfg: ?*model_mod.ModelConfig = null;
    var prev_model_gb_raw: u32 = 0;
    const io = sch.localIo();
    const can_resize = blk: {
        sch.registry.mutex.lockUncancelable(io);
        defer sch.registry.mutex.unlock(io);
        if (entry.state != .ready) break :blk false;
        const c = entry.config orelse break :blk false;
        if (entry.disk_stats.snapshot().namespace == 0) {
            if (c.prefix_cache.diskDeclined()) c.prefix_cache.setModelDiskGb(model_gb);
            break :blk false;
        }
        if (!ask.enabled() or !ask.explicit()) break :blk false;
        orig_cfg = c;
        // Publish `model_disk_gb` BEFORE posting `.set_cap` so a concurrent server-level
        // `applyCacheBudget` sees the new override instead of overwriting it.
        prev_model_gb_raw = @atomicLoad(u32, &c.prefix_cache.model_disk_gb, .acquire);
        c.prefix_cache.setModelDiskGb(model_gb);
        break :blk true;
    };
    if (!can_resize) return false;
    const r = sch.prefixAdmin(.{ .entry = entry, .action = .set_cap, .cap_bytes = ask.bytes, .disk_ask = ask }) catch {
        sch.registry.mutex.lockUncancelable(io);
        defer sch.registry.mutex.unlock(io);
        if (entry.state == .ready and entry.config == orig_cfg) {
            @atomicStore(u32, &orig_cfg.?.prefix_cache.model_disk_gb, prev_model_gb_raw, .release);
        }
        return false;
    };
    if (r.outcome != .cleared) {
        sch.registry.mutex.lockUncancelable(io);
        defer sch.registry.mutex.unlock(io);
        if (entry.state == .ready and entry.config == orig_cfg) {
            @atomicStore(u32, &orig_cfg.?.prefix_cache.model_disk_gb, prev_model_gb_raw, .release);
        }
        return false;
    }
    return true;
}

/// Applies one or more saved per-model settings directly to a live `LoadedModel` on the inference thread
/// (caller must hold `registry.mutex` or ensure exclusive access to `entry`). Returns how many edits
/// applied live without requiring a model reload, plus any detached `DiskTier` to deinit outside locks.
pub const EntryReconfigResult = struct {
    applied: usize = 0,
    disk_settled: bool = false,
    hot_changed: bool = false,
    detached_disk: ?kv_disk_cache.DiskTier = null,
};

fn isLocked(locks: *const model_settings.LaunchLocks, key: []const u8) bool {
    return if (locks.model(key)) |l| l.set else false;
}

pub const MemResolverFn = scheduler.control_plane.MemResolver;

fn resolveLiveRamBudget(
    c: *model_mod.ModelConfig,
    ram_ask: prefix_policy.RamCacheAsk,
    exclude_bytes: u64,
    ssd_first: bool,
    mem_resolver: ?MemResolverFn,
    ssd_idle_out: *u64,
) u64 {
    const resolve = mem_resolver orelse {
        ssd_idle_out.* = if (ssd_first) ram_ask.bytes else 0;
        return ram_ask.bytes;
    };
    const prev_ram = c.prefix_cache.plan.ram;
    c.prefix_cache.plan.ram = ram_ask;
    defer c.prefix_cache.plan.ram = prev_ram;
    ssd_idle_out.* = 0;
    return scheduler.control_plane.callMemResolver(resolve, c, ram_ask.bytes, .{ .exclude_bytes = exclude_bytes, .quiet = true }, ssd_idle_out);
}

fn syncPrefixCheckpointSettings(entry: *model_registry_mod.LoadedModel, c: *const model_mod.ModelConfig) void {
    if (entry.prefix_cache) |*hc| {
        const ram_on = hc.ram_enabled or hc.seats_ram_enabled;
        const disk_bytes: u64 = if (hc.disk != null) 1 else 0;
        entry.ssm_checkpoint_stride = bills_policy.effectiveSsmCheckpointStride(runtime_state.shared().ssm_checkpoint_stride, ram_on, disk_bytes);
        entry.ssm_checkpoint_max = prefix_arch.checkpointMax(c, runtime_state.shared().ssm_checkpoint_max);
        hc.ssm_checkpoint_max = prefix_arch.entryCheckpointMax(c, runtime_state.shared().ssm_checkpoint_max);
        hc.lean_points = prefix_arch.leanPoints(c);
    } else {
        entry.ssm_checkpoint_stride = 0;
    }
}

/// Returns false when a live RAM/disk prefix-cache tier transition on a sealed Cooler `static_ledger`
/// model would raise any component of its sealed `RequestTerms` (requiring reload).
fn livePrefixFitsLedger(
    c: *const model_mod.ModelConfig,
    new_ram: ?prefix_policy.RamCacheAsk,
    new_disk: ?prefix_policy.DiskCacheAsk,
) bool {
    const l = c.static_ledger orelse return true;
    const cur = l.terms orelse return true;
    var probe = c.snapshot();
    if (!probe.prefix_cache.stamped) {
        probe.prefix_cache.plan.ram = bills_policy.ramAskFor(c);
        probe.prefix_cache.setDiskAsk(bills_policy.diskAskFor(c));
        probe.prefix_cache.stamped = true;
    }
    if (new_ram) |ram_ask| {
        probe.prefix_cache.plan.ram = ram_ask;
        probe.prefix_cache.setRamActive(ram_ask.enabled);
    }
    if (new_disk) |disk_ask| {
        probe.prefix_cache.setDiskAsk(disk_ask);
        if (!disk_ask.enabled()) probe.prefix_cache.setDiskDeclined(false);
    }
    const chunk: u64 = if (c.static_prefill_chunk != 0) c.static_prefill_chunk else bills_ledger.chunkBeforeLoad(&probe);
    const next = bills_ledger.ledgerTermsAt(&probe, bills_policy.defaultKvBits(&probe), chunk) orelse return true;
    if (next.per_token > cur.per_token or
        next.fixed > cur.fixed or
        next.points > cur.points or
        next.copy_cap > cur.copy_cap) return false;
    if ((next.points > 0 or next.copy_cap > 0) and next.persist_from < cur.persist_from) return false;
    return true;
}

/// Pure, inference-thread-safe hot-reconfig engine over a ready `LoadedModel`.
/// Never corrupts live inference state: structural knobs require `entry.refcount == 0`,
/// Cooler-planned envelopes never exceed recorded reach/host-ring bounds, and unsupported
/// transitions return unapplied so `loaded_with` honestly reports `needsReload = true`.
pub fn applyModelEditsOnEntry(
    allocator: std.mem.Allocator,
    entry: *model_registry_mod.LoadedModel,
    edits: []const Edit,
    locks: *const model_settings.LaunchLocks,
) EntryReconfigResult {
    return applyModelEditsOnEntryWithResolver(allocator, entry, edits, locks, null);
}

pub fn applyModelEditsOnEntryWithResolver(
    allocator: std.mem.Allocator,
    entry: *model_registry_mod.LoadedModel,
    edits: []const Edit,
    locks: *const model_settings.LaunchLocks,
    mem_resolver: ?MemResolverFn,
) EntryReconfigResult {
    var out: EntryReconfigResult = .{};
    if (entry.state != .ready) return out;
    const c = entry.config orelse return out;
    const xfm: ?*trunk_mod.Trunk = if (entry.handle) |h| arch_handle.trunk(h) else null;
    const idle = entry.refcount.load(.acquire) == 0;
    // Non-atomic `entry.config` / `xfm.config` fields are read locklessly by in-flight HTTP handlers
    // holding a refcount (`refcount > 0`); refuse live config mutations until the model is idle.
    if (!idle) return out;
    const eql = std.mem.eql;

    // Group loop runtime edits (`loop_depth`, `loop_cd_omega`, `loop_cd_ref`, `loop_exit_cos`) so a combined
    // save validates and applies atomically in one `reconfigLoopParams` call.
    var loop_edit_count: usize = 0;
    var next_loop_depth: ?u32 = c.overrides.loop_depth;
    var next_loop_omega: ?f64 = c.overrides.loop_cd_omega;
    var next_loop_ref: ?loop_spec.CdRef = c.overrides.loop_cd_ref;
    var next_loop_exit: ?f64 = c.overrides.loop_exit_cos;
    var loop_blocked_by_lock = false;

    for (edits) |e| {
        if (eql(u8, e.key, "preserve_thinking")) {
            if (isLocked(locks, e.key)) continue;
            const val: ?bool = if (e.value) |v| v.bool else null;
            c.overrides.preserve_thinking = val;
            if (xfm) |x| x.config.overrides.preserve_thinking = val;
            out.applied += 1;
        } else if (eql(u8, e.key, "max_tokens")) {
            if (isLocked(locks, e.key)) continue;
            const val: ?u32 = if (e.value) |v| std.math.cast(u32, v.integer) else null;
            c.overrides.max_tokens = val;
            if (xfm) |x| x.config.overrides.max_tokens = val;
            out.applied += 1;
        } else if (eql(u8, e.key, "temperature") or eql(u8, e.key, "top_p")) {
            if (isLocked(locks, e.key)) continue;
            const val: ?f64 = if (e.value) |v| switch (v) {
                .integer => |i| @as(f64, @floatFromInt(i)),
                .float => |f| if (f == 0) 0.0 else f,
                .number_string => |s| if (std.fmt.parseFloat(f64, s)) |f| (if (f == 0) 0.0 else f) else |_| null,
                else => null,
            } else null;
            if (eql(u8, e.key, "temperature")) {
                c.overrides.temperature = val;
                if (xfm) |x| x.config.overrides.temperature = val;
            } else {
                c.overrides.top_p = val;
                if (xfm) |x| x.config.overrides.top_p = val;
            }
            out.applied += 1;
        } else if (eql(u8, e.key, "top_k")) {
            if (isLocked(locks, e.key)) continue;
            const val: ?u32 = if (e.value) |v| std.math.cast(u32, v.integer) else null;
            c.overrides.top_k = val;
            if (xfm) |x| x.config.overrides.top_k = val;
            out.applied += 1;
        } else if (eql(u8, e.key, "max_kv_tokens")) {
            if (isLocked(locks, e.key)) continue;
            const val: ?u64 = if (e.value) |v| std.math.cast(u64, v.integer) else null;
            const cap = val orelse 0;
            if (c.overrides.ctx > 0 and cap > 0 and c.overrides.ctx > cap) continue;
            c.overrides.max_kv_tokens = val;
            c.max_kv_tokens = cap;
            if (c.pinned_context > 0 and cap > 0 and c.pinned_context > cap) {
                c.pinned_context = @intCast(@min(cap, std.math.maxInt(u32)));
            }
            if (xfm) |x| {
                x.config.overrides.max_kv_tokens = val;
                x.config.max_kv_tokens = cap;
                x.config.pinned_context = c.pinned_context;
            }
            if (c.static_ledger) |l| if (l.terms) |terms| {
                const model_bill = l.modelBillBytes();
                const budget = l.budget();
                const sc = static_bill.sealContext(c, budget -| model_bill, terms);
                if (sc.ctx.tokens > 0 and sc.ctx.tokens <= sc.fits) {
                    l.context.store(sc.fits, .release);
                    const floor = static_bill.sealFloorBytes(c, budget, model_bill, terms, sc.ctx.tokens);
                    l.sealFloor(model_bill, sc.ctx.tokens, sc.window, floor);
                }
            };
            out.applied += 1;
        } else if (eql(u8, e.key, "ctx_size")) {
            if (isLocked(locks, e.key) or !idle) continue;
            const new_ctx: u32 = if (e.value) |v| (std.math.cast(u32, v.integer) orelse continue) else 0;
            if (c.max_kv_tokens > 0 and new_ctx > c.max_kv_tokens) continue;
            if (c.static_ledger) |l| {
                const terms = l.terms orelse continue;
                const old_reach = bills_ledger.recordReach(c);
                var probe = c.snapshot();
                probe.overrides.ctx = new_ctx;
                const model_bill = l.modelBillBytes();
                const budget = l.budget();
                const sc = static_bill.sealContext(&probe, budget -| model_bill, terms);
                if (sc.ctx.tokens == 0 or sc.ctx.tokens > sc.fits or sc.ctx.tokens > old_reach) continue;
                c.overrides.ctx = new_ctx;
                if (sc.ctx.source == .auto) c.pinned_context = sc.ctx.tokens;
                if (xfm) |x| {
                    x.config.overrides.ctx = new_ctx;
                    x.config.pinned_context = c.pinned_context;
                }
                l.context.store(sc.fits, .release);
                const floor = static_bill.sealFloorBytes(c, budget, model_bill, terms, sc.ctx.tokens);
                l.sealFloor(model_bill, sc.ctx.tokens, sc.window, floor);
                out.applied += 1;
            } else {
                const cap = c.contextCap();
                if (new_ctx > 0 and cap > 0 and new_ctx > cap) continue;
                c.overrides.ctx = new_ctx;
                if (xfm) |x| x.config.overrides.ctx = new_ctx;
                out.applied += 1;
            }
        } else if (eql(u8, e.key, "prefill_chunk_max") or eql(u8, e.key, "prefill_chunk_min")) {
            if (isLocked(locks, e.key) or !idle) continue;
            const val: ?u32 = if (e.value) |v| blk: {
                const text = settings_schema.chunkChoice(v) orelse break :blk null;
                break :blk std.fmt.parseInt(u32, text, 10) catch null;
            } else null;
            if (e.value != null and val == null) continue;
            var probe = c.snapshot();
            if (eql(u8, e.key, "prefill_chunk_max")) probe.overrides.prefill_chunk_max = val else probe.overrides.prefill_chunk_min = val;
            if (c.static_prefill_chunk != 0) {
                const bounds = switch (settings_resolve.chunkBounds(&probe)) {
                    .bounds => |b| b,
                    .refused => continue,
                };
                const eff_max = bills_ledger.effectiveLedgerChunkMax(&probe, bounds);
                if (c.static_prefill_chunk < bounds.min or c.static_prefill_chunk > eff_max) continue;
            }
            if (eql(u8, e.key, "prefill_chunk_max")) {
                c.overrides.prefill_chunk_max = val;
                if (xfm) |x| x.config.overrides.prefill_chunk_max = val;
            } else {
                c.overrides.prefill_chunk_min = val;
                if (xfm) |x| x.config.overrides.prefill_chunk_min = val;
            }
            out.applied += 1;
        } else if (eql(u8, e.key, "expert_cache_bias")) {
            if (isLocked(locks, e.key) or !idle) continue;
            const val: ?model_settings.ExpertCacheBias = if (e.value) |v| (model_settings.ExpertCacheBias.fromJsonValue(v) orelse continue) else null;
            var probe = c.snapshot();
            probe.overrides.expert_cache_bias = val;
            const stream_traits = arch_config.expertStream(&probe);
            const new_bias = probe.effectiveExpertCacheBias();
            const new_label = if (stream_traits.cache_bias) probe.expertCacheBiasSetting().presetName() else null;
            const new_auto = stream_traits.cache_bias and probe.expertCacheBiasAuto();
            const new_adaptive = stream_traits.cache_bias and probe.expertCacheBiasAdaptive() and !tp.on();
            const has_prefix = if (entry.prefix_cache) |*hc|
                (hc.disk != null or hc.ram_enabled or hc.seats_ram_enabled)
            else
                false;
            const old_layout_key = if (xfm) |x| x.config.expertCacheBiasLayoutKey() else c.expertCacheBiasLayoutKey();
            const new_layout_key = probe.expertCacheBiasLayoutKey();
            // Never change cache-bias layout identity (exact vs raw vs each auto bracket) while a RAM or SSD
            // prefix cache is attached; leave the edit saved for the next load instead of contaminating entries.
            if (has_prefix and @as(u32, @bitCast(old_layout_key)) != @as(u32, @bitCast(new_layout_key))) continue;
            if (xfm) |x| {
                if (arch_handle.applyCacheBias(x, new_bias, new_label, new_auto, new_adaptive, new_layout_key, has_prefix)) |applied| {
                    if (!applied) continue;
                    c.overrides.expert_cache_bias = val;
                    x.config.overrides.expert_cache_bias = val;
                    out.applied += 1;
                    continue;
                }
            }
            const eng_opt = if (xfm) |x| x.expert_stream else null;
            if (eng_opt) |eng| {
                if (!eng.plan.resident) {
                    const old_bias = eng.cache_bias;
                    const old_label = eng.cache_bias_label;
                    const old_bias_logged = eng.bias_logged;
                    const old_auto = eng.cache_bias_per_layer != null or eng.bias_auto != null;
                    const old_adaptive = eng.bias_adaptive;
                    const old_tick = eng.bias_auto_tick;
                    const had_ratios = eng.bias_auto_ratios != null;
                    const had_cal = eng.bias_auto != null;
                    // `SUSHI_BIAS_PROFILE` overrides scalar/preset `cache_bias` from load time; refuse live edits
                    // so we never free the env profile or claim a switch applied while it still dominates.
                    if (eng.bias_ctrl.isEnvLocked() or (eng.cache_bias_per_layer != null and eng.bias_auto_ratios == null and eng.bias_auto == null)) continue;
                    // On sealed Cooler plans (`spec_fixed` / `static_ledger`), toggling `0 -> >0` requires host-ring
                    // penalty budgeting and `spec_pen` allocation from load time; if `spec_pen` is already allocated
                    // (e.g. `>0 -> off -> >0`), `refreshSpec` updates it in place with zero allocation.
                    if (old_bias == 0 and new_bias > 0) {
                        var missing_pen = false;
                        for (eng.layers) |*layer| {
                            if (layer.active and !layer.borrowed and layer.resident_map.ctx == null and (c.static_ledger != null or layer.spec_fixed) and layer.spec_pen.ctx == null) {
                                missing_pen = true;
                                break;
                            }
                        }
                        if (missing_pen) continue;
                    }
                    const allow_auto = !eng.plan.resident and expert_plan.shared().pick_tolerance == 0;
                    const allow_adaptive = allow_auto and !tp.on();
                    eng.prefetchQuiesce();
                    // Hold detached per-layer/calibrator allocations across `refreshSpec` so a rollback under OOM
                    // restores them directly with zero re-allocation and never loses in-flight calibration.
                    const detach_on_commit = !new_auto or !allow_auto or !(new_bias > 0);
                    var held_per_layer: ?[]f32 = null;
                    var held_cal: @TypeOf(eng.bias_auto) = null;
                    var held_ctrl_cal: @TypeOf(eng.bias_ctrl.calibrator) = null;
                    if (detach_on_commit) {
                        held_per_layer = eng.cache_bias_per_layer;
                        eng.cache_bias_per_layer = null;
                        eng.bias_ctrl.per_layer = null;
                        held_cal = eng.bias_auto;
                        held_ctrl_cal = eng.bias_ctrl.calibrator;
                        eng.bias_auto = null;
                        eng.bias_ctrl.calibrator = null;
                    }
                    eng.reconfigureCacheBias(.{
                        .target_delta = new_bias,
                        .label = new_label,
                        .auto_calibrate = new_auto,
                        .adaptive = new_adaptive,
                        .allow_auto = allow_auto,
                        .allow_adaptive = allow_adaptive,
                        .use_disk_cache = true,
                    }) catch {
                        if (detach_on_commit) {
                            eng.cache_bias_per_layer = held_per_layer;
                            eng.bias_auto = held_cal;
                            eng.bias_ctrl.per_layer = held_per_layer;
                            eng.bias_ctrl.calibrator = held_ctrl_cal;
                        }
                        continue;
                    };
                    var refresh_ok = true;
                    for (eng.layers, 0..) |*layer, li| {
                        if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) continue;
                        if (layer.spec_slots.ctx != null) {
                            layer.spec_dirty = true;
                            layer.refreshSpec(eng.allocator, eng.s, eng.layerBias(li)) catch {
                                refresh_ok = false;
                                break;
                            };
                        }
                    }
                    if (!refresh_ok) {
                        if (detach_on_commit) {
                            eng.cache_bias = old_bias;
                            eng.cache_bias_label = old_label;
                            eng.cache_bias_per_layer = held_per_layer;
                            eng.bias_auto = held_cal;
                            eng.bias_auto_tick = old_tick;
                            eng.bias_ctrl.target_delta = old_bias;
                            eng.bias_ctrl.label = old_label;
                            eng.bias_ctrl.per_layer = held_per_layer;
                            eng.bias_ctrl.calibrator = held_ctrl_cal;
                            eng.bias_ctrl.auto_tick = old_tick;
                        } else {
                            // Pass `adaptive = false` so rollback rescales `per_layer` in place back to any walked
                            // `old_bias` (instead of resetting to `scale.medium`), or frees newly allocated auto state
                            // with zero allocations when `old_auto == false`.
                            eng.reconfigureCacheBias(.{
                                .target_delta = old_bias,
                                .label = old_label,
                                .auto_calibrate = old_auto,
                                .adaptive = false,
                                .allow_auto = allow_auto,
                                .allow_adaptive = false,
                                .use_disk_cache = false,
                            }) catch {};
                            eng.bias_auto_tick = old_tick;
                            eng.bias_ctrl.auto_tick = old_tick;
                        }
                        eng.bias_adaptive = old_adaptive;
                        eng.bias_logged = old_bias_logged;
                        if (old_adaptive) |ad| {
                            eng.bias_ctrl.adaptive = .{
                                .start = ad.start,
                                .target = ad.target,
                                .floor = ad.floor,
                                .ceiling = ad.ceiling,
                                .ema = ad.ema,
                                .forwards = ad.forwards,
                                .since_adjust = ad.since_adjust,
                            };
                        } else {
                            eng.bias_ctrl.adaptive = null;
                        }
                        eng.bias_ctrl.engaged_logged = old_bias_logged;
                        for (eng.layers, 0..) |*layer, li| {
                            if (!layer.active or layer.borrowed or layer.resident_map.ctx != null) continue;
                            if (layer.spec_slots.ctx != null) {
                                layer.spec_dirty = true;
                                layer.refreshSpec(eng.allocator, eng.s, eng.layerBias(li)) catch {};
                            }
                        }
                        continue;
                    }
                    if (held_per_layer) |pl| eng.bias_ctrl.allocator.free(pl);
                    if (held_cal) |cal| cal.deinit();
                    if (!had_ratios and eng.bias_auto_ratios != null) {
                        log.info("expert-stream: cache bias auto ({s}): loaded cached per-layer ratio profile ({d} layers, target mean {d:.2})\n", .{ new_label orelse "preset", eng.bias_auto_ratios.?.len, eng.cache_bias });
                    } else if (!had_cal and eng.bias_auto != null) {
                        log.info("expert-stream: cache bias auto ({s}): calibrating per-layer router gaps ({d} layers x {d} samples)\n", .{ new_label orelse "preset", eng.geometry.layers, bias_auto_mod.samples_per_layer });
                    }
                }
            }
            c.overrides.expert_cache_bias = val;
            if (xfm) |x| x.config.overrides.expert_cache_bias = val;
            out.applied += 1;
        } else if (eql(u8, e.key, "ssd_prefetch")) {
            if (isLocked(locks, e.key) or c.ssd_prefetch != null or !idle) continue;
            const val: ?model_settings.SsdPrefetchMode = if (e.value) |v| (model_settings.parseSsdPrefetchJson(v) orelse continue) else null;
            var probe = c.snapshot();
            probe.overrides.ssd_prefetch = val;
            const new_pct = probe.ssdPrefetchPct();
            const new_auto = probe.ssdPrefetchAuto();
            const eng_opt = if (xfm) |x| x.expert_stream else null;
            if (eng_opt) |eng| {
                if (!eng.plan.resident) {
                    if (new_pct == 0) {
                        eng.stopPrefetcher();
                    } else if (eng.prefetcher != null) {
                        const lead: u8 = if (entry.handle) |h| arch_handle.prefetchLeadRows(h) else 0;
                        if (lead == 0) continue;
                        eng.prefetchQuiesce();
                        const Credit = @import("expert_stream_types.zig").PrefetchCredit;
                        const targets = eng.prefetchTargets(lead);
                        const template = if (new_auto)
                            Credit.initAuto(new_pct, 0, targets)
                        else
                            Credit.init(new_pct, 0, targets);
                        if (!eng.setPrefetchCredit(template)) {
                            const probe_rate = eng.probeReadRate() catch continue;
                            if (probe_rate.max_bps <= 0) continue;
                            const probed = if (new_auto)
                                Credit.initAuto(new_pct, probe_rate.max_bps, targets)
                            else
                                Credit.init(new_pct, probe_rate.max_bps, targets);
                            if (!eng.setPrefetchCredit(probed)) continue;
                        }
                    } else {
                        // Turning `0 -> >0` (or `0 -> auto`) requires arch-side router bias init and Cooler plan lead-row matching.
                        continue;
                    }
                }
            }
            c.overrides.ssd_prefetch = val;
            if (xfm) |x| x.config.overrides.ssd_prefetch = val;
            out.applied += 1;
        } else if (eql(u8, e.key, "prefix_cache_mem_gb")) {
            if (isLocked(locks, e.key)) continue;
            const tenths: ?u32 = if (e.value) |v| (model_settings.parsePrefixCacheMemJsonTenths(v) orelse continue) else null;
            var probe = c.snapshot();
            probe.overrides.prefix_cache_mem_tenths = tenths;
            const ram_ask = settings_resolve.ramCacheAsk(&probe);
            if (entry.prefix_cache) |*hc| {
                const kvp_disk_only = if (hc.disk) |d| d.kvp_required else false;
                const backing: prefix_arch.RamBacking = if (xfm) |x| prefix_arch.ramBacking(x) else .snapshots;
                if (@import("arch/prefix_controller.zig").useSeatRam(hc.seats_ram_enabled, hc.ram_enabled, ram_ask.enabled, backing)) {
                    // A zero seat cap is uncapped. Disabling parked-seat RAM needs reload.
                    if (!ram_ask.enabled) continue;
                    if (!hc.seats_ram_enabled) {
                        const cps = bills_policy.effectiveSsmCheckpointStride(runtime_state.shared().ssm_checkpoint_stride, true, if (hc.disk != null) 1 else 0) > 0;
                        if (!idle or !prefix_arch.shouldUse(c, cps) or !livePrefixFitsLedger(c, ram_ask, null)) continue;
                        hc.seats_ram_enabled = true;
                        const traits = prefix_arch.traits(c, false);
                        hc.qsa_history_required = traits.qsa_history_required;
                        hc.cp_thin = traits.ram_cp_thin;
                        hc.arrays_on = prefix_arch.arraysOn(c);
                        if (hc.disk) |*d| {
                            d.arrays_on = hc.arrays_on;
                            d.qsa_history_required = hc.qsa_history_required;
                        }
                    }
                    var unused_idle: u64 = 0;
                    const parked = @import("arch/sched_parked.zig").parkedBesideLive(entry);
                    hc.seat_ram_cap = resolveLiveRamBudget(c, ram_ask, parked, false, mem_resolver, &unused_idle);
                    scheduler.control_plane.enforceSeatBudget(entry);
                    c.prefix_cache.setResolvedRamBytes(hc.seat_ram_cap);
                    c.prefix_cache.setRamActive(true);
                } else if (kvp_disk_only) {
                    // Under SSD KV-offload (`kvp_required`), RAM snapshots stay disabled while the disk tier is attached.
                    hc.ram_enabled = false;
                    hc.max_kv_bytes = 0;
                    hc.max_entries = 0;
                    hc.lazy_disk_persist = false;
                    c.prefix_cache.setRamActive(false);
                    c.prefix_cache.clearResolvedRamBytes();
                } else if (hc.ssd_first) {
                    if (ram_ask.enabled) {
                        const was_off = !hc.ram_enabled;
                        const enable_ssm_cps = bills_policy.effectiveSsmCheckpointStride(runtime_state.shared().ssm_checkpoint_stride, true, if (hc.disk != null) 1 else 0) > 0;
                        if (was_off and (!idle or !prefix_arch.shouldUse(c, enable_ssm_cps) or !livePrefixFitsLedger(c, ram_ask, null))) continue;
                        var ssd_idle_mem: u64 = 0;
                        const budget = resolveLiveRamBudget(c, ram_ask, hc.residentBytes(), true, mem_resolver, &ssd_idle_mem);
                        hc.ram_enabled = true;
                        if (was_off) {
                            const traits = prefix_arch.traits(c, true);
                            hc.qsa_history_required = traits.qsa_history_required;
                            hc.cp_thin = traits.ram_cp_thin;
                            hc.arrays_on = prefix_arch.arraysOn(c);
                            if (hc.disk) |*d| {
                                d.arrays_on = hc.arrays_on;
                                d.qsa_history_required = hc.qsa_history_required;
                            }
                        }
                        hc.ssd_idle_mem = ssd_idle_mem;
                        hc.setBudget(budget);
                        hc.setMaxEntries(scheduler.control_plane.hotCacheMaxEntries(budget, c.max_concurrent));
                        hc.lazy_disk_persist = prefix_cache_mod.lazyDiskPersistActive(hc.disk != null, hc.ram_enabled, hc.ssd_first);
                        c.prefix_cache.setResolvedRamBytes(ssd_idle_mem);
                        c.prefix_cache.setRamActive(true);
                    } else {
                        if (!idle or hc.hasDirtyEntries() or !livePrefixFitsLedger(c, ram_ask, null)) continue;
                        hc.clearRamEntries("prefix_cache_mem_gb disabled");
                        hc.ssd_idle_mem = 0;
                        hc.ram_enabled = false;
                        hc.max_kv_bytes = 0;
                        hc.max_entries = 0;
                        hc.lazy_disk_persist = false;
                        c.prefix_cache.setRamActive(false);
                        c.prefix_cache.clearResolvedRamBytes();
                    }
                } else if (ram_ask.enabled) {
                    const was_off = !hc.ram_enabled;
                    const enable_ssm_cps = bills_policy.effectiveSsmCheckpointStride(runtime_state.shared().ssm_checkpoint_stride, true, if (hc.disk != null) 1 else 0) > 0;
                    if (was_off and (!idle or !prefix_arch.shouldUse(c, enable_ssm_cps) or !livePrefixFitsLedger(c, ram_ask, null))) continue;
                    var ssd_idle_mem: u64 = 0;
                    const budget = resolveLiveRamBudget(c, ram_ask, hc.residentBytes(), false, mem_resolver, &ssd_idle_mem);
                    hc.ram_enabled = true;
                    if (was_off) {
                        const traits = prefix_arch.traits(c, true);
                        hc.qsa_history_required = traits.qsa_history_required;
                        hc.cp_thin = traits.ram_cp_thin;
                        hc.arrays_on = prefix_arch.arraysOn(c);
                        if (hc.disk) |*d| {
                            d.arrays_on = hc.arrays_on;
                            d.qsa_history_required = hc.qsa_history_required;
                        }
                    }
                    hc.setBudget(budget);
                    hc.setMaxEntries(scheduler.control_plane.hotCacheMaxEntries(budget, c.max_concurrent));
                    hc.lazy_disk_persist = prefix_cache_mod.lazyDiskPersistActive(hc.disk != null, hc.ram_enabled, hc.ssd_first);
                    c.prefix_cache.setResolvedRamBytes(budget);
                    c.prefix_cache.setRamActive(true);
                } else {
                    if (!idle or hc.hasDirtyEntries() or !livePrefixFitsLedger(c, ram_ask, null)) continue;
                    hc.clearRamEntries("prefix_cache_mem_gb disabled");
                    hc.ram_enabled = false;
                    hc.max_kv_bytes = 0;
                    hc.max_entries = 0;
                    hc.lazy_disk_persist = false;
                    if (hc.disk) |*d| {
                        if (prefix_arch.ssdFirstActive(c, true, false)) {
                            hc.ssd_first = true;
                            d.ssd_first = true;
                        }
                    }
                    c.prefix_cache.setRamActive(false);
                    c.prefix_cache.clearResolvedRamBytes();
                }
                syncPrefixCheckpointSettings(entry, c);
                c.prefix_cache.plan.ram = ram_ask;
                static_bill.syncParked(entry);
            } else if (ram_ask.enabled) {
                const enable_ssm_cps = bills_policy.effectiveSsmCheckpointStride(runtime_state.shared().ssm_checkpoint_stride, true, 0) > 0;
                if (!idle or !prefix_arch.shouldUse(c, enable_ssm_cps) or !livePrefixFitsLedger(c, ram_ask, null)) continue;
                const ram_backing: prefix_arch.RamBacking = if (xfm) |x| prefix_arch.ramBacking(x) else .snapshots;
                const seats_ram = ram_backing == .seats;
                const traits = prefix_arch.traits(c, !seats_ram);
                var ssd_idle_mem: u64 = 0;
                const clamped_mem = resolveLiveRamBudget(c, ram_ask, 0, false, mem_resolver, &ssd_idle_mem);
                var hc = if (seats_ram) blk: {
                    var h = prefix_cache_mod.HotPrefixCache.initWithMem(allocator, 0, 0);
                    h.seats_ram_enabled = true;
                    h.seat_ram_cap = clamped_mem;
                    break :blk h;
                } else prefix_cache_mod.HotPrefixCache.initWithMem(
                    allocator,
                    scheduler.control_plane.hotCacheMaxEntries(clamped_mem, c.max_concurrent),
                    clamped_mem,
                );
                hc.session_floor = if (c.static_ledger != null) c.max_concurrent else 1;
                hc.qsa_history_required = traits.qsa_history_required;
                hc.cp_thin = traits.ram_cp_thin;
                hc.arrays_on = prefix_arch.arraysOn(c);
                hc.ssd_idle_mem = ssd_idle_mem;
                entry.prefix_cache = hc;
                syncPrefixCheckpointSettings(entry, c);
                c.prefix_cache.plan.ram = ram_ask;
                c.prefix_cache.setResolvedRamBytes(clamped_mem);
                c.prefix_cache.setRamActive(true);
                static_bill.syncParked(entry);
            } else {
                syncPrefixCheckpointSettings(entry, c);
                c.prefix_cache.plan.ram = ram_ask;
                c.prefix_cache.setRamActive(false);
                c.prefix_cache.clearResolvedRamBytes();
            }
            c.overrides.prefix_cache_mem_tenths = tenths;
            if (xfm) |x| {
                x.config.overrides.prefix_cache_mem_tenths = tenths;
                syncTrunkRam(x, c);
            }
            out.hot_changed = true;
            out.applied += 1;
        } else if (eql(u8, e.key, "prefix_cache_disk_gb")) {
            // Positive live resize is handled before `applyModelEditsOnEntry` via `applyModelCacheBudget`;
            // here we additionally support live `>0 -> 0` detach on idle non-SSD-first models.
            if (isLocked(locks, e.key) or !idle) continue;
            const model_gb: ?u32 = if (e.value) |v| std.math.cast(u32, v.integer) else null;
            if (model_gb != @as(?u32, 0)) continue;
            const off_ask: prefix_policy.DiskCacheAsk = .{ .mode = .off, .bytes = 0, .source = .model_key };
            if (!livePrefixFitsLedger(c, null, off_ask)) continue;
            if (entry.prefix_cache) |*hc| {
                if (hc.ssd_first or hc.pending_restore != null) continue;
                if (hc.disk) |*d| {
                    if (d.kvp_required or d.kvpAnyPinned()) continue;
                }
                if (hc.detachDisk()) |d| {
                    out.detached_disk = d;
                }
            }
            syncPrefixCheckpointSettings(entry, c);
            entry.disk_stats.publish(.{});
            c.prefix_cache.setDiskAsk(off_ask);
            c.prefix_cache.setModelDiskGb(0);
            c.prefix_cache.setDiskDeclined(false);
            c.overrides.prefix_cache_disk_gb = 0;
            static_bill.syncParked(entry);
            if (xfm) |x| {
                if (&x.config != c) {
                    x.config.prefix_cache.setDiskAsk(off_ask);
                    x.config.prefix_cache.setModelDiskGb(0);
                    x.config.prefix_cache.setDiskDeclined(false);
                }
                x.config.overrides.prefix_cache_disk_gb = 0;
            }
            out.disk_settled = true;
            out.hot_changed = true;
            out.applied += 1;
        } else if (eql(u8, e.key, "max_concurrent")) {
            if (isLocked(locks, e.key) or !idle) continue;
            const val: ?u32 = if (e.value) |v| (std.math.cast(u32, v.integer) orelse continue) else null;
            var probe = c.snapshot();
            probe.overrides.max_concurrent = val;
            settings_resolve.resolveConcurrency(&probe);
            const new_conc = probe.max_concurrent;
            if (new_conc == c.max_concurrent) {
                c.overrides.max_concurrent = val;
                if (xfm) |x| x.config.overrides.max_concurrent = val;
                out.applied += 1;
                continue;
            }
            // Under Cooler, crossing `1 <-> >=2` changes joined-row warm & `serves_rows` mode, requiring reload.
            if (c.static_ledger != null and (c.max_concurrent <= 1) != (new_conc <= 1)) continue;
            if (entry.handle) |h| {
                if (!arch_handle.reconfigSeats(h, new_conc)) continue;
            }
            c.overrides.max_concurrent = val;
            c.max_concurrent = new_conc;
            if (xfm) |x| {
                x.config.overrides.max_concurrent = val;
                x.config.max_concurrent = new_conc;
            }
            if (entry.prefix_cache) |*hc| {
                if (!hc.seats_ram_enabled and hc.ram_enabled) {
                    hc.setMaxEntries(scheduler.control_plane.hotCacheMaxEntries(hc.max_kv_bytes, c.max_concurrent));
                }
                hc.session_floor = if (c.static_ledger != null) new_conc else 1;
            }
            if (c.static_ledger) |l| if (l.terms) |terms| {
                const model_bill = l.modelBillBytes();
                const served = l.servedContext();
                const floor = static_bill.sealFloorBytes(c, l.budget(), model_bill, terms, served);
                l.sealFloor(model_bill, served, l.windowTokens(), floor);
            };
            out.applied += 1;
        } else if (eql(u8, e.key, "loop_depth")) {
            loop_edit_count += 1;
            if (isLocked(locks, e.key)) {
                loop_blocked_by_lock = true;
            } else {
                next_loop_depth = if (e.value) |v| std.math.cast(u32, v.integer) else null;
            }
        } else if (eql(u8, e.key, "loop_cd_omega")) {
            loop_edit_count += 1;
            if (isLocked(locks, e.key)) {
                loop_blocked_by_lock = true;
            } else {
                next_loop_omega = if (e.value) |v| switch (v) {
                    .integer => |i| @as(f64, @floatFromInt(i)),
                    .float => |f| f,
                    else => null,
                } else null;
            }
        } else if (eql(u8, e.key, "loop_cd_ref")) {
            loop_edit_count += 1;
            if (isLocked(locks, e.key)) {
                loop_blocked_by_lock = true;
            } else {
                next_loop_ref = if (e.value) |v| (if (v == .string) std.meta.stringToEnum(loop_spec.CdRef, v.string) else null) else null;
            }
        } else if (eql(u8, e.key, "loop_exit_cos")) {
            loop_edit_count += 1;
            if (isLocked(locks, e.key)) {
                loop_blocked_by_lock = true;
            } else {
                next_loop_exit = if (e.value) |v| model_settings.parseExitCosJson(v) else null;
            }
        }
    }

    if (loop_edit_count > 0 and !loop_blocked_by_lock and idle) {
        const has_disk = entry.prefix_cache != null and entry.prefix_cache.?.disk != null;
        if (!has_disk) if (entry.handle) |h| {
            if (arch_handle.reconfigLoopParams(h, allocator, c, next_loop_depth, next_loop_omega, next_loop_ref, next_loop_exit)) {
                if (entry.prefix_cache) |*hc| {
                    hc.invalidateAll("loop params reconfigured");
                    static_bill.syncParked(entry);
                    out.hot_changed = true;
                }
                c.overrides.loop_depth = next_loop_depth;
                c.overrides.loop_cd_omega = next_loop_omega;
                c.overrides.loop_cd_ref = next_loop_ref;
                c.overrides.loop_exit_cos = next_loop_exit;
                if (xfm) |x| {
                    x.config.overrides.loop_depth = next_loop_depth;
                    x.config.overrides.loop_cd_omega = next_loop_omega;
                    x.config.overrides.loop_cd_ref = next_loop_ref;
                    x.config.overrides.loop_exit_cos = next_loop_exit;
                }
                out.applied += loop_edit_count;
            }
        };
    }
    return out;
}

const ReconfigWork = struct {
    sch: *scheduler.Scheduler,
    entry: *model_registry_mod.LoadedModel,
    edits: []const Edit,
    applied: usize = 0,
    disk_settled: bool = false,
    done: std.Io.Event = .unset,

    fn run(ctx: *anyopaque) callconv(.c) void {
        const w: *ReconfigWork = @ptrCast(@alignCast(ctx));
        const io = w.sch.localIo();
        var detached: ?kv_disk_cache.DiskTier = null;
        var hot_changed = false;
        {
            w.sch.registry.mutex.lockUncancelable(io);
            defer w.sch.registry.mutex.unlock(io);
            if (w.entry.state == .ready and w.entry.config != null) {
                const turn = arch_handle.turnFor(w.entry.handle, w.entry.config);
                defer turn.end();
                const res = applyModelEditsOnEntryWithResolver(w.sch.allocator, w.entry, w.edits, &model_settings.shared().launch_locks, w.sch.prefix_cache_mem_resolver);
                w.applied = res.applied;
                w.disk_settled = res.disk_settled;
                hot_changed = res.hot_changed;
                detached = res.detached_disk;
                if (res.disk_settled) {
                    var declined: u32 = 0;
                    var it = w.sch.registry.entries.valueIterator();
                    while (it.next()) |p| {
                        const e = p.*;
                        if (e.state != .ready) continue;
                        if (e.config) |c| {
                            if (c.prefix_cache.diskDeclined() and bills_policy.diskAskFor(c).enabled()) declined += 1;
                        }
                    }
                    w.sch.tiers_declined.store(declined, .release);
                }
            }
        }
        if (detached) |*d| d.deinit();
        if (hot_changed) publishHotCacheResidency(w.sch);
        w.done.set(io);
    }

    fn publishHotCacheResidency(sch: *scheduler.Scheduler) void {
        if (comptime split.call_scheduler_extern) return @import("scheduler_call.zig").schedulerPublishHotCacheResidency(sch);
        @import("module_root").scheduler_backend.scheduler.publishHotCacheResidency(sch);
    }

    fn cancel(ctx: *anyopaque) callconv(.c) void {
        const w: *ReconfigWork = @ptrCast(@alignCast(ctx));
        w.done.set(w.sch.localIo());
    }
};

fn applyModelEditsLive(sch: *scheduler.Scheduler, entry: *model_registry_mod.LoadedModel, edits: []const Edit) LiveModelApply {
    var result: LiveModelApply = .{};
    const io = sch.localIo();
    const is_ready = blk: {
        sch.registry.mutex.lockUncancelable(io);
        defer sch.registry.mutex.unlock(io);
        break :blk entry.state == .ready and entry.config != null;
    };
    if (!is_ready) return result;

    // 1. Live positive SSD tier cap resize rides the existing `prefixAdmin(.set_cap)` command path.
    var remaining_buf: [model_settings.model_keys.len]Edit = undefined;
    var remaining_len: usize = 0;
    for (edits) |e| {
        if (std.mem.eql(u8, e.key, "prefix_cache_disk_gb")) {
            if (applyModelCacheBudget(sch, entry, e.value)) {
                result.disk_resized = true;
                result.disk_settled = true;
                result.applied_count += 1;
                continue;
            }
        }
        if (remaining_len < remaining_buf.len) {
            remaining_buf[remaining_len] = e;
            remaining_len += 1;
        }
    }
    if (remaining_len == 0) return result;

    // 2. Dispatch remaining zero-reload / safe in-place edits onto the settled inference thread.
    var work: ReconfigWork = .{ .sch = sch, .entry = entry, .edits = remaining_buf[0..remaining_len] };
    sch.postAdmin(.{ .inference_work = .{ .ctx = &work, .run = ReconfigWork.run, .cancel = ReconfigWork.cancel } }) catch return result;
    work.done.waitUncancelable(io);
    result.applied_count += work.applied;
    result.disk_settled = result.disk_settled or work.disk_settled;
    return result;
}

fn syncTrunkRam(x: *trunk_mod.Trunk, config: *const model_mod.ModelConfig) void {
    if (&x.config == config) return;
    const src = &config.prefix_cache;
    const dst = &x.config.prefix_cache;
    dst.plan.ram = src.plan.ram;
    if (src.hasResolvedRamBytes()) {
        dst.setResolvedRamBytes(src.resolvedRamBytes());
    } else {
        dst.clearResolvedRamBytes();
    }
    dst.setRamActive(src.isRamActive());
}

/// The loops read the published value before each look, so a toggle needs no restart; null (key removed) is the default, on.
pub fn applyUpdateCheck(locks: *const model_settings.LaunchLocks, key: []const u8, value: ?std.json.Value) []const u8 {
    const is_sushi = std.mem.eql(u8, key, "update_check");
    if ((if (is_sushi) locks.update_check else locks.pack_update_check).set) return "saved; --no-update-check still keeps it off until a start without it";
    const on = if (value) |v| v.bool else true;
    if (is_sushi) host_call.updateSetAutoCheck(on) else host_call.packUpdateSetAuto(on);
    return "applies at once";
}

/// The next load reads the published value; null (key removed) is the default, the check on.
fn applySkipMemPreflight(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    if (locks.skip_mem_preflight.set) return "saved; --skip-mem-preflight still skips the check until a start without it";
    scheduler.setSkipMemPreflight(if (value) |v| v.bool else false);
    return "applies at once";
}

/// The next reply to end inside its thought reads the published value; null (key removed) is the default, on.
fn applyContinueAfterThought(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    if (locks.continue_after_thought.set) return "saved; --no-continue-after-thought still keeps it off until a start without it";
    server_state.setContinueAfterThought(if (value) |v| v.bool else true);
    return "applies at once";
}

const wired_margin_applies = "applies at once: the next request and the next load use it";
const wired_margin_flag_applies = "set by --wired-margin-gib until a start without it";

/// The launch flag outranks the saved value inside `wiredMarginBytes`, so a save under it is kept and not applied.
fn applyWiredMargin(locks: *const model_settings.LaunchLocks, value: ?std.json.Value, moved: bool) []const u8 {
    server_state.setWiredMarginFile(if (value) |v| std.math.cast(u32, v.integer) else null);
    if (moved) bills_machine.relogCeiling();
    return if (locks.wired_margin_gib.set) "saved; --wired-margin-gib still sets the margin until a start without it" else wired_margin_applies;
}

const default_max_concurrent: u32 = 1;
const max_concurrent_applies = "applies to each model's next load; a model's own value outranks it";
const max_concurrent_flag_applies = "set by --max-concurrent until a start without it";

/// The launch flag outranks the saved value inside `resolveConcurrency`, so a save under it is kept and not applied.
fn applyMaxConcurrent(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    server_state.setMaxConcurrentFile(if (value) |v| std.math.cast(u32, v.integer) else null);
    return if (locks.max_concurrent.set) "saved; --max-concurrent still sets it until a start without it" else max_concurrent_applies;
}

const ban_script_applies = "applies at each model's next load";
const ban_script_flag_applies = "set by --ban-script until a start without it";

fn applyBanScript(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    server_state.setBanScriptFile(if (value) |v| script_ban.Script.parse(v.string) else null);
    return if (locks.ban_script.set) "saved; --ban-script still sets it until a start without it" else ban_script_applies;
}

const kv_offload_applies = "applies at each model's next load; a running offload keeps its slab pool and directory";
const kv_offload_flag_applies = "set by --kv-offload* flags until a start without them";

fn applyKvOffloadMode(locks: *const model_settings.LaunchLocks, value: ?std.json.Value) []const u8 {
    server_state.setKvOffloadFile(if (value) |v| settings_schema.parseKvOffloadMode(v.string) else null);
    return if (locks.kv_offload.set) "saved; --kv-offload still sets it until a start without it" else kv_offload_applies;
}

fn applyKvOffloadDir(locks: *const model_settings.LaunchLocks, io: std.Io, value: ?std.json.Value) []const u8 {
    server_state.setKvOffloadDirFile(io, if (value) |v| v.string else null);
    return if (locks.kv_offload_dir.set) "saved; --kv-offload-dir still sets it until a start without it" else kv_offload_applies;
}

fn portMessage(locks: *const model_settings.LaunchLocks) []const u8 {
    return if (locks.port.set) "saved; the --port flag still sets the port until a start without it" else "saved; applies at the next start";
}

const fast_model_flag_applies = "set by --fast-model until a start without it";
const board_enabled_applies = "saved; applies at the next start";
const board_enabled_flag_applies = "set by --mcp-port until a start without it";
const workspace_root_applies = "saved; applies at the next start";
const workspace_root_flag_applies = "set by --mcp-root until a start without it";

const ResolvedBoardEdits = union(enum) {
    ok: []const Edit,
    refused: []const u8,
};

/// Validates any `server.board.workspace_root` edit against `--mcp-root` lock, `~/` expansion,
/// and existing-directory checks, returning normalized edits with `~/` expanded to an absolute path.
fn resolveBoardEditsForSave(
    arena: std.mem.Allocator,
    io: std.Io,
    locks: *const model_settings.LaunchLocks,
    raw_edits: []const Edit,
) !ResolvedBoardEdits {
    var has_ws = false;
    for (raw_edits) |e| if (std.mem.eql(u8, e.key, "workspace_root")) {
        has_ws = true;
        break;
    };
    if (!has_ws) return .{ .ok = raw_edits };

    const out = try arena.dupe(Edit, raw_edits);
    for (out) |*e| {
        if (!std.mem.eql(u8, e.key, "workspace_root")) continue;
        if (locks.mcp_root.set or server_state.shared().mcp_root_locked) {
            return .{ .refused = "workspace_root is locked by --mcp-root; restart without --mcp-root to change it" };
        }
        const v = e.value orelse continue; // null or "" resets to default ~/.sushi/workspace
        if (v != .string) return .{ .refused = "workspace_root must be an absolute path or ~/... directory" };
        var exp_buf: [std.fs.max_path_bytes]u8 = undefined;
        const expanded = settings_schema.expandWorkspaceRoot(&exp_buf, v.string, io_util.homeDir()) catch |err| {
            return .{ .refused = switch (err) {
                error.HomeNotSet => "workspace_root: HOME is not set; cannot expand '~'",
                else => "workspace_root must be an absolute path or ~/... without '..' or control characters",
            } };
        };
        var dir = std.Io.Dir.openDirAbsolute(io, expanded, .{}) catch |err| {
            return .{ .refused = switch (err) {
                error.AccessDenied, error.PermissionDenied => "workspace_root: no permission to open directory",
                else => "workspace_root must be an existing directory",
            } };
        };
        dir.close(io);
        e.value = .{ .string = try arena.dupe(u8, expanded) };
    }
    return .{ .ok = out };
}

fn applyBoardEdit(io: std.Io, e: Edit) void {
    const eql = std.mem.eql;
    if (eql(u8, e.key, "enabled")) {
        server_state.setBoardEnabled(if (e.value) |v| v.bool else null);
    } else if (eql(u8, e.key, "fast_model")) {
        server_state.setBoardFastModelFile(io, if (e.value) |v| v.string else null);
    } else if (eql(u8, e.key, "default_compact_pct")) {
        server_state.setBoardDefaultCompactPct(if (e.value) |v| std.math.cast(u8, v.integer) else null);
    } else if (eql(u8, e.key, "default_max_turns")) {
        server_state.setBoardDefaultMaxTurns(if (e.value) |v| std.math.cast(u16, v.integer) else null);
    } else if (eql(u8, e.key, "thinking_watchdog_chars")) {
        server_state.setBoardThinkingWatchdogChars(if (e.value) |v| std.math.cast(usize, v.integer) else null);
    } else if (eql(u8, e.key, "default_access")) {
        server_state.setBoardDefaultAccess(if (e.value) |v| model_settings.BoardAccess.parse(v.string) else null);
    }
}

fn boardMessage(locks: *const model_settings.LaunchLocks, plan: Plan) []const u8 {
    var touched_enabled = plan.board_reset;
    var touched_workspace = plan.board_reset;
    var touched_fast = plan.board_reset;
    var touched_other = plan.board_reset;
    for (plan.board_edits) |e| {
        if (std.mem.eql(u8, e.key, "enabled")) {
            touched_enabled = true;
        } else if (std.mem.eql(u8, e.key, "workspace_root")) {
            touched_workspace = true;
        } else if (std.mem.eql(u8, e.key, "fast_model")) {
            touched_fast = true;
        } else {
            touched_other = true;
        }
    }
    if (touched_fast and locks.fast_model.set) {
        return "saved; --fast-model still sets the fast model until a start without it";
    }
    if (touched_enabled or touched_workspace) {
        if (touched_enabled and locks.mcp_port.set) return "saved; --mcp-port still controls the MCP listener until a start without it";
        if (touched_workspace and locks.mcp_root.set) return "saved; --mcp-root still sets the workspace root until a start without it";
        if (touched_fast or touched_other) {
            if (touched_enabled and touched_workspace) return "saved; board enabled and workspace_root apply at the next start, other board settings apply at once";
            if (touched_workspace) return "saved; workspace_root applies at the next start, other board settings apply at once";
            return "saved; board enabled applies at the next start, other board settings apply at once";
        }
        return board_enabled_applies;
    }
    return "applies at once";
}

fn mcpPortMessage(locks: *const model_settings.LaunchLocks) []const u8 {
    return if (locks.mcp_port.set) "saved; the --mcp-port flag still sets the MCP port until a start without it" else "saved; applies at the next start";
}

fn modelsDirMessage(buf: []u8, rescan: anyerror!u32) []const u8 {
    const added = rescan catch return "saved; the rescan failed, use /v1/models/rescan";
    return std.fmt.bufPrint(buf, "saved; models rescanned, {d} added", .{added}) catch "saved; models rescanned";
}

fn applyModelsDir(sch: *scheduler.Scheduler, buf: []u8) []const u8 {
    if (model_settings.shared().launch_locks.models_dir.set) return "saved; the --model-dir flag still sets the directories until a start without it";
    return modelsDirMessage(buf, if (sch.registry.rescan()) |r| r.added else |e| e);
}

fn hfCacheMessage(buf: []u8, rescan: anyerror!model_registry_mod.ModelRegistry.Rescanned) []const u8 {
    const r = rescan catch return "saved; the rescan failed, use /v1/models/rescan";
    if (r.added > 0 and r.removed > 0) return std.fmt.bufPrint(buf, "saved; models rescanned, {d} added, {d} removed", .{ r.added, r.removed }) catch "saved; models rescanned";
    if (r.added > 0) return std.fmt.bufPrint(buf, "saved; models rescanned, {d} added", .{r.added}) catch "saved; models rescanned";
    if (r.removed > 0) return std.fmt.bufPrint(buf, "saved; models rescanned, {d} removed", .{r.removed}) catch "saved; models rescanned";
    return "saved; models rescanned";
}

fn applyHfCache(sch: *scheduler.Scheduler, buf: []u8) []const u8 {
    if (model_settings.shared().launch_locks.hf_cache.set) return "saved; --hf-cache still includes the Hugging Face cache until a start without it";
    return hfCacheMessage(buf, sch.registry.rescan());
}

// ── Tests ──

const testing = std.testing;

fn expectRejected(body: []const u8, status: u16, err_type: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    switch (parseRequest(arena_state.allocator(), body)) {
        .ok => return error.TestExpectedRejection,
        .rejected => |r| {
            try testing.expectEqual(status, r.status);
            try testing.expectEqualStrings(err_type, r.err_type);
        },
    }
}

test "settings api: a removed model key is refused by name as removed" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    switch (parseRequest(arena_state.allocator(), "{\"model\":\"m\",\"set\":{\"mtp_greedy_tail\":true}}")) {
        .ok => return error.TestExpectedRejection,
        .rejected => |r| {
            try testing.expectEqualStrings("unknown_setting", r.err_type);
            try testing.expectEqualStrings("\"mtp_greedy_tail\" is removed: MTP accepts drafts by the exact rule only", r.message);
        },
    }
}

test "settings api: a request names real keys with valid values, or is refused with a named 400" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const ok = parseRequest(arena_state.allocator(),
        \\{"server":{"prefix_cache_disk_gb":40,"models_dir":null},"model":"m","set":{"kv_quant":"8","mtp":null}}
    );
    try testing.expectEqual(@as(usize, 2), ok.ok.server_edits.len);
    try testing.expectEqual(@as(usize, 2), ok.ok.model_edits.len);
    try testing.expect(ok.ok.model_edits[1].value == null);
    try testing.expectEqualStrings("m", ok.ok.model_id.?);

    try expectRejected("{\"model\":\"m\",\"set\":{\"colour\":1}}", 400, "unknown_setting");
    try expectRejected("{\"server\":{\"colour\":1}}", 400, "unknown_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"ssd_prefetch\":101}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"models_dir\":\"relative\"}}", 400, "invalid_setting");
    try expectRejected("{\"set\":{\"mtp\":true}}", 400, "invalid_request_error");
    try expectRejected("{\"colour\":1}", 400, "unknown_setting");
    try expectRejected("{}", 400, "invalid_request_error");
    try expectRejected("[1]", 400, "invalid_request_error");
    try expectRejected("nope", 400, "invalid_request_error");
}

test "settings api: a models_dir that cannot be listed is refused with its own reason, a folder it may not read by permission" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "Models");
    try tmp.dir.createDirPath(io, "locked");
    try tmp.dir.writeFile(io, .{ .sub_path = "notes.txt", .data = "hi\n" });
    try tmp.dir.setFilePermissions(io, "locked", .fromMode(0o000), .{});
    defer tmp.dir.setFilePermissions(io, "locked", .fromMode(0o755), .{}) catch {};
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqual(@as(?[]const u8, null), try modelsDirRefusal(io, try std.fmt.bufPrint(&pb, "{s}/Models/", .{base})));
    try testing.expectEqualStrings("no such folder", (try modelsDirRefusal(io, try std.fmt.bufPrint(&pb, "{s}/missing", .{base}))).?);
    try testing.expectEqualStrings("not a folder", (try modelsDirRefusal(io, try std.fmt.bufPrint(&pb, "{s}/notes.txt", .{base}))).?);
    try testing.expect(std.mem.startsWith(u8, (try modelsDirRefusal(io, try std.fmt.bufPrint(&pb, "{s}/locked", .{base}))).?, "no permission to read this folder"));
}

test "settings api: the update-check keys take a boolean and nothing else" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const ok = parseRequest(arena_state.allocator(), "{\"server\":{\"update_check\":false,\"pack_update_check\":null}}");
    try testing.expectEqual(@as(usize, 2), ok.ok.server_edits.len);
    try testing.expect(!ok.ok.server_edits[0].value.?.bool);
    try testing.expect(ok.ok.server_edits[1].value == null);
    try expectRejected("{\"server\":{\"update_check\":\"off\"}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"pack_update_check\":0}}", 400, "invalid_setting");
}

test "settings api: render reports both update-check keys with their default, file value, and the flag that pins them" {
    var file = try model_settings.parse(testing.allocator, "{\"server\": {\"update_check\": false}}");
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    {
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const srv = parsed.value.object.get("server").?.object;
        const u = srv.get("update_check").?.object;
        try testing.expect(!u.get("file").?.bool);
        try testing.expect(u.get("default").?.bool);
        try testing.expectEqualStrings("file", u.get("source").?.string);
        try testing.expect(!u.get("locked").?.bool);
        try testing.expect(u.get("flag").? == .null);
        const p = srv.get("pack_update_check").?.object;
        try testing.expect(p.get("file").? == .null);
        try testing.expectEqualStrings("default", p.get("source").?.string);
    }
    locks.update_check.pin("--no-update-check", .{});
    locks.pack_update_check.pin("--no-update-check", .{});
    const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    for ([_][]const u8{ "update_check", "pack_update_check" }) |k| {
        const o = parsed.value.object.get("server").?.object.get(k).?.object;
        try testing.expectEqualStrings("flag", o.get("source").?.string);
        try testing.expect(o.get("locked").?.bool);
        try testing.expectEqualStrings("--no-update-check", o.get("flag").?.string);
    }
}

test "settings api: render reports the default port with the file's value, the pinning flag and when it applies" {
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    {
        var file = try model_settings.parse(testing.allocator, "{\"server\": {\"port\": 8080}}");
        defer file.deinit();
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const p = parsed.value.object.get("server").?.object.get("port").?.object;
        try testing.expectEqual(@as(i64, 8080), p.get("file").?.integer);
        try testing.expectEqual(@as(i64, 12345), p.get("default").?.integer);
        try testing.expectEqualStrings("file", p.get("source").?.string);
        try testing.expect(!p.get("locked").?.bool);
        try testing.expect(std.mem.indexOf(u8, p.get("applies").?.string, "next start") != null);
    }
    var empty = try model_settings.parse(testing.allocator, "{}");
    defer empty.deinit();
    locks.port.pin("9000", .{});
    const body = try render(testing.allocator, "/h/s.json", &empty, &.{}, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const p = parsed.value.object.get("server").?.object.get("port").?.object;
    try testing.expect(p.get("file").? == .null);
    try testing.expectEqualStrings("flag", p.get("source").?.string);
    try testing.expect(p.get("locked").?.bool);
    try testing.expectEqualStrings("9000", p.get("flag").?.string);
}

test "settings api: server.port takes a whole port from 1 to 65535 or null, and says a flag still wins" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const ok = parseRequest(arena_state.allocator(), "{\"server\":{\"port\":8080}}");
    try testing.expectEqual(@as(i64, 8080), ok.ok.server_edits[0].value.?.integer);
    try testing.expect(parseRequest(arena_state.allocator(), "{\"server\":{\"port\":null}}").ok.server_edits[0].value == null);
    for ([_][]const u8{ "0", "65536", "-1", "\"80\"", "80.5", "true" }) |bad| {
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"server\":{{\"port\":{s}}}}}", .{bad});
        try expectRejected(body, 400, "invalid_setting");
    }
    var locks: model_settings.LaunchLocks = .{};
    try testing.expect(std.mem.indexOf(u8, portMessage(&locks), "next start") != null);
    locks.port.pin("9000", .{});
    try testing.expect(std.mem.indexOf(u8, portMessage(&locks), "--port flag still sets") != null);
}

test "settings api: server.mcp_port defaults off (0), validates 0..65535, and honors --mcp-port lock" {
    var locks: model_settings.LaunchLocks = .{};
    var empty = try model_settings.parse(testing.allocator, "{}");
    defer empty.deinit();
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    {
        const body = try render(testing.allocator, "/h/s.json", &empty, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const mp = parsed.value.object.get("server").?.object.get("mcp_port").?.object;
        try testing.expect(mp.get("file").? == .null);
        try testing.expectEqual(@as(i64, 0), mp.get("default").?.integer);
        try testing.expectEqual(@as(i64, 12346), mp.get("suggested").?.integer);
        try testing.expect(!mp.get("locked").?.bool);
    }
    var enabled = try model_settings.parse(testing.allocator, "{\"server\":{\"mcp_port\":12346}}");
    defer enabled.deinit();
    {
        const body = try render(testing.allocator, "/h/s.json", &enabled, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const mp = parsed.value.object.get("server").?.object.get("mcp_port").?.object;
        try testing.expectEqual(@as(i64, 12346), mp.get("file").?.integer);
        try testing.expectEqualStrings("file", mp.get("source").?.string);
    }
    for ([_][]const u8{ "-1", "65536", "\"12346\"" }) |bad| {
        var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena_state.deinit();
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"server\":{{\"mcp_port\":{s}}}}}", .{bad});
        try expectRejected(body, 400, "invalid_setting");
    }
    try testing.expect(std.mem.indexOf(u8, mcpPortMessage(&locks), "next start") != null);
    locks.mcp_port.pin("12346", .{});
    try testing.expect(std.mem.indexOf(u8, mcpPortMessage(&locks), "--mcp-port flag still sets") != null);
}

test "settings api: render reports the three wire limits now, the GPU limit in use and the standard command" {
    var locks: model_settings.LaunchLocks = .{};
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30, .total_ram = 48 << 30, .wired_in_use = 40960 << 20, .wire_now = .{
        .iogpu_mb = 41667,
        .global_user_bytes = 38_000_000_000,
        .user_bytes = 36_000_000_000,
    } };
    const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const g = parsed.value.object.get("gpu_limit").?.object;
    try testing.expectEqual(@as(i64, 48 << 30), g.get("total_ram_bytes").?.integer);
    // The sysctls as they read now; the in-use number differs until sushi restarts.
    try testing.expectEqual(@as(i64, 41667), g.get("iogpu_mb").?.integer);
    try testing.expectEqual(@as(i64, 38_000_000_000), g.get("global_user_wire_bytes").?.integer);
    try testing.expectEqual(@as(i64, 36_000_000_000), g.get("user_wire_bytes").?.integer);
    try testing.expectEqual(@as(i64, 40960), g.get("in_use_mb").?.integer);
    try testing.expectEqual(@as(i64, 45056), g.get("standard_mb").?.integer);
    try testing.expectEqualStrings("sudo sysctl iogpu.wired_limit_mb=45056 vm.global_user_wire_limit=47244640256 vm.user_wire_limit=47244640256", g.get("command").?.string);
    // Unknown RAM: no limit to suggest.
    const blind = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(blind);
    const p2 = try std.json.parseFromSlice(std.json.Value, testing.allocator, blind, .{});
    defer p2.deinit();
    try testing.expect(p2.value.object.get("gpu_limit").? == .null);
}

test "settings api: render reports skip_mem_preflight off by default, with the file value and the flag that pins it" {
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    {
        var file = try model_settings.parse(testing.allocator, "{\"server\": {\"skip_mem_preflight\": true}}");
        defer file.deinit();
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const o = parsed.value.object.get("server").?.object.get("skip_mem_preflight").?.object;
        try testing.expect(o.get("file").?.bool);
        try testing.expect(!o.get("default").?.bool);
        try testing.expectEqualStrings("file", o.get("source").?.string);
        try testing.expect(!o.get("locked").?.bool);
        try testing.expect(o.get("flag").? == .null);
        try testing.expectEqualStrings("applies at once", o.get("applies").?.string);
        const update = parsed.value.object.get("server").?.object.get("update_check").?.object;
        try testing.expect(update.get("default").?.bool);
    }
    var empty = try model_settings.parse(testing.allocator, "{}");
    defer empty.deinit();
    locks.skip_mem_preflight.pin("--skip-mem-preflight", .{});
    const body = try render(testing.allocator, "/h/s.json", &empty, &.{}, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const o = parsed.value.object.get("server").?.object.get("skip_mem_preflight").?.object;
    try testing.expectEqualStrings("flag", o.get("source").?.string);
    try testing.expect(o.get("locked").?.bool);
    try testing.expectEqualStrings("--skip-mem-preflight", o.get("flag").?.string);
}

test "settings api: continue_after_thought is on by default, takes a boolean or null at once, and the flag keeps it off" {
    defer server_state.setContinueAfterThought(true);
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    for ([_]struct { file: []const u8, source: []const u8 }{
        .{ .file = "{}", .source = "default" },
        .{ .file = "{\"server\": {\"continue_after_thought\": false}}", .source = "file" },
    }) |c| {
        var file = try model_settings.parse(testing.allocator, c.file);
        defer file.deinit();
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const o = parsed.value.object.get("server").?.object.get("continue_after_thought").?.object;
        try testing.expect(o.get("default").?.bool);
        try testing.expectEqualStrings(c.source, o.get("source").?.string);
        try testing.expect(!o.get("locked").?.bool);
    }
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    try testing.expect(!parseRequest(arena_state.allocator(), "{\"server\":{\"continue_after_thought\":false}}").ok.server_edits[0].value.?.bool);
    try testing.expect(parseRequest(arena_state.allocator(), "{\"server\":{\"continue_after_thought\":null}}").ok.server_edits[0].value == null);
    try expectRejected("{\"server\":{\"continue_after_thought\":\"off\"}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"continue_after_thought\":0}}", 400, "invalid_setting");
    try testing.expectEqualStrings("applies at once", applyContinueAfterThought(&locks, .{ .bool = false }));
    try testing.expect(!server_state.continueAfterThought());
    _ = applyContinueAfterThought(&locks, null);
    try testing.expect(server_state.continueAfterThought());

    // The launch flag outranks the file: off whatever was saved, and a save under it is kept, not applied.
    try testing.expect(!model_settings.continueAfterThought(true, true).value);
    try testing.expect(model_settings.continueAfterThought(false, null).value);
    try testing.expect(!model_settings.continueAfterThought(false, false).value);
    server_state.setContinueAfterThought(false);
    locks.continue_after_thought.pin("--no-continue-after-thought", .{});
    try testing.expect(std.mem.startsWith(u8, applyContinueAfterThought(&locks, .{ .bool = true }), "saved; --no-continue-after-thought"));
    try testing.expect(!server_state.continueAfterThought());
    var empty = try model_settings.parse(testing.allocator, "{\"server\": {\"continue_after_thought\": true}}");
    defer empty.deinit();
    const body = try render(testing.allocator, "/h/s.json", &empty, &.{}, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const o = parsed.value.object.get("server").?.object.get("continue_after_thought").?.object;
    try testing.expectEqualStrings("flag", o.get("source").?.string);
    try testing.expect(o.get("locked").?.bool);
    try testing.expectEqualStrings("--no-continue-after-thought", o.get("flag").?.string);
}

test "settings api: request size limit accepts MiB or null and rejects invalid values" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const plan = parseRequest(arena_state.allocator(), "{\"server\":{\"max_request_mb\":5}}");
    try testing.expect(plan == .ok);
    try testing.expectEqual(@as(i64, 5), plan.ok.server_edits[0].value.?.integer);
    const reset = parseRequest(arena_state.allocator(), "{\"server\":{\"max_request_mb\":null}}");
    try testing.expect(reset == .ok);
    try testing.expect(reset.ok.server_edits[0].value == null);
    try testing.expect(parseRequest(arena_state.allocator(), "{\"server\":{\"max_request_mb\":1024}}") == .ok);
    for ([_][]const u8{ "0", "-1", "1025", "1.5", "\"5\"", "true" }) |value| {
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"server\":{{\"max_request_mb\":{s}}}}}", .{value});
        try expectRejected(body, 400, "invalid_setting");
    }
}

test "settings api: wired_margin_gib accepts 0..32 or null and rejects every other value" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const plan = parseRequest(arena_state.allocator(), "{\"server\":{\"wired_margin_gib\":8}}");
    try testing.expectEqual(@as(i64, 8), plan.ok.server_edits[0].value.?.integer);
    try testing.expect(parseRequest(arena_state.allocator(), "{\"server\":{\"wired_margin_gib\":null}}").ok.server_edits[0].value == null);
    for ([_][]const u8{ "0", "1", "32" }) |value| {
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"server\":{{\"wired_margin_gib\":{s}}}}}", .{value});
        try testing.expect(parseRequest(arena_state.allocator(), body) == .ok);
    }
    for ([_][]const u8{ "-1", "33", "1.5", "\"4\"", "true" }) |value| {
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"server\":{{\"wired_margin_gib\":{s}}}}}", .{value});
        try expectRejected(body, 400, "invalid_setting");
    }
}

test "settings api: a saved safety margin reaches the margin the ceiling reads at once, and the launch flag outranks it" {
    const flag_was = runtime_state.shared().wired_margin_flag_bytes;
    defer runtime_state.shared().wired_margin_flag_bytes = flag_was;
    defer server_state.setWiredMarginFile(null);
    runtime_state.shared().wired_margin_flag_bytes = null;
    var locks: model_settings.LaunchLocks = .{};
    try testing.expectEqual(@as(u64, 0), server_state.wiredMarginBytes());
    try testing.expectEqualStrings("applies at once: the next request and the next load use it", applyWiredMargin(&locks, .{ .integer = 6 }, false));
    try testing.expectEqual(@as(u64, 6) << 30, server_state.wiredMarginBytes());
    _ = applyWiredMargin(&locks, null, false);
    try testing.expectEqual(@as(u64, 0), server_state.wiredMarginBytes());

    runtime_state.shared().wired_margin_flag_bytes = 3 << 30;
    locks.wired_margin_gib.pin("3", .{});
    try testing.expectEqualStrings("saved; --wired-margin-gib still sets the margin until a start without it", applyWiredMargin(&locks, .{ .integer = 6 }, false));
    try testing.expectEqual(@as(u64, 3) << 30, server_state.wiredMarginBytes());
}

test "a saved margin of 0 is 0 in the file, the readback and a fresh process" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().wired_margin_flag_bytes = null;
    model_settings.shared().launch_locks = .{};
    server_state.setWiredMarginFile(null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, null);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var host: TestHost = .{ .io = testing.io, .path = path };
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"wired_margin_gib\":0}}").ok, "", null) == .saved);
    try testing.expectEqual(@as(u64, 0), server_state.wiredMarginBytes());
    const text = try tmp.dir.readFileAlloc(testing.io, "model-settings.json", a, .limited(1 << 16));
    const on_disk = try std.json.parseFromSlice(std.json.Value, a, text, .{});
    defer on_disk.deinit();
    try testing.expectEqual(@as(i64, 0), on_disk.value.object.get("server").?.object.get("wired_margin_gib").?.integer);
    var reloaded = try model_settings.parse(a, text);
    defer reloaded.deinit();
    try testing.expectEqual(@as(?u32, 0), model_settings.server(&reloaded).wired_margin_gib);
    server_state.setWiredMarginFile(null);
    try testing.expectEqual(@as(u64, 0), server_state.wiredMarginBytes());
    server_state.setWiredMarginFile(model_settings.server(&reloaded).wired_margin_gib);
    try testing.expectEqual(@as(u64, 0), server_state.wiredMarginBytes());
    const body = try render(a, path, &reloaded, &.{}, &model_settings.shared().launch_locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const o = parsed.value.object.get("server").?.object.get("wired_margin_gib").?.object;
    try testing.expectEqual(@as(i64, 0), o.get("file").?.integer);
    try testing.expectEqualStrings("file", o.get("source").?.string);
    try testing.expectEqual(@as(i64, 0), o.get("min").?.integer);
}

test "settings api: render reports server.max_concurrent from the file, the default of 1 or the launch flag that pins it" {
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    const cases = [_]struct { file: []const u8, flag: ?[]const u8, source: []const u8 }{
        .{ .file = "{\"server\": {\"max_concurrent\": 3}}", .flag = null, .source = "file" },
        .{ .file = "{}", .flag = null, .source = "default" },
        .{ .file = "{\"server\": {\"max_concurrent\": 3}}", .flag = "4", .source = "flag" },
    };
    for (cases) |c| {
        locks.max_concurrent = .{};
        if (c.flag) |f| locks.max_concurrent.pin("{s}", .{f});
        var file = try model_settings.parse(testing.allocator, c.file);
        defer file.deinit();
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const o = parsed.value.object.get("server").?.object.get("max_concurrent").?.object;
        try testing.expectEqualStrings(c.source, o.get("source").?.string);
        try testing.expectEqual(c.flag != null, o.get("locked").?.bool);
        try testing.expectEqual(@as(i64, 1), o.get("default").?.integer);
        try testing.expectEqual(@as(i64, 1), o.get("min").?.integer);
        try testing.expectEqual(@as(i64, sched_policy.MAX_BATCH_GROUP), o.get("max").?.integer);
        if (c.flag) |f| try testing.expectEqualStrings(f, o.get("flag").?.string) else try testing.expect(o.get("flag").? == .null);
        if (std.mem.eql(u8, c.source, "file")) try testing.expectEqual(@as(i64, 3), o.get("file").?.integer) else try testing.expect(o.get("file").? == .integer or o.get("file").? == .null);
    }
}

test "settings api: a saved server.max_concurrent reaches the next load and ends a stored load failure; the launch flag keeps it from moving anything" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    const flag_was = runtime_state.shared().max_concurrent_flag;
    defer runtime_state.shared().max_concurrent_flag = flag_was;
    runtime_state.shared().wired_margin_flag_bytes = null;
    runtime_state.shared().max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);
    model_settings.shared().launch_locks = .{};
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, null);
    var host: TestHost = .{ .io = testing.io, .path = path };
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"max_concurrent\":3}}").ok, "", null) == .saved);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_all }, host.events[0..host.n_events]);
    try testing.expectEqual(@as(?u32, 3), server_state.maxConcurrentFile());

    var held: TestHost = .{ .io = testing.io, .path = path };
    model_settings.shared().launch_locks.max_concurrent.pin("4", .{});
    const kept = try save(&held, a, testing.io, path, parseRequest(a, "{\"server\":{\"max_concurrent\":2}}").ok, "", null);
    try testing.expect(kept == .saved);
    try testing.expect(std.mem.startsWith(u8, kept.saved[0], "saved; --max-concurrent still"));
    try testing.expectEqual(@as(usize, 0), held.count(.forget_all));
    model_settings.shared().launch_locks = .{};

    var cleared: TestHost = .{ .io = testing.io, .path = path };
    try testing.expect(try save(&cleared, a, testing.io, path, parseRequest(a, "{\"server\":{\"max_concurrent\":null}}").ok, "", null) == .saved);
    try testing.expectEqual(@as(?u32, null), server_state.maxConcurrentFile());
    try testing.expectEqual(@as(usize, 1), cleared.count(.forget_all));
}

test "settings api: render reports the safety margin from the file, the default or the launch flag that pins it" {
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    const cases = [_]struct { file: []const u8, flag: ?[]const u8, source: []const u8 }{
        .{ .file = "{\"server\": {\"wired_margin_gib\": 8}}", .flag = null, .source = "file" },
        .{ .file = "{}", .flag = null, .source = "default" },
        .{ .file = "{\"server\": {\"wired_margin_gib\": 8}}", .flag = "3", .source = "flag" },
    };
    for (cases) |c| {
        locks.wired_margin_gib = .{};
        if (c.flag) |f| locks.wired_margin_gib.pin("{s}", .{f});
        var file = try model_settings.parse(testing.allocator, c.file);
        defer file.deinit();
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const o = parsed.value.object.get("server").?.object.get("wired_margin_gib").?.object;
        try testing.expectEqualStrings(c.source, o.get("source").?.string);
        try testing.expectEqual(c.flag != null, o.get("locked").?.bool);
        try testing.expectEqual(@as(i64, model_settings.default_wired_margin_gib), o.get("default").?.integer);
        try testing.expectEqual(@as(i64, model_settings.wired_margin_gib_min), o.get("min").?.integer);
        try testing.expectEqual(@as(i64, model_settings.wired_margin_gib_max), o.get("max").?.integer);
        if (c.flag) |f| try testing.expectEqualStrings(f, o.get("flag").?.string) else try testing.expect(o.get("flag").? == .null);
        if (std.mem.eql(u8, c.source, "default")) try testing.expect(o.get("file").? == .null) else try testing.expectEqual(@as(i64, 8), o.get("file").?.integer);
        try testing.expectEqualStrings(if (c.flag != null) "set by --wired-margin-gib until a start without it" else "applies at once: the next request and the next load use it", o.get("applies").?.string);
    }
}

test "settings api: skip_mem_preflight takes a boolean or null, reaches the next load at once, and a pinning flag keeps it on" {
    defer scheduler.setSkipMemPreflight(false);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    try testing.expect(parseRequest(arena_state.allocator(), "{\"server\":{\"skip_mem_preflight\":true}}").ok.server_edits[0].value.?.bool);
    try expectRejected("{\"server\":{\"skip_mem_preflight\":\"on\"}}", 400, "invalid_setting");
    var locks: model_settings.LaunchLocks = .{};
    try testing.expectEqualStrings("applies at once", applySkipMemPreflight(&locks, .{ .bool = true }));
    try testing.expect(scheduler.skipMemPreflight());
    _ = applySkipMemPreflight(&locks, null);
    try testing.expect(!scheduler.skipMemPreflight());
    scheduler.setSkipMemPreflight(true);
    locks.skip_mem_preflight.pin("--skip-mem-preflight", .{});
    _ = applySkipMemPreflight(&locks, .{ .bool = false });
    try testing.expect(scheduler.skipMemPreflight());
}

test "settings api: a kv_quant request in any spelling is stored as its choice name; a value the loader would not read is refused" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    for ([_][]const u8{ "0", "16", "\"16\"", "\"off\"" }) |spelling| {
        const body = try std.fmt.allocPrint(arena_state.allocator(), "{{\"model\":\"m\",\"set\":{{\"kv_quant\":{s}}}}}", .{spelling});
        const parsed = parseRequest(arena_state.allocator(), body);
        try testing.expectEqualStrings("off", parsed.ok.model_edits[0].value.?.string);
    }
    const eight = parseRequest(arena_state.allocator(), "{\"model\":\"m\",\"set\":{\"kv_quant\":8}}");
    try testing.expectEqualStrings("8", eight.ok.model_edits[0].value.?.string);
    try expectRejected("{\"model\":\"m\",\"set\":{\"kv_quant\":5}}", 400, "invalid_setting");
}

test "settings api: the SSD message says running tiers only when one was resized; models_dir reports what the rescan added" {
    try testing.expectEqualStrings("applied to the running tiers", cacheBudgetMessage(1));
    try testing.expectEqualStrings("saved; applies at the next model load", cacheBudgetMessage(0));
    var buf: [160]u8 = undefined;
    try testing.expectEqualStrings("saved; models rescanned, 2 added", modelsDirMessage(&buf, 2));
    try testing.expectEqualStrings("saved; the rescan failed, use /v1/models/rescan", modelsDirMessage(&buf, error.OutOfMemory));
}

test "settings api: render names the keys a model honours, what a loaded model loaded with, and the tiers in force" {
    var file = try model_settings.parse(testing.allocator,
        \\{"/m/a": {"kv_quant": 0}, "/m/b": {"kv_quant": "8"}}
    );
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{ .id = "a", .path = "/m/a", .state = "ready", .bytes = 5, .fit = .{ .arch = "prefetcher", .prefetch = true, .streams_experts = true, .has_vision = true }, .loaded = .{ .ctx_size = 4096, .kv_quant = null, .ssd_budget_gb = 60 }, .tier = .{ .cap_bytes = 2 << 30, .used_bytes = 7 } },
        .{ .id = "b", .path = "/m/b", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false } },
    };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const cache = root.get("server").?.object.get("prefix_cache_disk_gb").?.object;
    try testing.expectEqual(@as(i64, 2 << 30), cache.get("effective_bytes").?.integer);
    try testing.expectEqual(@as(i64, 20 << 30), cache.get("ask_bytes").?.integer);
    const tier = cache.get("running_tiers").?.array.items[0].object;
    try testing.expectEqualStrings("a", tier.get("model").?.string);
    try testing.expectEqual(@as(i64, 7), tier.get("used_bytes").?.integer);

    const a = root.get("models").?.array.items[0].object;
    var has_prefetch = false;
    for (a.get("keys").?.array.items) |k| {
        try testing.expect(!std.mem.eql(u8, k.string, "kv_quant"));
        if (std.mem.eql(u8, k.string, "ssd_prefetch")) has_prefetch = true;
    }
    try testing.expect(has_prefetch);
    const lw = a.get("loaded_with").?.object;
    try testing.expectEqual(@as(i64, 4096), lw.get("ctx_size").?.integer);
    try testing.expect(lw.get("kv_quant").? == .null);
    try testing.expectEqualStrings("off", a.get("settings").?.object.get("kv_quant").?.object.get("file").?.string);

    const b = root.get("models").?.array.items[1].object;
    try testing.expect(b.get("loaded_with").? == .null);
    for (b.get("keys").?.array.items) |k| try testing.expect(!std.mem.startsWith(u8, k.string, "ssd_"));
}

test "settings api: a saved value the loader ignores is reported on its key as invalid, with the value and what the key takes" {
    // A cache bias saved under the old 0 to 8 range, beside a valid saved value and a key never saved.
    var file = try model_settings.parse(testing.allocator,
        \\{"/m/a": {"expert_cache_bias": 3, "kv_quant": "8"}}
    );
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{ .id = "a", .path = "/m/a", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "prefetcher", .prefetch = true, .cache_bias = true, .streams_experts = true, .has_vision = true } },
    };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const settings = parsed.value.object.get("models").?.array.items[0].object.get("settings").?.object;
    const bias = settings.get("expert_cache_bias").?.object;
    try testing.expect(bias.get("file").? == .null);
    try testing.expectEqualStrings("default", bias.get("source").?.string);
    const bad = bias.get("invalid").?.object;
    try testing.expectEqualStrings("expert_cache_bias", bad.get("key").?.string);
    try testing.expectEqual(@as(i64, 3), bad.get("value").?.integer);
    try testing.expectEqualStrings("one of off, verylow, low, medium, high, max, auto, or a number from 0 to 2", bad.get("expected").?.string);
    try testing.expect(settings.get("kv_quant").?.object.get("invalid") == null);
    try testing.expect(settings.get("ssd_budget_gb").?.object.get("invalid") == null);
}

test "settings api: each model lists the limits its arch and pack put on its keys, and nothing for a key it does not constrain" {
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{ .id = "latent", .path = "/m/a", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .kv_choices = &.{ "off", "0", "16", "6", "8" }, .serves_mtp = false, .context_cap = 131072 } },
        .{ .id = "dropped", .path = "/m/b", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "b", .streams_experts = true, .has_vision = false, .head_streams = false } },
        .{ .id = "plain", .path = "/m/c", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "c", .streams_experts = true, .has_vision = true } },
        .{ .id = "bare", .path = "/m/d", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "prefetcher", .prefetch = true, .streams_experts = true, .has_vision = true, .template_preserves_thinking = false } },
    };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const models = parsed.value.object.get("models").?.array.items;

    const latent = models[0].object.get("limits").?.object;
    const kv = latent.get("kv_quant").?.object;
    try testing.expectEqual(@as(usize, 3), kv.get("choices").?.array.items.len);
    try testing.expectEqualStrings("6", kv.get("choices").?.array.items[1].string);
    try testing.expect(latent.get("mtp").?.object.get("disabled").?.bool);
    try testing.expect(latent.get("mtp").?.object.get("why").?.string.len > 0);
    try testing.expectEqual(@as(i64, 131072), latent.get("ctx_size").?.object.get("max").?.integer);

    const dropped = models[1].object.get("limits").?.object;
    try testing.expectEqualStrings("memory_budget_gb", dropped.get("mtp").?.object.get("unset").?.array.items[0].string);
    try testing.expectEqualStrings("weight_budget_gb", dropped.get("mtp").?.object.get("unset").?.array.items[1].string);
    try testing.expectEqualStrings("ssd_budget_gb", dropped.get("mtp").?.object.get("unset").?.array.items[2].string);
    try testing.expect(dropped.get("kv_quant") == null);

    const plain = models[2].object.get("limits").?.object;
    for ([_][]const u8{ "kv_quant", "mtp", "ctx_size", "memory_budget_gb", "weight_budget_gb", "vision", "preserve_thinking" }) |k| try testing.expect(plain.get(k) == null);
    try testing.expectEqualStrings("weight_budget_gb", plain.get("ssd_budget_gb").?.object.get("unset").?.array.items[0].string);
    try testing.expect(plain.get("ssd_prefetch").?.object.get("disabled").?.bool);

    const bare = models[3].object.get("limits").?.object;
    try testing.expect(bare.get("kv_quant").?.object.get("disabled").?.bool);
    try testing.expect(bare.get("preserve_thinking").?.object.get("disabled").?.bool);
    try testing.expect(bare.get("ssd_prefetch") == null);
}

test "settings api: a save the model cannot honour is refused with its reason, a removal never" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const latent: model_settings.Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .kv_choices = &.{ "off", "0", "16", "6", "8" }, .serves_mtp = false };
    const four = refusalMessage(arena, latent, null, &.{.{ .key = "kv_quant", .value = .{ .string = "4" } }}).?;
    try testing.expect(std.mem.indexOf(u8, four, "\"kv_quant\"") != null);
    try testing.expect(refusalMessage(arena, latent, null, &.{.{ .key = "kv_quant", .value = .{ .string = "off" } }}) == null);
    const mtp = refusalMessage(arena, latent, null, &.{.{ .key = "mtp", .value = .{ .bool = false } }}).?;
    try testing.expect(std.mem.indexOf(u8, mtp, "speculative head") != null);
    try testing.expect(refusalMessage(arena, latent, null, &.{.{ .key = "mtp", .value = null }}) == null);
}

test "settings api: render reports the file's value, the pinning flag and the winner per key" {
    var file = try model_settings.parse(testing.allocator,
        \\{"/m/a": {"kv_quant": "4", "ssd_prefetch": 200, "mtp": false}, "server": {"prefix_cache_disk_gb": 30}}
    );
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    locks.modelMut("mtp").pin("on", .{});
    const rows = [_]ModelRow{.{ .id = "a", .path = "/m/a", .state = "ready", .bytes = 5 }};
    const body = try render(testing.allocator, "/h/model-settings.json", &file, &rows, &locks, .{ .default_models_dir = "/h/.sushi/models", .boot_roots = &.{"/h/.sushi/models"}, .ask_bytes = 30 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const cache = root.get("server").?.object.get("prefix_cache_disk_gb").?.object;
    try testing.expectEqual(@as(i64, 30), cache.get("file").?.integer);
    try testing.expectEqualStrings("file", cache.get("source").?.string);
    try testing.expect(!cache.get("locked").?.bool);
    // A saved size leaves the size "Use default" goes back to.
    try testing.expectEqual(@as(i64, @intCast(disk_placement.DEFAULT_DISK_CAP)), cache.get("default_bytes").?.integer);
    const s = root.get("models").?.array.items[0].object.get("settings").?.object;
    try testing.expectEqualStrings("file", s.get("kv_quant").?.object.get("source").?.string);
    try testing.expectEqualStrings("4", s.get("kv_quant").?.object.get("file").?.string);
    // The loader ignores 200 for ssd_prefetch, so the editor sees no file value.
    try testing.expect(s.get("ssd_prefetch").?.object.get("file").? == .null);
    try testing.expectEqualStrings("default", s.get("ssd_prefetch").?.object.get("source").?.string);
    const mtp = s.get("mtp").?.object;
    try testing.expectEqualStrings("flag", mtp.get("source").?.string);
    try testing.expect(mtp.get("locked").?.bool);
    try testing.expect(!mtp.get("file").?.bool);
    try testing.expectEqual(@as(usize, model_settings.model_keys.len), root.get("model_keys").?.array.items.len);
}

test "settings api: a ready model reports the default each key resolves to; an unloaded one reports none" {
    if (arch_config.ofConfigType("deepseek_v41") == null) return error.SkipZigTest;
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const dsv41 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 1_048_576, .serve_defaults = arch_config.releaseServeDefaults("dsv41") };
    const rows = [_]ModelRow{
        .{ .id = "ready", .path = "/m/a", .state = "ready", .bytes = 5, .defaults = resolvedDefaults(&dsv41) },
        .{ .id = "cold", .path = "/m/b", .state = "unloaded", .bytes = 5 },
    };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const models = parsed.value.object.get("models").?.array.items;
    const d = models[0].object.get("defaults").?.object;
    try testing.expectEqual(@as(i64, 256_000), d.get("max_tokens").?.integer);
    try testing.expect(d.get("mtp").?.bool);
    try testing.expect(d.get("preserve_thinking").?.bool);
    try testing.expectEqual(@as(i64, 0), d.get("ssd_prefetch").?.integer);
    // Measured at load, so never guessed.
    try testing.expect(d.get("ctx_size") == null);
    try testing.expect(d.get("ssd_budget_gb") == null);
    try testing.expect(models[1].object.get("defaults").? == .null);
    // Every model's prefill chunk keys are a choice of six widths, defaulting to the model's own.
    const keys = parsed.value.object.get("model_keys").?.array.items;
    for (keys) |k| {
        const key = k.object;
        if (!std.mem.startsWith(u8, key.get("name").?.string, "prefill_chunk_")) continue;
        try testing.expectEqualStrings("choice", key.get("type").?.string);
        try testing.expectEqual(@as(usize, 6), key.get("choices").?.array.items.len);
    }
    try testing.expectEqual(@as(i64, @intCast(settings_resolve.defaultChunkMax(&dsv41))), d.get("prefill_chunk_max").?.integer);
    try testing.expectEqual(@as(i64, 512), d.get("prefill_chunk_min").?.integer);
}

test "settings api: max_concurrent and max_kv_tokens are offered with their defaults, and an exclusive model refuses more than one" {
    if (arch_config.ofConfigType("deepseek_v41") == null) return error.SkipZigTest;
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().max_concurrent_flag = null;
    server_state.setMaxConcurrentFile(null);
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const dsv41 = model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 1_048_576, .expert_resident = true, .serve_defaults = arch_config.releaseServeDefaults("dsv41") };
    const rows = [_]ModelRow{.{ .id = "ready", .path = "/m/a", .state = "ready", .bytes = 5, .defaults = resolvedDefaults(&dsv41), .fit = arch_flags.settingsFit(&dsv41) }};
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    var seen_concurrent = false;
    var seen_kv = false;
    for (root.get("model_keys").?.array.items) |k| {
        const key = k.object;
        if (std.mem.eql(u8, key.get("name").?.string, "max_concurrent")) {
            seen_concurrent = true;
            try testing.expectEqualStrings("int", key.get("type").?.string);
            try testing.expectEqual(@as(i64, 1), key.get("min").?.integer);
        }
        if (std.mem.eql(u8, key.get("name").?.string, "max_kv_tokens")) {
            seen_kv = true;
            try testing.expectEqualStrings("int", key.get("type").?.string);
            try testing.expectEqual(@as(i64, 0), key.get("min").?.integer);
        }
    }
    try testing.expect(seen_concurrent and seen_kv);
    const d = root.get("models").?.array.items[0].object.get("defaults").?.object;
    // No flag, no key and no saved server key: one request at a time.
    try testing.expectEqual(@as(i64, 1), d.get("max_concurrent").?.integer);
    try testing.expectEqual(@as(i64, 0), d.get("max_kv_tokens").?.integer);

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    // A resident DeepSeek load batches rows, so its config is not "fixed at 1".
    const fit = arch_flags.settingsFit(&dsv41);
    try testing.expect(refusalMessage(arena_state.allocator(), fit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = 2 } }}) == null);
    try testing.expect(refusalMessage(arena_state.allocator(), fit, null, &.{.{ .key = "max_kv_tokens", .value = .{ .integer = 4096 } }}) == null);
    // An exclusive-decode config is fixed at 1 with its reason.
    const sfit: model_settings.Fit = .{ .arch = "exclusive_arch", .streams_experts = false, .has_vision = false, .exclusive_decode = true, .max_concurrent_cap = 1 };
    try testing.expectEqual(@as(u32, 1), model_settings.limit("max_concurrent", sfit).max);
    const why = refusalMessage(arena_state.allocator(), sfit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = 2 } }}).?;
    try testing.expect(std.mem.indexOf(u8, why, "one request at a time") != null);

    // A non-exclusive model takes no more rows than its own batched tick carries.
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    const qfit = arch_flags.settingsFit(&qwen);
    const qcap = qfit.max_concurrent_cap;
    try testing.expectEqual(qcap, model_settings.limit("max_concurrent", qfit).max);
    const cap_why = refusalMessage(arena_state.allocator(), qfit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = @intCast(qcap + 1) } }}).?;
    try testing.expect(std.mem.indexOf(u8, cap_why, "joins at most this many") != null);
    try testing.expect(refusalMessage(arena_state.allocator(), qfit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = @intCast(qcap) } }}) == null);
}

test "settings api: a model's default max_concurrent is the value it inherits from the launch flag or the saved server key" {
    const flag_was = runtime_state.shared().max_concurrent_flag;
    defer runtime_state.shared().max_concurrent_flag = flag_was;
    defer server_state.setMaxConcurrentFile(null);
    runtime_state.shared().max_concurrent_flag = null;
    const qwen = model_mod.ModelConfig{ .model_type = "qwen4_exp", .overrides = .{ .max_concurrent = 2 } };
    server_state.setMaxConcurrentFile(null);
    try testing.expectEqual(@as(?u32, 1), resolvedDefaults(&qwen).max_concurrent);
    server_state.setMaxConcurrentFile(3);
    try testing.expectEqual(@as(?u32, 3), resolvedDefaults(&qwen).max_concurrent);
    runtime_state.shared().max_concurrent_flag = 4;
    try testing.expectEqual(@as(?u32, 4), resolvedDefaults(&qwen).max_concurrent);
}

test "settings api: the removed prefix-cache entry key is refused by name" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const parsed = parseRequest(arena_state.allocator(), "{\"model\":\"m\",\"set\":{\"prefix_cache_entries\":32}}");
    try testing.expectEqual(@as(u32, 400), parsed.rejected.status);
    try testing.expect(std.mem.indexOf(u8, parsed.rejected.message, "prefix_cache_entries") != null);
    try testing.expect(std.mem.indexOf(u8, parsed.rejected.message, "removed") != null);
}

test "settings api: the resolved defaults ignore the file's values the config was stamped with" {
    var stamped = model_mod.ModelConfig{ .model_type = "qwen4_exp", .max_position_embeddings = 262_144 };
    model_load.applyModelSettings(&stamped, .{ .max_tokens = 999, .mtp = false, .kv_quant = kv_quant_mod.KVQuantConfig.affine(4), .vision = false, .ssd_prefetch = .{ .pct = 40 } });
    const d = resolvedDefaults(&stamped);
    try testing.expectEqual(@as(?u32, request_policy.ENGINE_DEFAULT_MAX_TOKENS), d.max_tokens);
    try testing.expectEqual(@as(?bool, true), d.mtp);
    try testing.expectEqual(@as(u8, 8), d.kv_quant.?.bits);
    try testing.expectEqual(@as(?bool, true), d.vision);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 0 }), d.ssd_prefetch);
    // What it was stamped with is still what the model loaded with.
    try testing.expectEqual(@as(?u32, 999), loadedWith(&stamped).max_tokens);
}

test "settings api: a model save is judged against the file it rewrites, so two concurrent saves never land a pair either alone is refused for" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const saved_globals = SavedGlobals.take();
    defer saved_globals.restore();
    // A streamed model whose MTP head cannot run while its experts stream: `mtp` is refused while `ssd_budget_gb` is set.
    const fit: model_settings.Fit = .{ .arch = "a", .streams_experts = true, .has_vision = false, .head_streams = false };
    // Save A asked for `mtp` when the file had no budget; save B's budget landed before A took the write lock.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, "{\"/m/a\":{\"ssd_budget_gb\":20}}");
    var host: TestHost = .{ .io = testing.io, .path = path };
    const outcome = try save(&host, a, testing.io, path, parseRequest(a, "{\"model\":\"m\",\"set\":{\"mtp\":true}}").ok, "/m/a", fit);
    try testing.expect(outcome == .refused);
    try testing.expect(std.mem.indexOf(u8, outcome.refused, "\"mtp\"") != null);
    try testing.expectEqual(@as(usize, 0), host.count(.write));
    // The same save against a file with no budget lands.
    const path2 = try savedFile(&tmp, &path_buf, "{}");
    var host2: TestHost = .{ .io = testing.io, .path = path2 };
    try testing.expect(try save(&host2, a, testing.io, path2, parseRequest(a, "{\"model\":\"m\",\"set\":{\"mtp\":true}}").ok, "/m/a", fit) == .saved);
}

test "settings api: a max_kv_tokens save below the --ctx-size in force is refused naming the flag, with or without a file ctx_size" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const saved_globals = SavedGlobals.take();
    defer saved_globals.restore();
    const fit: model_settings.Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, "{}");
    var host: TestHost = .{ .io = testing.io, .path = path };
    const body = "{\"model\":\"m\",\"set\":{\"max_kv_tokens\":4096}}";
    // No flag and no file ctx_size: nothing to be above.
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, body).ok, "/m/a", fit) == .saved);
    model_settings.shared().launch_locks.modelMut("ctx_size").pin("{d}", .{65536});
    const refused = try save(&host, a, testing.io, path, parseRequest(a, body).ok, "/m/a", fit);
    try testing.expect(refused == .refused);
    try testing.expect(std.mem.indexOf(u8, refused.refused, "\"max_kv_tokens\"") != null);
    try testing.expect(std.mem.indexOf(u8, refused.refused, "--ctx-size 65536 is above this model's max_kv_tokens 4096") != null);
    // A budget the flag fits, and removing the budget, are never blocked by it.
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"model\":\"m\",\"set\":{\"max_kv_tokens\":65536}}").ok, "/m/a", fit) == .saved);
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"model\":\"m\",\"set\":{\"max_kv_tokens\":null}}").ok, "/m/a", fit) == .saved);
}

test "settings api: max_tokens round-trips as a positive integer and is refused above the context window" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const ok = parseRequest(arena_state.allocator(), "{\"model\":\"m\",\"set\":{\"max_tokens\":32000}}");
    try testing.expectEqual(@as(i64, 32000), ok.ok.model_edits[0].value.?.integer);
    try expectRejected("{\"model\":\"m\",\"set\":{\"max_tokens\":0}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"max_tokens\":\"big\"}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"max_tokens\":1.5}}", 400, "invalid_setting");
    const fit: model_settings.Fit = .{ .arch = "a", .streams_experts = false, .has_vision = false, .context_cap = 131072 };
    const edit = [_]Edit{.{ .key = "max_tokens", .value = .{ .integer = 200_000 } }};
    const msg = refusalMessage(arena_state.allocator(), fit, null, &edit).?;
    try testing.expect(std.mem.indexOf(u8, msg, "\"max_tokens\"") != null);
    try testing.expect(std.mem.indexOf(u8, msg, "131072") != null);
    try testing.expect(refusalMessage(arena_state.allocator(), fit, null, &.{.{ .key = "max_tokens", .value = .{ .integer = 131072 } }}) == null);
}

test "settings api: temperature, top_p and top_k bounds, clean defaults, and live hot-apply with null clear" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    // Round-trips: temperature 0 (greedy) and top_k 0 (off) are real values.
    const ok = parseRequest(a, "{\"model\":\"m\",\"set\":{\"temperature\":0,\"top_p\":0.95,\"top_k\":0}}");
    try testing.expectEqual(@as(usize, 3), ok.ok.model_edits.len);
    // top_p strictly enforces (0, 1]: 0 and anything above 1 are refused.
    try expectRejected("{\"model\":\"m\",\"set\":{\"top_p\":0}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"top_p\":1.5}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"temperature\":2.5}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"temperature\":-0.1}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"top_k\":1001}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"top_k\":1.5}}", 400, "invalid_setting");
    // The spec advertises min_exclusive so the WebUI rejects top_p 0 too.
    const tp_spec = model_settings.findKey(&model_settings.model_keys, "top_p").?;
    try testing.expect(tp_spec.min_exclusive);
    var spec_buf: [64]u8 = undefined;
    try testing.expectEqualStrings("a number above 0 and at most 1", model_settings.expectedText(&spec_buf, tp_spec));

    // Clean defaults: f32 pack values serialize as 0.6 / 0.95, not f32->f64 drift.
    var cfg = model_mod.ModelConfig{ .gen_temperature = 0.6, .gen_top_p = 0.95, .gen_top_k = 20 };
    const defs = resolvedDefaults(&cfg);
    try testing.expectEqual(@as(?f64, 0.6), defs.temperature);
    try testing.expectEqual(@as(?f64, 0.95), defs.top_p);
    try testing.expectEqual(@as(?u32, 20), defs.top_k);
    try testing.expectEqualStrings("0.6", try std.fmt.allocPrint(a, "{d}", .{defs.temperature.?}));
    try testing.expectEqualStrings("0.95", try std.fmt.allocPrint(a, "{d}", .{defs.top_p.?}));
    // No pack values: the engine fallbacks.
    var bare = model_mod.ModelConfig{};
    const bare_defs = resolvedDefaults(&bare);
    try testing.expectEqual(@as(?f64, 1.0), bare_defs.temperature);
    try testing.expectEqual(@as(?f64, 1.0), bare_defs.top_p);
    try testing.expectEqual(@as(?u32, 0), bare_defs.top_k);
    // loadedWith reads back what the load stamped.
    try testing.expectEqual(@as(?f64, null), loadedWith(&cfg).temperature);
    cfg.overrides.temperature = 0;
    cfg.overrides.top_p = 0.95;
    cfg.overrides.top_k = 0;
    try testing.expectEqual(@as(?f64, 0), loadedWith(&cfg).temperature);
    try testing.expectEqual(@as(?f64, 0.95), loadedWith(&cfg).top_p);
    try testing.expectEqual(@as(?u32, 0), loadedWith(&cfg).top_k);
    // overrideValue emits whole numbers as integers, fractions as floats.
    try testing.expectEqual(@as(i64, 0), overrideValue(loadedWith(&cfg), "temperature").?.integer);
    try testing.expectEqual(@as(f64, 0.95), overrideValue(loadedWith(&cfg), "top_p").?.float);
    try testing.expectEqual(@as(i64, 0), overrideValue(loadedWith(&cfg), "top_k").?.integer);

    // Live hot-apply on a ready entry, including a null clear back to unset.
    var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/tmp/m", 1);
    entry.state = .ready;
    entry.config = &cfg;
    defer entry.config = null;
    const locks: model_settings.LaunchLocks = .{};
    const set_edits = [_]Edit{
        .{ .key = "temperature", .value = .{ .float = 0.3 } },
        .{ .key = "top_p", .value = .{ .float = 0.9 } },
        .{ .key = "top_k", .value = .{ .integer = 40 } },
    };
    const res = applyModelEditsOnEntry(a, entry, &set_edits, &locks);
    try testing.expectEqual(@as(usize, 3), res.applied);
    try testing.expectEqual(@as(?f64, 0.3), cfg.overrides.temperature);
    try testing.expectEqual(@as(?f64, 0.9), cfg.overrides.top_p);
    try testing.expectEqual(@as(?u32, 40), cfg.overrides.top_k);
    const clear_edits = [_]Edit{
        .{ .key = "temperature", .value = null },
        .{ .key = "top_p", .value = null },
        .{ .key = "top_k", .value = null },
    };
    const cleared = applyModelEditsOnEntry(a, entry, &clear_edits, &locks);
    try testing.expectEqual(@as(usize, 3), cleared.applied);
    try testing.expectEqual(@as(?f64, null), cfg.overrides.temperature);
    try testing.expectEqual(@as(?f64, null), cfg.overrides.top_p);
    try testing.expectEqual(@as(?u32, null), cfg.overrides.top_k);
    // Reject f64->f32 underflow to 0.0 for exclusive-min top_p.
    try expectRejected("{\"model\":\"m\",\"set\":{\"top_p\":1e-46}}", 400, "invalid_setting");
    // Canonicalize -0.0 to 0 in canonicalValue and live edits.
    const neg_zero = model_settings.canonicalValue(model_settings.findKey(&model_settings.model_keys, "temperature").?, .{ .float = -0.0 });
    try testing.expectEqual(@as(i64, 0), neg_zero.integer);
    // A launch-flag lock keeps the live value: the save lands in the file only.
    var locked_locks: model_settings.LaunchLocks = .{};
    locked_locks.modelMut("temperature").pin("0.7", .{});
    const blocked = applyModelEditsOnEntry(a, entry, &.{.{ .key = "temperature", .value = .{ .float = 0.3 } }}, &locked_locks);
    try testing.expectEqual(@as(usize, 0), blocked.applied);
    try testing.expectEqual(@as(?f64, null), cfg.overrides.temperature);
}

fn renderJson(file: *const model_settings.Settings, view: ServerView) !std.json.Parsed(std.json.Value) {
    const locks: model_settings.LaunchLocks = .{};
    const body = try render(testing.allocator, "/h/s.json", file, &.{}, &locks, view);
    defer testing.allocator.free(body);
    return std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
}

fn effortFamily(root: std.json.Value, family: []const u8) std.json.ObjectMap {
    for (root.object.get("effort").?.object.get("families").?.array.items) |f| {
        if (std.mem.eql(u8, f.object.get("family").?.string, family)) return f.object;
    }
    unreachable;
}

fn effortRow(fam: std.json.ObjectMap, word: []const u8) std.json.ObjectMap {
    for (fam.get("rows").?.array.items) |r| if (std.mem.eql(u8, r.object.get("word").?.string, word)) return r.object;
    unreachable;
}

test "settings api: an effort save names a family and its rows, and a value its template cannot take is refused by row" {
    if (!effort_mod.all_built) return;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const ok = parseRequest(a,
        \\{"effort":{"qwen4_exp":{"default":"low","high":{"offered":true,"sends":"medium","cap":64},"max":null},"mistral5":null}}
    ).ok;
    const q = ok.effort[@backingInt(effort_mod.Family.qwen4_exp)];
    try testing.expect(q.named and !q.reset);
    try testing.expectEqual(@as(?effort_mod.Effort, .low), q.default.?);
    try testing.expectEqualDeep(effort_mod.RowEdit{ .offered = true, .sends = .{ .word = .medium }, .cap = @as(?i32, 64) }, q.rows[effort_mod.rowIndex(.high).?].?.?);
    try testing.expect(q.rows[effort_mod.rowIndex(.max).?].? == null);
    try testing.expect(q.rows[effort_mod.rowIndex(.low).?] == null);
    try testing.expect(ok.effort[@backingInt(effort_mod.Family.mistral5)].reset);
    try testing.expect(!ok.effort[@backingInt(effort_mod.Family.deepseek_v41)].named);
    try expectRejected("{\"effort\":{\"unknown_family\":{\"default\":\"on\"}}}", 400, "unknown_setting");
    try expectRejected("{\"effort\":{\"other_family\":{\"low\":{\"cap\":64}}}}", 400, "unknown_setting");
    try expectRejected("{\"effort\":{\"qwen4_exp\":{\"ultra\":{}}}}", 400, "invalid_setting");
    try expectRejected("{\"effort\":{\"qwen4_exp\":{\"high\":{\"sends\":\"high\"}}}}", 400, "invalid_setting");
    try expectRejected("{\"effort\":{\"deepseek_v41\":{\"medium\":{\"sends\":0}}}}", 400, "invalid_setting");
    try expectRejected("{\"effort\":{\"mistral5\":{\"low\":{\"cap\":-1}}}}", 400, "invalid_setting");
    try expectRejected("{\"effort\":[]}", 400, "invalid_request_error");
    switch (parseRequest(a, "{\"effort\":{\"qwen4_exp\":{\"high\":{\"sends\":\"high\"}}}}")) {
        .ok => return error.TestExpectedRejection,
        .rejected => |r| try testing.expectEqualStrings("effort qwen4_exp.high.sends: Qwen3.8FN takes low, medium or xhigh", r.message),
    }
}

test "settings api: GET carries each family's table, built-in and served value per field, and the --think lock" {
    if (!effort_mod.all_built) return;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    var e: effort_mod.Edits = .{};
    e.rows[effort_mod.rowIndex(.medium).?] = .{ .sends = .{ .scale = 40 }, .cap = @as(?i32, 64) };
    effort_mod.publish(.deepseek_v41, e);
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0, .think = .xhigh };
    const parsed = try renderJson(&file, view);
    defer parsed.deinit();
    const ef = parsed.value.object.get("effort").?.object;
    try testing.expectEqualStrings("applies at once", ef.get("applies").?.string);
    try testing.expectEqual(effort_mod.families.len, ef.get("families").?.array.items.len);
    const ds = effortFamily(parsed.value, "deepseek_v41");
    try testing.expectEqualStrings("scale", ds.get("sends").?.object.get("kind").?.string);
    try testing.expectEqual(@as(i64, 50), ds.get("sends").?.object.get("presets").?.object.get("low").?.integer);
    const med = effortRow(ds, "medium");
    try testing.expectEqual(@as(i64, 62), med.get("builtin").?.object.get("sends").?.integer);
    try testing.expectEqual(@as(i64, 40), med.get("file").?.object.get("sends").?.integer);
    try testing.expectEqual(@as(i64, 64), med.get("value").?.object.get("cap").?.integer);
    try testing.expect(effortRow(ds, "low").get("file").? == .null);
    const ds_default = ds.get("default").?.object;
    try testing.expect(ds_default.get("locked").?.bool);
    try testing.expectEqualStrings("--think xhigh", ds_default.get("flag").?.string);
    try testing.expectEqualStrings("xhigh", ds_default.get("value").?.string);
    try testing.expectEqualStrings("high", ds_default.get("builtin").?.string);
    const qwen = effortFamily(parsed.value, "qwen4_exp");
    const high = effortRow(qwen, "high").get("builtin").?.object;
    try testing.expect(!high.get("offered").?.bool);
    try testing.expectEqualStrings("xhigh", high.get("fold_to").?.string);
    try testing.expectEqual(@as(i64, 2048), effortRow(qwen, "low").get("builtin").?.object.get("cap").?.integer);
    try testing.expect(effortRow(qwen, "off").get("builtin").?.object.get("sends").? == .null);
    const m5 = effortFamily(parsed.value, "mistral5");
    try testing.expect(!m5.get("off_offerable").?.bool);
    try testing.expectEqualStrings("high", m5.get("default").?.object.get("value").?.string);
    const plain = try renderJson(&file, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0 });
    defer plain.deinit();
    try testing.expect(!effortFamily(plain.value, "qwen4_exp").get("default").?.object.get("locked").?.bool);
}

test "settings api: subset-arch effort filter skips unregistered families in writeEffortWith and effortSectionsWith" {
    if (!effort_mod.all_built) return;
    const onlyMistral5 = struct {
        fn check(f: effort_mod.Family) bool {
            return f == .mistral5;
        }
    }.check;

    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    var jw: JsonWriter = .{ .w = &out.writer };
    try jw.beginObject();
    try writeEffortWith(&jw, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0 }, onlyMistral5);
    try jw.endObject();

    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.written(), .{});
    defer parsed.deinit();
    const fams = parsed.value.object.get("effort").?.object.get("families").?.array.items;
    try testing.expectEqual(@as(usize, 1), fams.len);
    try testing.expectEqualStrings("mistral5", fams[0].object.get("family").?.string);

    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    var plans: [effort_mod.family_count]EffortPlan = @splat(.{});
    plans[@backingInt(effort_mod.Family.mistral5)].named = true;
    plans[@backingInt(effort_mod.Family.mistral5)].default = .low;
    // Mark a non-registered family named too; subset filter must skip it cleanly without touching its spec.
    plans[@backingInt(effort_mod.Family.deepseek_v41)].named = true;
    var next: [effort_mod.family_count]effort_mod.Edits = @splat(.{});
    var sections: std.ArrayList(model_settings.SectionEdits) = .empty;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const refusal = try effortSectionsWith(arena.allocator(), &file, plans, &next, &sections, onlyMistral5);
    try testing.expectEqual(@as(?[]const u8, null), refusal);
    try testing.expectEqual(@as(usize, 1), sections.items.len);
    try testing.expectEqualStrings("effort:mistral5", sections.items[0].section);
}

test "settings api: an effort save lands on the table it names whichever families are built" {
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    for (effort_mod.families) |f| {
        const body = try std.fmt.allocPrint(a, "{{\"effort\":{{\"{s}\":{{\"high\":{{\"cap\":64}}}}}}}}", .{@tagName(f)});
        const plan = parseRequest(a, body).ok;
        for (effort_mod.families) |g| try testing.expectEqual(g == f, plan.effort[@backingInt(g)].named);
        try testing.expect(try applyEffort(a, io, path, plan.effort) == null);
        for (effort_mod.families) |g| {
            const cap = effort_mod.publishedEdits(g).rows[effort_mod.rowIndex(.high).?].cap;
            try testing.expectEqual(if (g == f) @as(??i32, @as(?i32, 64)) else null, cap);
        }
        for (effort_mod.families) |g| effort_mod.publish(g, .{});
    }
}

test "settings api: an effort save writes only what differs from built-in, takes hold at once, and a reset clears it" {
    if (!effort_mod.all_built) return;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"/m/a\":{\"ctx_size\":64}}" });
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const set = parseRequest(a, "{\"effort\":{\"qwen4_exp\":{\"high\":{\"offered\":true,\"sends\":\"medium\",\"cap\":64},\"low\":{\"offered\":true,\"cap\":2048}}}}").ok;
    try testing.expect(try applyEffort(a, io, path, set.effort) == null);
    try testing.expectEqualDeep(effort_mod.RowEdit{ .offered = true, .sends = .{ .word = .medium }, .cap = @as(?i32, 64) }, effort_mod.publishedEdits(.qwen4_exp).rows[effort_mod.rowIndex(.high).?]);
    {
        var s = model_settings.load(testing.allocator, io, path);
        defer s.deinit();
        const sec = s.parsed.?.value.object.get("effort:qwen4_exp").?.object;
        try testing.expectEqual(@as(usize, 1), sec.count());
        try testing.expectEqual(@as(i64, 64), sec.get("high").?.object.get("cap").?.integer);
        try testing.expectEqual(@as(?u32, 64), s.lookup("/m/a").ctx_size);
    }
    // The default word must be offered; nothing is written when it is not.
    const bad = parseRequest(a, "{\"effort\":{\"qwen4_exp\":{\"medium\":{\"offered\":false}}}}").ok;
    try testing.expectEqualStrings("effort qwen4_exp.default: the default word must be offered", (try applyEffort(a, io, path, bad.effort)).?);
    try testing.expect(effort_mod.publishedEdits(.qwen4_exp).rows[effort_mod.rowIndex(.medium).?].offered == null);
    // A row named again replaces the stored row; a row not named keeps it.
    const row = parseRequest(a, "{\"effort\":{\"qwen4_exp\":{\"default\":\"high\",\"low\":{\"cap\":null}}}}").ok;
    try testing.expect(try applyEffort(a, io, path, row.effort) == null);
    try testing.expectEqual(effort_mod.Effort.high, effort_mod.table(.qwen4_exp).default);
    try testing.expectEqual(@as(?i32, null), effort_mod.table(.qwen4_exp).row(.low).cap);
    try testing.expectEqual(@as(?i32, 64), effort_mod.table(.qwen4_exp).row(.high).cap);
    // Reset: the section goes, the model's section stays.
    const reset = parseRequest(a, "{\"effort\":{\"qwen4_exp\":null}}").ok;
    try testing.expect(try applyEffort(a, io, path, reset.effort) == null);
    try testing.expectEqualDeep(effort_mod.builtin(.qwen4_exp), effort_mod.table(.qwen4_exp));
    var s = model_settings.load(testing.allocator, io, path);
    defer s.deinit();
    try testing.expect(s.parsed.?.value.object.get("effort:qwen4_exp") == null);
    try testing.expectEqual(@as(?u32, 64), s.lookup("/m/a").ctx_size);
}

test "settings api: an effort save cannot unoffer the word --think serves, which would refuse the next start" {
    if (!effort_mod.all_built) return;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    const saved = effort_mod.shared().think_effort_flag;
    defer effort_mod.shared().think_effort_flag = saved;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    effort_mod.shared().think_effort_flag = .xhigh;
    const unoffer = parseRequest(a, "{\"effort\":{\"qwen4_exp\":{\"xhigh\":{\"offered\":false}}}}").ok;
    try testing.expect(try applyEffort(a, io, path, unoffer.effort) != null);
    try testing.expect(effort_mod.thinkFlagArm("qwen4_exp") != null);
    // A word --think never resolved on a family is no reason to refuse that family's save.
    effort_mod.shared().think_effort_flag = .off;
    const m5 = parseRequest(a, "{\"effort\":{\"mistral5\":{\"low\":{\"cap\":64}}}}").ok;
    try testing.expect(try applyEffort(a, io, path, m5.effort) == null);
    // Without --think the row may go.
    effort_mod.shared().think_effort_flag = null;
    try testing.expect(try applyEffort(a, io, path, unoffer.effort) == null);
}

test "settings api: two effort saves at once each keep their row, in the file and in the served table" {
    if (!effort_mod.all_built) return;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(io, &buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});
    const Saver = struct {
        fn run(p: []const u8, body: []const u8, go: *std.atomic.Value(u32), round: u32) void {
            while (go.load(.acquire) < round) std.atomic.spinLoopHint();
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const a = arena.allocator();
            _ = applyEffort(a, testing.io, p, parseRequest(a, body).ok.effort) catch {};
        }
    };
    var go = std.atomic.Value(u32).init(0);
    var round: u32 = 1;
    while (round <= 60) : (round += 1) {
        var low_buf: [96]u8 = undefined;
        var medium_buf: [96]u8 = undefined;
        const low = try std.fmt.bufPrint(&low_buf, "{{\"effort\":{{\"qwen4_exp\":{{\"low\":{{\"cap\":{d}}}}}}}}}", .{round});
        const medium = try std.fmt.bufPrint(&medium_buf, "{{\"effort\":{{\"qwen4_exp\":{{\"medium\":{{\"cap\":{d}}}}}}}}}", .{round});
        const t1 = try std.Thread.spawn(.{}, Saver.run, .{ path, low, &go, round });
        const t2 = try std.Thread.spawn(.{}, Saver.run, .{ path, medium, &go, round });
        go.store(round, .release);
        t1.join();
        t2.join();
        var file = model_settings.load(testing.allocator, io, path);
        defer file.deinit();
        const saved = model_settings.effortEdits(&file, .qwen4_exp, false);
        const served = effort_mod.publishedEdits(.qwen4_exp);
        for ([_]effort_mod.Edits{ saved, served }) |e| {
            try testing.expectEqual(@as(??i32, @as(i32, @intCast(round))), e.rows[effort_mod.rowIndex(.low).?].cap);
            try testing.expectEqual(@as(??i32, @as(i32, @intCast(round))), e.rows[effort_mod.rowIndex(.medium).?].cap);
        }
    }
}

test "settings api: a start reads the file's tables, skipping each bad field with a log line" {
    if (!effort_mod.all_built) return;
    defer for (effort_mod.families) |f| effort_mod.publish(f, .{});
    var file = try model_settings.parse(testing.allocator,
        \\{"effort:mistral5":{"low":{"cap":64,"sends":"minimal"},"off":{"offered":true}},"effort:deepseek_v41":{"default":"medium","medium":{"offered":false}}}
    );
    defer file.deinit();
    model_settings.publishEffortTables(&file);
    try testing.expectEqualDeep(effort_mod.Row{ .offered = true, .sends = .{ .word = .low }, .cap = 64 }, effort_mod.table(.mistral5).row(.low));
    try testing.expect(!effort_mod.table(.mistral5).row(.off).offered);
    // An unoffered default drops the file's default first.
    try testing.expectEqual(effort_mod.Effort.high, effort_mod.table(.deepseek_v41).default);
    try testing.expect(!effort_mod.table(.deepseek_v41).row(.medium).offered);
    try testing.expectEqualDeep(effort_mod.builtin(.qwen4_exp), effort_mod.table(.qwen4_exp));
}

test "settings api: yarn_factor is offered where the arch reads YaRN, carries the config's own RoPE, and reports the launch flag that outranks it" {
    var file = try model_settings.parse(testing.allocator, "{\"/m/a\":{\"yarn_factor\":2}}");
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{ .id = "qwen", .path = "/m/a", .state = "unloaded", .bytes = 5, .rope = .{ .native = 262144, .window = 262144 }, .fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true } },
        .{ .id = "mistral", .path = "/m/b", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "mistral5", .streams_experts = false, .has_vision = false, .reads_yarn = false } },
    };
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    {
        const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const models = parsed.value.object.get("models").?.array.items;
        var offered = false;
        for (models[0].object.get("keys").?.array.items) |k| offered = offered or std.mem.eql(u8, k.string, "yarn_factor");
        try testing.expect(offered);
        const rope = models[0].object.get("rope").?.object;
        try testing.expectEqual(@as(i64, 262144), rope.get("native").?.integer);
        try testing.expectEqualStrings("native", rope.get("method").?.string);
        try testing.expectEqualStrings("2", models[0].object.get("settings").?.object.get("yarn_factor").?.object.get("file").?.string);
        try testing.expect(!models[0].object.get("settings").?.object.get("yarn_factor").?.object.get("locked").?.bool);
        try testing.expect(models[1].object.get("rope").? == .null);
        try testing.expect(models[1].object.get("limits").?.object.get("yarn_factor").?.object.get("disabled").?.bool);
    }
    locks.modelMut("yarn_factor").pin("--config-overrides", .{});
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const pinned = parsed.value.object.get("models").?.array.items[0].object.get("settings").?.object.get("yarn_factor").?.object;
    try testing.expect(pinned.get("locked").?.bool);
    try testing.expectEqualStrings("--config-overrides", pinned.get("flag").?.string);
}

test "settings api: a save of yarn_factor for an arch that does not read YaRN is refused with the reason" {
    const other: model_settings.Fit = .{ .arch = "mistral5", .streams_experts = false, .has_vision = false, .reads_yarn = false };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const text = refusalMessage(arena.allocator(), other, null, &.{.{ .key = "yarn_factor", .value = .{ .string = "4" } }}).?;
    try testing.expectEqualStrings("\"yarn_factor\" cannot be set for this model: This model's RoPE has no YaRN context extension.", text);
    const native_text = refusalMessage(arena.allocator(), other, null, &.{.{ .key = "yarn_factor", .value = .{ .string = "1" } }}).?;
    try testing.expectEqualStrings("\"yarn_factor\" cannot be set for this model: This model's RoPE has no YaRN context extension.", native_text);
    try testing.expect(refusalMessage(arena.allocator(), other, null, &.{.{ .key = "yarn_factor", .value = null }}) == null);
}

test "settings api: yarn_factor 1/off/native canonicalizes to \"1\", round-trips through render and loaded_with, and rejects invalid values" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_][]const u8{
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":1}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":\"1\"}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":\"off\"}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":\"native\"}}",
    }) |body| {
        const res = parseRequest(arena.allocator(), body);
        try testing.expect(res == .ok);
        try testing.expectEqual(@as(usize, 1), res.ok.model_edits.len);
        try testing.expectEqualStrings("yarn_factor", res.ok.model_edits[0].key);
        try testing.expectEqualStrings("1", res.ok.model_edits[0].value.?.string);
    }
    for ([_][]const u8{
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":0}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":-1}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":3}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":8}}",
        "{\"model\":\"m\",\"set\":{\"yarn_factor\":\"auto\"}}",
    }) |body| {
        try expectRejected(body, 400, "invalid_setting");
    }

    var file = try model_settings.parse(testing.allocator, "{\"/m/a\":{\"yarn_factor\":\"off\"}}");
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{
            .id = "qwen",
            .path = "/m/a",
            .state = "ready",
            .bytes = 5,
            .rope = .{ .yarn = true, .factor = 4, .native = 262144, .window = 1048576 },
            .loaded = .{ .yarn_factor = 1 },
            .fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .reads_yarn = true, .context_cap = 262144, .window_native = 262144, .window_default = 1048576 },
        },
    };
    const view: ServerView = .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, view);
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const model = parsed.value.object.get("models").?.array.items[0].object;
    try testing.expectEqualStrings("1", model.get("settings").?.object.get("yarn_factor").?.object.get("file").?.string);
    try testing.expectEqualStrings("1", model.get("loaded_with").?.object.get("yarn_factor").?.string);
    // model_keys exposes choices ["1", "2", "4"] for yarn_factor.
    var found_choices = false;
    for (parsed.value.object.get("model_keys").?.array.items) |k| {
        if (!std.mem.eql(u8, k.object.get("name").?.string, "yarn_factor")) continue;
        const ch = k.object.get("choices").?.array.items;
        try testing.expectEqual(@as(usize, 3), ch.len);
        try testing.expectEqualStrings("1", ch[0].string);
        try testing.expectEqualStrings("2", ch[1].string);
        try testing.expectEqualStrings("4", ch[2].string);
        found_choices = true;
    }
    try testing.expect(found_choices);
}

test "settings api: legacy cooler-toggle keys are absent from offered keys and refused on POST as removed" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var file = try model_settings.parse(testing.allocator, "{\"/m/a\": {\"ds41_cooler\": false, \"qwen_cooler\": false}}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        .{ .id = "ds", .path = "/m/a", .state = "ready", .bytes = 5, .fit = .{ .arch = "d", .streams_experts = true, .has_vision = false } },
    };
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const keys = parsed.value.object.get("models").?.array.items[0].object.get("keys").?.array.items;
    for (keys) |k| {
        try testing.expect(!std.mem.eql(u8, k.string, "ds41_cooler"));
        try testing.expect(!std.mem.eql(u8, k.string, "qwen_cooler"));
    }
    for ([_][]const u8{
        "{\"model\":\"ds\",\"set\":{\"ds41_cooler\":false}}",
        "{\"model\":\"ds\",\"set\":{\"qwen_cooler\":false}}",
    }) |req| {
        const r = parseRequest(arena, req);
        try testing.expect(r == .rejected);
        try testing.expectEqual(@as(u16, 400), r.rejected.status);
        try testing.expect(std.mem.indexOf(u8, r.rejected.message, "is removed") != null);
    }
}

/// A save's reach in a test: it writes the real file, answers the tier keys with fixed text, and records the order of
/// what the save did and what the running server read at the moment the stored load failures were forgotten.
const TestHost = struct {
    io: std.Io,
    path: []const u8,
    /// A write that carries this section fails, as a full disk fails it.
    fail_section: ?[]const u8 = null,
    events: [16]Event = undefined,
    n_events: usize = 0,
    margin_at_forget: u64 = 0,
    skip_at_forget: bool = false,
    max_request_at_forget: usize = 0,

    const Event = enum { write, cache_budget, model_cache_budget, models_dir, hf_cache, forget_all, forget_model, rearm };

    fn note(self: *TestHost, e: Event) void {
        self.events[self.n_events] = e;
        self.n_events += 1;
    }

    fn count(self: *const TestHost, e: Event) usize {
        var n: usize = 0;
        for (self.events[0..self.n_events]) |x| n += @intFromBool(x == e);
        return n;
    }

    fn write(self: *TestHost, arena: std.mem.Allocator, sections: []const model_settings.SectionEdits) !void {
        self.note(.write);
        if (self.fail_section) |bad| for (sections) |one| if (std.mem.eql(u8, one.section, bad)) return error.NoSpaceLeft;
        return model_settings.writeSectionsLocked(arena, self.io, self.path, sections);
    }

    fn sawServer(self: *TestHost) void {
        self.margin_at_forget = bills_machine.ceilingNow().margin;
        self.skip_at_forget = scheduler.skipMemPreflight();
        self.max_request_at_forget = server_state.shared().max_request_bytes.load(.monotonic);
    }

    fn forgetAll(self: *TestHost) void {
        self.sawServer();
        self.note(.forget_all);
    }

    fn forgetModel(self: *TestHost) void {
        self.sawServer();
        self.note(.forget_model);
    }

    fn cacheBudget(self: *TestHost, _: ?std.json.Value) []const u8 {
        self.note(.cache_budget);
        return "tier";
    }

    fn modelCacheBudget(self: *TestHost, _: ?std.json.Value) void {
        self.note(.model_cache_budget);
    }

    fn modelsDir(self: *TestHost, _: std.mem.Allocator) []const u8 {
        self.note(.models_dir);
        return "rescanned";
    }

    fn hfCache(self: *TestHost, _: std.mem.Allocator) []const u8 {
        self.note(.hf_cache);
        return "rescanned";
    }

    fn rearmDisk(self: *TestHost) void {
        self.note(.rearm);
    }
};

/// The process-wide values a save sets, put back after a test that saves.
const SavedGlobals = struct {
    skip: bool,
    max_request: usize,
    flag: ?u64,
    max_concurrent_flag: ?u32,
    max_concurrent_file: ?u32,
    disk_flag: ?prefix_policy.DiskCacheAsk,
    mem_flag: ?prefix_policy.RamCacheAsk,
    server_disk_gb: ?u32,
    server_ram_tenths: ?u32,
    locks: model_settings.LaunchLocks,

    fn take() SavedGlobals {
        return .{
            .skip = scheduler.skipMemPreflight(),
            .max_request = server_state.shared().max_request_bytes.load(.monotonic),
            .flag = runtime_state.shared().wired_margin_flag_bytes,
            .max_concurrent_flag = runtime_state.shared().max_concurrent_flag,
            .max_concurrent_file = server_state.maxConcurrentFile(),
            .disk_flag = runtime_state.shared().prefix_cache_disk_flag,
            .mem_flag = runtime_state.shared().prefix_cache_mem_flag,
            .server_disk_gb = server_state.serverDiskCacheGb(),
            .server_ram_tenths = server_state.serverRamCacheTenths(),
            .locks = model_settings.shared().launch_locks,
        };
    }

    fn restore(self: SavedGlobals) void {
        scheduler.setSkipMemPreflight(self.skip);
        server_state.shared().max_request_bytes.store(self.max_request, .monotonic);
        runtime_state.shared().wired_margin_flag_bytes = self.flag;
        runtime_state.shared().max_concurrent_flag = self.max_concurrent_flag;
        server_state.setMaxConcurrentFile(self.max_concurrent_file);
        runtime_state.shared().prefix_cache_disk_flag = self.disk_flag;
        runtime_state.shared().prefix_cache_mem_flag = self.mem_flag;
        server_state.setServerDiskCacheGb(self.server_disk_gb);
        server_state.setServerRamCacheTenths(self.server_ram_tenths);
        server_state.setWiredMarginFile(null);
        model_settings.shared().launch_locks = self.locks;
    }
};

fn savedFile(tmp: *testing.TmpDir, path_buf: []u8, body: ?[]const u8) ![]const u8 {
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    if (body) |text| try tmp.dir.writeFile(testing.io, .{ .sub_path = "model-settings.json", .data = text });
    return std.fmt.bufPrint(path_buf, "{s}/model-settings.json", .{dir});
}

/// The effort tables alone, saved to the real file the way a request that names nothing else saves them.
fn applyEffort(arena: std.mem.Allocator, io: std.Io, path: []const u8, plans: [effort_mod.family_count]EffortPlan) !?[]const u8 {
    var host: TestHost = .{ .io = io, .path = path };
    return switch (try save(&host, arena, io, path, .{ .effort = plans }, "", null)) {
        .refused => |message| message,
        .saved => null,
    };
}

test "settings api: a save writes the file, applies every key, then forgets the stored load failures" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().wired_margin_flag_bytes = null;
    model_settings.shared().launch_locks = .{};
    scheduler.setSkipMemPreflight(false);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, null);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var host: TestHost = .{ .io = testing.io, .path = path };
    const plan = parseRequest(a,
        \\{"server":{"wired_margin_gib":8,"skip_mem_preflight":true,"max_request_mb":64,"prefix_cache_disk_gb":40,"models_dir":"/tmp"}}
    ).ok;
    try testing.expect(try save(&host, a, testing.io, path, plan, "", null) == .saved);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .cache_budget, .models_dir, .forget_all, .rearm }, host.events[0..host.n_events]);
    try testing.expectEqual(@as(u64, 8) << 30, host.margin_at_forget);
    try testing.expect(host.skip_at_forget);
    try testing.expectEqual(@as(usize, 64) << 20, host.max_request_at_forget);
}

test "settings api: a save whose write fails leaves the file and the running server as they were" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().wired_margin_flag_bytes = null;
    model_settings.shared().launch_locks = .{};
    server_state.setWiredMarginFile(2);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const before = "{\"server\":{\"wired_margin_gib\":2}}";
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, before);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var host: TestHost = .{ .io = testing.io, .path = path, .fail_section = "/m/a" };
    const plan = parseRequest(a, "{\"server\":{\"wired_margin_gib\":8},\"model\":\"m\",\"set\":{\"ctx_size\":4096}}").ok;
    try expectError(error.NoSpaceLeft, save(&host, a, testing.io, path, plan, "/m/a", null));
    const kept = try tmp.dir.readFileAlloc(testing.io, "model-settings.json", a, .limited(1 << 16));
    try testing.expectEqualStrings(before, kept);
    try testing.expectEqual(@as(u64, 2) << 30, server_state.wiredMarginBytes());
    try testing.expectEqual(@as(usize, 0), host.count(.forget_all) + host.count(.forget_model));
}

test "settings api: a save forgets the stored load failures only for a key whose running value moved" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const Case = struct {
        file: []const u8,
        body: []const u8,
        /// `--wired-margin-gib` pins the margin.
        flag: bool = false,
        forgets: enum { none, all, model },
    };
    const cases = [_]Case{
        .{ .file = "{\"server\":{\"wired_margin_gib\":8}}", .body = "{\"server\":{\"wired_margin_gib\":8}}", .forgets = .none },
        .{ .file = "{\"server\":{\"wired_margin_gib\":2}}", .body = "{\"server\":{\"wired_margin_gib\":8}}", .forgets = .all },
        .{ .file = "{\"server\":{\"wired_margin_gib\":2}}", .body = "{\"server\":{\"wired_margin_gib\":8}}", .flag = true, .forgets = .none },
        .{ .file = "{}", .body = "{\"server\":{\"wired_margin_gib\":0}}", .forgets = .none },
        .{ .file = "{}", .body = "{\"server\":{\"wired_margin_gib\":1}}", .forgets = .all },
        .{ .file = "{\"server\":{\"wired_margin_gib\":4}}", .body = "{\"server\":{\"wired_margin_gib\":null}}", .forgets = .all },
        .{ .file = "{\"server\":{\"max_request_mb\":64}}", .body = "{\"server\":{\"port\":9000}}", .forgets = .none },
        .{ .file = "{\"/m/a\":{\"ctx_size\":4096}}", .body = "{\"model\":\"m\",\"set\":{\"ctx_size\":4096}}", .forgets = .none },
        .{ .file = "{\"/m/a\":{\"ctx_size\":4096}}", .body = "{\"model\":\"m\",\"set\":{\"ctx_size\":8192}}", .forgets = .model },
        .{ .file = "{}", .body = "{\"model\":\"m\",\"set\":{\"ctx_size\":4096}}", .forgets = .model },
        .{ .file = "{\"/m/a\":{\"ctx_size\":4096}}", .body = "{\"model\":\"m\",\"set\":{\"ctx_size\":null}}", .forgets = .model },
        .{ .file = "{}", .body = "{\"model\":\"m\",\"set\":{\"ctx_size\":null}}", .forgets = .none },
    };
    for (cases) |c| {
        runtime_state.shared().wired_margin_flag_bytes = if (c.flag) 3 << 30 else null;
        model_settings.shared().launch_locks = .{};
        if (c.flag) model_settings.shared().launch_locks.wired_margin_gib.pin("3", .{});
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var path_buf: [600]u8 = undefined;
        const path = try savedFile(&tmp, &path_buf, c.file);
        var host: TestHost = .{ .io = testing.io, .path = path };
        try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, c.body).ok, "/m/a", null) == .saved);
        try testing.expectEqual(c.forgets == .all, host.count(.forget_all) == 1);
        try testing.expectEqual(c.forgets == .model, host.count(.forget_model) == 1);
        try testing.expectEqual(@as(usize, if (c.forgets == .none) 0 else 1), host.count(.forget_all) + host.count(.forget_model));
    }
}

test "settings api: a save that moves the margin logs one new ceiling line, and one that moves nothing logs none" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    const limit_was = bills_machine.wiredLimitMbOverride().*;
    const floor_was = bills_machine.gpuFloorBytes().load(.monotonic);
    const logged_was = bills_machine.wired_floor_logged.load(.monotonic);
    defer {
        bills_machine.wiredLimitMbOverride().* = limit_was;
        bills_machine.gpuFloorBytes().store(floor_was, .monotonic);
        bills_machine.wired_floor_logged.store(logged_was, .monotonic);
        log.closeFile();
    }
    bills_machine.wiredLimitMbOverride().* = 120_000;
    bills_machine.gpuFloorBytes().store(0, .monotonic);
    runtime_state.shared().wired_margin_flag_bytes = null;
    model_settings.shared().launch_locks = .{};
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, "{\"server\":{\"wired_margin_gib\":2}}");
    var log_buf: [640]u8 = undefined;
    const log_path = try std.fmt.bufPrint(&log_buf, "{s}.log", .{path});
    try log.openFile(log_path, 0);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const status = @import("status.zig");
    const total_was = status.shared().total_mem_override;
    const static_was = bills_machine.staticCeilingOverride().*;
    defer {
        status.shared().total_mem_override = total_was;
        bills_machine.staticCeilingOverride().* = static_was;
    }
    status.shared().total_mem_override = 128 << 30;
    bills_machine.staticCeilingOverride().* = 100 << 30;
    var host: TestHost = .{ .io = testing.io, .path = path };
    const bodies = [_][]const u8{
        "{\"server\":{\"wired_margin_gib\":2}}", // unchanged
        "{\"server\":{\"wired_margin_gib\":8}}", // moved
        "{\"server\":{\"wired_margin_gib\":8}}", // unchanged again
    };
    bills_machine.wired_floor_logged.store(false, .monotonic);
    _ = bills_machine.ceilingNow();
    var seen: usize = 1;
    const expect_new = [_]usize{ 0, 1, 0 };
    for (bodies, expect_new) |body, new| {
        try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, body).ok, "", null) == .saved);
        _ = bills_machine.ceilingNow();
        _ = bills_machine.ceilingNow();
        const text = try tmp.dir.readFileAlloc(testing.io, "model-settings.json.log", a, .limited(1 << 16));
        const lines = std.mem.count(u8, text, "[mem] ceiling");
        try testing.expectEqual(seen + new, lines);
        seen = lines;
    }
    const text = try tmp.dir.readFileAlloc(testing.io, "model-settings.json.log", a, .limited(1 << 16));
    try testing.expect(std.mem.indexOf(u8, text, "margin 8192 MB") != null);
}

test "settings api: hf_cache renders default off, path, flag lock, and triggers rescan on save" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    model_settings.shared().launch_locks = .{};

    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    const view: ServerView = .{ .default_models_dir = "/h/.sushi/models", .boot_roots = &.{}, .hf_cache_dir = "/h/.cache/huggingface/hub", .ask_bytes = 20 << 30 };
    {
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const hf = parsed.value.object.get("server").?.object.get("hf_cache").?.object;
        try testing.expect(hf.get("file").? == .null);
        try testing.expect(!hf.get("default").?.bool);
        try testing.expectEqualStrings("default", hf.get("source").?.string);
        try testing.expect(!hf.get("locked").?.bool);
        try testing.expectEqualStrings("/h/.cache/huggingface/hub", hf.get("path").?.string);
    }

    locks.hf_cache.pin("--hf-cache", .{});
    {
        const body = try render(testing.allocator, "/h/s.json", &file, &.{}, &locks, view);
        defer testing.allocator.free(body);
        const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
        defer parsed.deinit();
        const hf = parsed.value.object.get("server").?.object.get("hf_cache").?.object;
        try testing.expect(hf.get("locked").?.bool);
        try testing.expectEqualStrings("flag", hf.get("source").?.string);
        try testing.expectEqualStrings("--hf-cache", hf.get("flag").?.string);
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, null);
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var host: TestHost = .{ .io = testing.io, .path = path };
    try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"hf_cache\":true}}").ok, "", null) == .saved);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .hf_cache }, host.events[0..host.n_events]);
    try expectRejected("{\"server\":{\"hf_cache\":\"yes\"}}", 400, "invalid_setting");
}

test "settings api: memory_budget_gb and weight_budget_gb compose, decouple locks, reject duplicate ssd, and enforce W <= M" {
    const a = testing.allocator;
    var file = try model_settings.parse(a, "{\"/m/s\":{\"memory_budget_gb\":45.5,\"weight_budget_gb\":40.5}}");
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    locks.modelMut("memory_budget_gb").pin("45.5", .{});
    const rows = [_]ModelRow{
        .{
            .id = "s",
            .path = "/m/s",
            .state = "ready",
            .bytes = 5,
            .fit = .{ .arch = "qwen4_exp", .streams_experts = true, .has_vision = false },
            .streaming_plan = .{
                .resident = false,
                .slots_per_layer = 47,
                .total_experts = 128,
                .weights_cache_bytes = 45097156608,
                .expert_cache_bytes = 24696061952,
                .serving_bytes = 11811160064,
                .total_budget_bytes = 56908316672,
                .prefill_chunk = 2048,
                .context_tokens = 131072,
            },
        },
        .{ .id = "u", .path = "/m/u", .state = "unloaded", .bytes = 5, .fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false } },
    };
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    var found_mem_spec = false;
    var found_w_spec = false;
    for (parsed.value.object.get("model_keys").?.array.items) |k| {
        const name = k.object.get("name").?.string;
        if (std.mem.eql(u8, name, "memory_budget_gb")) {
            found_mem_spec = true;
            try testing.expectEqualStrings("number", k.object.get("type").?.string);
            try testing.expectEqual(@as(i64, 1), k.object.get("max_decimals").?.integer);
        }
        if (std.mem.eql(u8, name, "weight_budget_gb")) {
            found_w_spec = true;
            try testing.expectEqualStrings("number", k.object.get("type").?.string);
            try testing.expectEqual(@as(i64, 1), k.object.get("max_decimals").?.integer);
        }
    }
    try testing.expect(found_mem_spec and found_w_spec);

    const m = parsed.value.object.get("models").?.array.items[0].object;
    const settings = m.get("settings").?.object;
    const mb = settings.get("memory_budget_gb").?.object;
    try testing.expectApproxEqAbs(@as(f64, 45.5), mb.get("file").?.float, 1e-6);
    try testing.expect(mb.get("locked").?.bool);
    const wb = settings.get("weight_budget_gb").?.object;
    try testing.expectApproxEqAbs(@as(f64, 40.5), wb.get("file").?.float, 1e-6);
    try testing.expect(!wb.get("locked").?.bool);
    try testing.expect(!settings.get("ssd_budget_gb").?.object.get("locked").?.bool);

    // streaming_plan JSON shape matches Track 4 WebUI contract.
    const sp = m.get("streaming_plan").?.object;
    try testing.expect(!sp.get("resident").?.bool);
    try testing.expectEqual(@as(i64, 47), sp.get("slots_per_layer").?.integer);
    try testing.expectEqual(@as(i64, 128), sp.get("total_experts").?.integer);
    try testing.expectEqual(@as(i64, 45097156608), sp.get("weights_cache_bytes").?.integer);
    try testing.expectEqual(@as(i64, 24696061952), sp.get("expert_cache_bytes").?.integer);
    try testing.expectEqual(@as(i64, 11811160064), sp.get("serving_bytes").?.integer);
    try testing.expectEqual(@as(i64, 56908316672), sp.get("total_budget_bytes").?.integer);
    try testing.expectEqual(@as(i64, 2048), sp.get("prefill_chunk").?.integer);
    try testing.expectEqual(@as(i64, 131072), sp.get("context_tokens").?.integer);
    try testing.expect(parsed.value.object.get("models").?.array.items[1].object.get("streaming_plan").? == .null);

    // Save request validation: 45.5 passes, 45.25 fails, M+W composes, weight+ssd fails, W > M fails.
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    switch (parseRequest(arena, "{\"model\":\"s\",\"set\":{\"memory_budget_gb\":45.5,\"weight_budget_gb\":40.5}}")) {
        .ok => {},
        .rejected => return error.TestExpectedOk,
    }
    switch (parseRequest(arena, "{\"model\":\"s\",\"set\":{\"weight_budget_gb\":45.25}}")) {
        .ok => return error.TestExpectedRejection,
        .rejected => |r| try testing.expectEqual(@as(u16, 400), r.status),
    }
    const fit: model_settings.Fit = .{ .arch = "qwen4_exp", .streams_experts = true, .has_vision = false };
    try testing.expect(refusalMessage(arena, fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .float = 45.5 } },
        .{ .key = "ssd_budget_gb", .value = .{ .integer = 40 } },
    }) == null);
    const refused = refusalMessage(arena, fit, null, &.{
        .{ .key = "weight_budget_gb", .value = .{ .float = 40.5 } },
        .{ .key = "ssd_budget_gb", .value = .{ .integer = 40 } },
    }) orelse return error.TestExpectedRefusal;
    try testing.expect(std.mem.indexOf(u8, refused, "weight_budget_gb") != null);
    try testing.expect(std.mem.indexOf(u8, refused, "ssd_budget_gb") != null);
    const w_gt_m = refusalMessage(arena, fit, null, &.{
        .{ .key = "memory_budget_gb", .value = .{ .integer = 40 } },
        .{ .key = "weight_budget_gb", .value = .{ .float = 42.5 } },
    }) orelse return error.TestExpectedRefusal;
    try testing.expect(std.mem.indexOf(u8, w_gt_m, "42.5") != null);
    try testing.expect(std.mem.indexOf(u8, w_gt_m, "40") != null);

    // P1-1: streamingPlanFor includes aliased_credit when open_sole_arena == true even while registry.mutex is held.
    {
        const GiB: u64 = 1 << 30;
        const ledger_mod = @import("billing/ledger.zig");
        const reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
        defer reg.deinit();
        const saved_reg = server_state.shared().global_registry;
        server_state.shared().global_registry = reg;
        defer server_state.shared().global_registry = saved_reg;

        var led: ledger_mod.Ledger = .{};
        led.setBudget(60 * GiB);
        try led.reserveMany(&.{ .{ .weights, 20 * GiB }, .{ .slots, 10 * GiB } }, null);
        led.setOpenSoleArena(true);

        var cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41" };
        cfg.num_hidden_layers = 4;
        cfg.first_k_dense_replace = 0;
        cfg.num_experts = 64;
        cfg.expert_streaming = true;
        cfg.expert_resident = false;
        cfg.expert_cache_slots = 8;
        cfg.expert_cache_bytes = 18 * GiB;
        cfg.expert_borrow_bytes = 8 * GiB;
        cfg.static_ledger = &led;

        // Lock registry.mutex just as collectRows does on live `sushi serve`.
        reg.mutex.lockUncancelable(testing.io);
        defer reg.mutex.unlock(testing.io);

        try testing.expect(bills_ledger.tailAliasesWideArena(&cfg));
        const sp_sole = streamingPlanFor(&cfg, 30 * GiB).?;
        // weights (20 GiB) + slots (10 GiB) + aliased_credit (18 - 10 = 8 GiB) = 38 GiB
        try testing.expectEqual(38 * GiB, sp_sole.weights_cache_bytes);
        try testing.expectEqual(22 * GiB, sp_sole.serving_bytes);

        // No aliased_credit when tail_alias_wide_arena == false (#1345 unaliased mount):
        cfg.tail_alias_wide_arena = false;
        const sp_unaliased = streamingPlanFor(&cfg, 30 * GiB).?;
        try testing.expectEqual(30 * GiB, sp_unaliased.weights_cache_bytes);
        try testing.expectEqual(30 * GiB, sp_unaliased.serving_bytes);
        cfg.tail_alias_wide_arena = true;

        led.setOpenSoleArena(false);
        const sp_shared = streamingPlanFor(&cfg, 30 * GiB).?;
        // No aliased_credit when open_sole_arena == false: weights (20 GiB) + slots (10 GiB) = 30 GiB
        try testing.expectEqual(30 * GiB, sp_shared.weights_cache_bytes);
        try testing.expectEqual(30 * GiB, sp_shared.serving_bytes);
    }

    // Cross-source save refusal via CLI launch_locks (before disk write).
    try testing.expectEqual(@as(u32, 405), parseWeightBudgetLockTenths("40.5"));
    try testing.expectEqual(@as(u32, 405), parseWeightBudgetLockTenths("--weight-budget-gb 40.5"));
    try testing.expectEqual(@as(u32, 410), parseWeightBudgetLockTenths("--ssd-budget-gb 41"));
    const saved_locks = model_settings.shared().launch_locks;
    defer model_settings.shared().launch_locks = saved_locks;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = try savedFile(&tmp, &pbuf, "{}");
    const NoWriteHost = struct {
        writes: usize = 0,
        fn write(self: *@This(), _: std.mem.Allocator, _: []const model_settings.SectionEdits) !void {
            self.writes += 1;
        }
        fn cacheBudget(_: *@This(), _: ?std.json.Value) []const u8 {
            return "";
        }
        fn modelCacheBudget(_: *@This(), _: ?std.json.Value) void {}
        fn modelsDir(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn hfCache(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn forgetAll(_: *@This()) void {}
        fn forgetModel(_: *@This()) void {}
        fn rearmDisk(_: *@This()) void {}
        pub fn applyModelEdits(_: *@This(), _: []const Edit) void {}
    };
    var host = NoWriteHost{};
    model_settings.shared().launch_locks = .{};
    model_settings.shared().launch_locks.modelMut("memory_budget_gb").pin("40", .{});
    const out1 = try save(&host, arena, testing.io, settings_path, .{
        .model_id = "s",
        .model_edits = &.{.{ .key = "weight_budget_gb", .value = .{ .float = 42.5 } }},
    }, "/m/s", fit);
    try testing.expect(out1 == .refused);
    try testing.expectEqual(@as(usize, 0), host.writes);
    try testing.expect(std.mem.indexOf(u8, out1.refused, "42.5") != null);

    model_settings.shared().launch_locks = .{};
    model_settings.shared().launch_locks.modelMut("weight_budget_gb").pin("--ssd-budget-gb 45", .{});
    const out2 = try save(&host, arena, testing.io, settings_path, .{
        .model_id = "s",
        .model_edits = &.{.{ .key = "memory_budget_gb", .value = .{ .integer = 40 } }},
    }, "/m/s", fit);
    try testing.expect(out2 == .refused);
    try testing.expectEqual(@as(usize, 0), host.writes);
    try testing.expect(std.mem.indexOf(u8, out2.refused, "45") != null);
}

test "settings api: unloaded stubFit uses static hardware concurrency cap instead of zero-slot exclusive_decode" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const sched = @import("arch/sched.zig");
    const hw_cap: u32 = @intCast(sched.hwJoinedRowsMax());

    for ([_]struct { arch: []const u8, cap: u32 }{
        .{ .arch = "deepseek_v41", .cap = hw_cap },
        .{ .arch = "qwen4_exp", .cap = hw_cap },
    }) |tc| {
        if (arch_config.ofConfigType(tc.arch) == null) continue;
        const row: ModelRow = .{ .id = tc.arch, .path = root, .state = "unloaded", .bytes = 0, .fit = .{ .arch = tc.arch, .streams_experts = false, .has_vision = false } };
        const fit = stubFit(io, a, &row);
        try testing.expect(!fit.exclusive_decode);
        try testing.expectEqual(tc.cap, fit.max_concurrent_cap);
        const lim = model_settings.limit("max_concurrent", fit);
        try testing.expectEqual(tc.cap, lim.max);
        try testing.expect(refusalMessage(arena, fit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = 4 } }}) == null);
        try testing.expect(refusalMessage(arena, fit, null, &.{.{ .key = "max_concurrent", .value = .{ .integer = @intCast(tc.cap + 1) } }}) != null);
    }
}

test "settings api: server and per-model prefix_cache_disk_gb and prefix_cache_mem_gb render, validate, save, and respect flag locks" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().prefix_cache_disk_flag = null;
    runtime_state.shared().prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);
    model_settings.shared().launch_locks = .{};

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    // Validation: disk is strictly int >= 0 (no "auto"); mem is number 0..512 with max 1 decimal.
    try testing.expectEqual(@as(i64, 0), parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":0}}").ok.model_edits[0].value.?.integer);
    try testing.expectEqual(@as(i64, 15), parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":15}}").ok.model_edits[0].value.?.integer);
    try testing.expect(parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":null}}").ok.model_edits[0].value == null);
    try expectRejected("{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":\"auto\"}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":1.5}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":-1}}", 400, "invalid_setting");

    try testing.expectEqual(@as(i64, 0), parseRequest(a, "{\"server\":{\"prefix_cache_mem_gb\":0}}").ok.server_edits[0].value.?.integer);
    try testing.expectApproxEqAbs(@as(f64, 2.5), parseRequest(a, "{\"server\":{\"prefix_cache_mem_gb\":2.5}}").ok.server_edits[0].value.?.float, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.1), parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_mem_gb\":0.1}}").ok.model_edits[0].value.?.float, 1e-6);
    try testing.expectEqual(@as(i64, 512), parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_mem_gb\":512}}").ok.model_edits[0].value.?.integer);
    try expectRejected("{\"server\":{\"prefix_cache_mem_gb\":1.25}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"prefix_cache_mem_gb\":512.1}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"prefix_cache_mem_gb\":-1}}", 400, "invalid_setting");
    try expectRejected("{\"model\":\"m\",\"set\":{\"prefix_cache_mem_gb\":\"off\"}}", 400, "invalid_setting");

    // Server save updates serverRamCacheTenths and forgets load failures only when the effective value moves.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [600]u8 = undefined;
    const path = try savedFile(&tmp, &path_buf, null);
    {
        var host: TestHost = .{ .io = testing.io, .path = path };
        const res = try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"prefix_cache_mem_gb\":2.5}}").ok, "", null);
        try testing.expect(res == .saved);
        try testing.expectEqual(@as(?u32, 25), server_state.serverRamCacheTenths());
        try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_all }, host.events[0..host.n_events]);
    }
    // Saving 2.5 again moves nothing; saving under a launch flag updates the file but forgets nothing.
    {
        var host: TestHost = .{ .io = testing.io, .path = path };
        try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"prefix_cache_mem_gb\":2.5}}").ok, "", null) == .saved);
        try testing.expectEqual(@as(usize, 0), host.count(.forget_all));
    }
    {
        model_settings.shared().launch_locks.prefix_cache_mem_gb.pin("4 GB", .{});
        defer model_settings.shared().launch_locks = .{};
        var host: TestHost = .{ .io = testing.io, .path = path };
        const res = try save(&host, a, testing.io, path, parseRequest(a, "{\"server\":{\"prefix_cache_mem_gb\":1}}").ok, "", null);
        try testing.expect(res == .saved);
        try testing.expect(std.mem.startsWith(u8, res.saved[0], "saved; the --prefix-cache-mem flag still"));
        try testing.expectEqual(@as(usize, 0), host.count(.forget_all));
    }

    // Per-model prefix_cache_disk_gb save triggers model_cache_budget + forget_model + rearm;
    // per-model prefix_cache_mem_gb save triggers forget_model without rearm.
    {
        var host: TestHost = .{ .io = testing.io, .path = path };
        try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_disk_gb\":8}}").ok, "/m/a", null) == .saved);
        try testing.expectEqualSlices(TestHost.Event, &.{ .write, .model_cache_budget, .forget_model, .rearm }, host.events[0..host.n_events]);
    }
    {
        var host: TestHost = .{ .io = testing.io, .path = path };
        try testing.expect(try save(&host, a, testing.io, path, parseRequest(a, "{\"model\":\"m\",\"set\":{\"prefix_cache_mem_gb\":3.5}}").ok, "/m/a", null) == .saved);
        try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_model }, host.events[0..host.n_events]);
    }

    // Render includes server.prefix_cache_mem_gb, per-model keys/loaded_with/defaults, and server-inherited defaults.
    server_state.setServerDiskCacheGb(30);
    server_state.setServerRamCacheTenths(25);
    var cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .overrides = .{ .prefix_cache_disk_gb = 8, .prefix_cache_mem_tenths = 35 } };
    try testing.expect(!inheritsServerDiskCap(&cfg));
    const bare_cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    try testing.expect(inheritsServerDiskCap(&bare_cfg));
    const def = resolvedDefaults(&cfg);
    try testing.expectEqual(@as(?u32, 30), def.prefix_cache_disk_gb);
    try testing.expectEqual(@as(?u32, 25), def.prefix_cache_mem_tenths);
    const loaded = loadedWith(&cfg);
    try testing.expectEqual(@as(?u32, 8), loaded.prefix_cache_disk_gb);
    try testing.expectEqual(@as(?u32, 35), loaded.prefix_cache_mem_tenths);

    var file = try model_settings.parse(a, "{\"server\":{\"prefix_cache_disk_gb\":30,\"prefix_cache_mem_gb\":2.5},\"/m/a\":{\"prefix_cache_disk_gb\":8,\"prefix_cache_mem_gb\":0}}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{.{ .id = "a", .path = "/m/a", .state = "ready", .bytes = 5, .loaded = loaded, .defaults = def }};
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 30 << 30, .ram_ask_bytes = prefix_policy.tenthsGbToBytes(25) });
    defer a.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const srv_mem = parsed.value.object.get("server").?.object.get("prefix_cache_mem_gb").?.object;
    try testing.expectApproxEqAbs(@as(f64, 2.5), srv_mem.get("file").?.float, 1e-6);
    try testing.expectEqualStrings("file", srv_mem.get("source").?.string);
    try testing.expect(!srv_mem.get("locked").?.bool);
    try testing.expectEqual(@as(i64, @intCast(prefix_policy.tenthsGbToBytes(25))), srv_mem.get("ask_bytes").?.integer);
    try testing.expectEqual(@as(i64, 0), srv_mem.get("default_bytes").?.integer);
    const m0 = parsed.value.object.get("models").?.array.items[0].object;
    try testing.expectEqual(@as(i64, 8), m0.get("loaded_with").?.object.get("prefix_cache_disk_gb").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 3.5), m0.get("loaded_with").?.object.get("prefix_cache_mem_gb").?.float, 1e-6);
    try testing.expectEqual(@as(i64, 30), m0.get("defaults").?.object.get("prefix_cache_disk_gb").?.integer);
    try testing.expectApproxEqAbs(@as(f64, 2.5), m0.get("defaults").?.object.get("prefix_cache_mem_gb").?.float, 1e-6);
    try testing.expectEqual(@as(i64, 8), m0.get("settings").?.object.get("prefix_cache_disk_gb").?.object.get("file").?.integer);
    try testing.expectEqual(@as(i64, 0), m0.get("settings").?.object.get("prefix_cache_mem_gb").?.object.get("file").?.integer);
}

test "settings api: a --prefix-cache-disk ask past the key's range saturates the default instead of trapping" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(null);
    server_state.setServerRamCacheTenths(null);

    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp" };
    // 2^32 GiB: one GiB past what the key (a u32) holds.
    runtime_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = (@as(u64, 1) << 32) << 30, .source = .flag };
    try testing.expectEqual(@as(?u32, std.math.maxInt(u32)), resolvedDefaults(&cfg).prefix_cache_disk_gb);
    // A cap it holds is reported as it is, and one under a GiB is no cap at all.
    runtime_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = 40 << 30, .source = .flag };
    try testing.expectEqual(@as(?u32, 40), resolvedDefaults(&cfg).prefix_cache_disk_gb);
    runtime_state.shared().prefix_cache_disk_flag = .{ .mode = .cap, .bytes = (1 << 30) - 1, .source = .flag };
    try testing.expectEqual(@as(?u32, null), resolvedDefaults(&cfg).prefix_cache_disk_gb);
}

test "settings api: resolvedDefaults, loadedWith, and inheritsServerDiskCap stay race-free over live PrefixCacheState atomics" {
    const globals = SavedGlobals.take();
    defer globals.restore();
    runtime_state.shared().prefix_cache_disk_flag = null;
    runtime_state.shared().prefix_cache_mem_flag = null;
    server_state.setServerDiskCacheGb(16);
    server_state.setServerRamCacheTenths(20);

    var cfg = model_mod.ModelConfig{
        .model_type = "qwen4_exp",
        .overrides = .{ .prefix_cache_disk_gb = 10, .prefix_cache_mem_tenths = 35 },
    };
    settings_resolve.resolvePrefixCache(&cfg);

    // Live atomic override updates loadedWith and inheritsServerDiskCap without mutating cfg.overrides.
    try testing.expectEqual(@as(?u32, 10), loadedWith(&cfg).prefix_cache_disk_gb);
    try testing.expect(!inheritsServerDiskCap(&cfg));
    cfg.prefix_cache.setModelDiskGb(null);
    try testing.expectEqual(@as(?u32, 10), cfg.overrides.prefix_cache_disk_gb);
    try testing.expectEqual(@as(?u32, null), loadedWith(&cfg).prefix_cache_disk_gb);
    try testing.expect(inheritsServerDiskCap(&cfg));
    cfg.prefix_cache.setModelDiskGb(4);
    try testing.expectEqual(@as(?u32, 4), loadedWith(&cfg).prefix_cache_disk_gb);
    try testing.expect(!inheritsServerDiskCap(&cfg));
    // resolvedDefaults clears per-model overrides on its atomic snapshot and sees server defaults (16 GiB / 2.0 GiB).
    const def_once = resolvedDefaults(&cfg);
    try testing.expectEqual(@as(?u32, 16), def_once.prefix_cache_disk_gb);
    try testing.expectEqual(@as(?u32, 20), def_once.prefix_cache_mem_tenths);

    // Concurrent live mutations on PrefixCacheState while another thread calls resolvedDefaults + loadedWith.
    cfg.prefix_cache.setModelDiskGb(null);
    var stop = std.atomic.Value(bool).init(false);
    var mismatches = std.atomic.Value(u32).init(0);
    var started = std.atomic.Value(bool).init(false);
    const Mutator = struct {
        fn run(c: *model_mod.ModelConfig, ready: *std.atomic.Value(bool), done: *const std.atomic.Value(bool)) void {
            ready.store(true, .release);
            var i: usize = 0;
            while (!done.load(.acquire)) : (i +%= 1) {
                const gb: ?u32 = switch (i % 3) {
                    0 => null,
                    1 => 0,
                    else => 7,
                };
                c.prefix_cache.setModelDiskGb(gb);
                c.prefix_cache.setDiskAsk(switch (i % 3) {
                    0 => .{ .mode = .auto, .bytes = prefix_policy.DEFAULT_DISK_CAP, .source = .default },
                    1 => .{ .mode = .off, .bytes = 0, .source = .model_key },
                    else => .{ .mode = .cap, .bytes = 7 << 30, .source = .model_key },
                });
                c.prefix_cache.setDiskDeclined((i & 1) == 0);
                c.prefix_cache.setResolvedRamBytes(@as(u64, @intCast((i % 4) + 1)) << 30);
                c.prefix_cache.setRamActive((i & 1) == 1);
            }
        }
    };
    const w = try std.Thread.spawn(.{}, Mutator.run, .{ &cfg, &started, &stop });
    while (!started.load(.acquire)) std.atomic.spinLoopHint();
    for (0..2000) |_| {
        const d = resolvedDefaults(&cfg);
        if (d.prefix_cache_disk_gb != 16 or d.prefix_cache_mem_tenths != 20) _ = mismatches.fetchAdd(1, .monotonic);
        const lw = loadedWith(&cfg).prefix_cache_disk_gb;
        if (lw != null and lw.? != 0 and lw.? != 7) _ = mismatches.fetchAdd(1, .monotonic);
    }
    stop.store(true, .release);
    w.join();
    try testing.expectEqual(@as(u32, 0), mismatches.load(.acquire));
}

test "settings api: loop settings validate bounds, persist round-trip, expose loop metadata, and respect fit" {
    const a = testing.allocator;
    const io = testing.io;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. Out-of-range and malformed values are rejected with HTTP 400.
    for ([_][]const u8{
        "{\"model\":\"m\",\"set\":{\"loop\":\"yes\"}}",
        "{\"model\":\"m\",\"set\":{\"loop_depth\":0}}",
        "{\"model\":\"m\",\"set\":{\"loop_depth\":9}}",
        "{\"model\":\"m\",\"set\":{\"loop_depth\":2.5}}",
        "{\"model\":\"m\",\"set\":{\"loop_cd_omega\":-0.1}}",
        "{\"model\":\"m\",\"set\":{\"loop_cd_omega\":4.1}}",
        "{\"model\":\"m\",\"set\":{\"loop_cd_omega\":\"NaN\"}}",
        "{\"model\":\"m\",\"set\":{\"loop_cd_ref\":\"last\"}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":0}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":0.94}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":0.9995}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":0.9855}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":-0.01}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":1.01}}",
        "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":\"NaN\"}}",
    }) |bad_body| {
        const res = parseRequest(arena, bad_body);
        try testing.expectEqual(@as(u16, 400), res.rejected.status);
    }

    // 2. Valid loop settings parse cleanly.
    const ok_plan = parseRequest(arena, "{\"model\":\"m\",\"set\":{\"loop\":true,\"loop_depth\":4,\"loop_cd_omega\":0.25,\"loop_cd_ref\":\"first\",\"loop_exit_cos\":0.98}}").ok;
    try testing.expectEqual(@as(usize, 5), ok_plan.model_edits.len);

    // 3. Render exposes `models[i].loop`, `loaded_with`, `defaults`, `keys`, and launch lock state.
    var file = try model_settings.parse(a,
        \\{"/m/looped": {"loop": true, "loop_depth": 4, "loop_cd_omega": 0.25, "loop_cd_ref": "first", "loop_exit_cos": 0.98}}
    );
    defer file.deinit();
    var locks: model_settings.LaunchLocks = .{};
    locks.modelMut("loop").pin("--loop", .{});
    const rows = [_]ModelRow{
        .{
            .id = "looped",
            .path = "/m/looped",
            .state = "ready",
            .bytes = 10,
            .fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .supports_loop_exit = true, .loop_available = true },
            .loaded = .{ .loop = true, .loop_depth = 4, .loop_cd_omega = 0.25, .loop_cd_ref = .first, .loop_exit_cos = 0.98 },
            .defaults = .{ .loop = false, .loop_cd_omega = 0, .loop_cd_ref = .prev, .loop_exit_cos = 1 },
            .loop = .{ .supported = true, .exit_supported = true, .baked_available = true, .active = true, .depth = 4, .trained_passes = 4, .cd_omega = 0.25, .cd_ref = .first, .exit_cos = 0.98, .source = .flag },
        },
        .{
            .id = "plain",
            .path = "/m/plain",
            .state = "unloaded",
            .bytes = 10,
            .fit = .{ .arch = "other", .streams_experts = false, .has_vision = false, .supports_loop = false, .supports_loop_exit = false, .loop_available = false },
            .loop = .{},
        },
    };
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const models = parsed.value.object.get("models").?.array.items;

    const m0 = models[0].object;
    const lp0 = m0.get("loop").?.object;
    try testing.expect(lp0.get("supported").?.bool and lp0.get("exit_supported").?.bool and lp0.get("baked_available").?.bool and lp0.get("active").?.bool);
    try testing.expectEqual(@as(i64, 4), lp0.get("depth").?.integer);
    try testing.expectEqual(@as(i64, 4), lp0.get("trained_passes").?.integer);
    try testing.expectEqualStrings("first", lp0.get("cd_ref").?.string);
    try testing.expectApproxEqAbs(@as(f64, 0.98), lp0.get("exit_cos").?.float, 1e-6);
    try testing.expectEqualStrings("flag", lp0.get("source").?.string);
    const s0 = m0.get("settings").?.object;
    try testing.expect(s0.get("loop").?.object.get("locked").?.bool);
    try testing.expectEqualStrings("--loop", s0.get("loop").?.object.get("flag").?.string);
    try testing.expectEqual(@as(i64, 4), s0.get("loop_depth").?.object.get("file").?.integer);
    try testing.expectEqualStrings("first", s0.get("loop_cd_ref").?.object.get("file").?.string);
    try testing.expectEqual(@as(f64, 0.98), s0.get("loop_exit_cos").?.object.get("file").?.float);
    try testing.expectEqual(@as(i64, 4), m0.get("loaded_with").?.object.get("loop_depth").?.integer);
    try testing.expectEqual(@as(f64, 0.98), m0.get("loaded_with").?.object.get("loop_exit_cos").?.float);
    try testing.expectEqual(false, m0.get("defaults").?.object.get("loop").?.bool);
    try testing.expectEqual(@as(i64, 1), m0.get("defaults").?.object.get("loop_exit_cos").?.integer);

    const m1 = models[1].object;
    try testing.expect(!m1.get("loop").?.object.get("supported").?.bool);
    try testing.expect(m1.get("limits").?.object.get("loop").?.object.get("disabled").?.bool);

    // 4. Save persists and clears loop settings on a supported+baked model, and refuses on unsupported models.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var path_buf: [600]u8 = undefined;
    const spath = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

    const FakeHost = struct {
        io: std.Io,
        path: []const u8,
        forgot: usize = 0,
        fn write(self: *@This(), al: std.mem.Allocator, sections: []const model_settings.SectionEdits) !void {
            return model_settings.writeSectionsLocked(al, self.io, self.path, sections);
        }
        fn forgetAll(_: *@This()) void {}
        fn forgetModel(self: *@This()) void {
            self.forgot += 1;
        }
        fn cacheBudget(_: *@This(), _: ?std.json.Value) []const u8 {
            return "";
        }
        fn modelCacheBudget(_: *@This(), _: ?std.json.Value) void {}
        fn modelsDir(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn hfCache(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn rearmDisk(_: *@This()) void {}
    };
    const saved_locks = model_settings.shared().launch_locks;
    defer model_settings.shared().launch_locks = saved_locks;
    model_settings.shared().launch_locks = .{};

    var host: FakeHost = .{ .io = io, .path = spath };
    const unsup_fit: model_settings.Fit = .{ .arch = "other", .streams_experts = false, .has_vision = false };
    const refused = try save(&host, arena, io, spath, ok_plan, "/m/other", unsup_fit);
    try testing.expect(refused == .refused);

    // Loop-capable arch without `supports_loop_exit` refuses `loop_exit_cos` cleanly.
    const loop_no_exit_fit: model_settings.Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false, .supports_loop = true, .supports_loop_exit = false, .loop_available = true };
    const exit_only_plan = parseRequest(arena, "{\"model\":\"m\",\"set\":{\"loop_exit_cos\":0.98}}").ok;
    const refused_exit = try save(&host, arena, io, spath, exit_only_plan, "/m/qwen", loop_no_exit_fit);
    try testing.expect(refused_exit == .refused);

    const ok_fit: model_settings.Fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .supports_loop_exit = true, .loop_available = true };
    const wrote = try save(&host, arena, io, spath, ok_plan, "/m/looped", ok_fit);
    try testing.expect(wrote == .saved);
    try testing.expectEqual(@as(usize, 1), host.forgot);
    {
        var check = model_settings.load(a, io, spath);
        defer check.deinit();
        const o = check.lookup("/m/looped");
        try testing.expectEqual(@as(?bool, true), o.loop);
        try testing.expectEqual(@as(?u32, 4), o.loop_depth);
        try testing.expectEqual(@as(?f64, 0.25), o.loop_cd_omega);
        try testing.expectEqual(@as(?loop_spec.CdRef, .first), o.loop_cd_ref);
        try testing.expectEqual(@as(?f64, 0.98), o.loop_exit_cos);
    }

    const clear_plan = parseRequest(arena, "{\"model\":\"m\",\"set\":{\"loop\":null,\"loop_depth\":null,\"loop_cd_omega\":null,\"loop_cd_ref\":null,\"loop_exit_cos\":null}}").ok;
    const cleared = try save(&host, arena, io, spath, clear_plan, "/m/looped", ok_fit);
    try testing.expect(cleared == .saved);
    {
        var check = model_settings.load(a, io, spath);
        defer check.deinit();
        try testing.expect(check.lookup("/m/looped").isEmpty());
    }

    // 5. Non-dyadic values round-trip identically between `loaded_with` and `settings.*.file` without f32->f64 drift.
    for ([_][]const u8{ "0.05", "0.15" }) |omega_text| {
        const json_doc = try std.fmt.allocPrint(a, "{{\"/m/step\":{{\"loop\":true,\"loop_cd_omega\":{s}}}}}", .{omega_text});
        defer a.free(json_doc);
        var step_file = try model_settings.parse(a, json_doc);
        defer step_file.deinit();
        const ov = step_file.lookup("/m/step");
        var cfg = model_mod.ModelConfig{};
        model_load.applyModelSettings(&cfg, ov);
        const step_rows = [_]ModelRow{.{
            .id = "step",
            .path = "/m/step",
            .state = "ready",
            .bytes = 10,
            .fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .supports_loop_exit = true, .loop_available = true },
            .loaded = loadedWith(&cfg),
            .loop = .{ .supported = true, .exit_supported = true, .baked_available = true },
        }};
        const step_body = try render(a, "/h/s.json", &step_file, &step_rows, &model_settings.shared().launch_locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
        defer a.free(step_body);
        var step_parsed = try std.json.parseFromSlice(std.json.Value, a, step_body, .{});
        defer step_parsed.deinit();
        const sm = step_parsed.value.object.get("models").?.array.items[0].object;
        const loaded_w = sm.get("loaded_with").?.object.get("loop_cd_omega").?.float;
        const file_w = sm.get("settings").?.object.get("loop_cd_omega").?.object.get("file").?.float;
        try testing.expectEqual(file_w, loaded_w);
        const loaded_str = try std.json.Stringify.valueAlloc(a, std.json.Value{ .float = loaded_w }, .{});
        defer a.free(loaded_str);
        const file_str = try std.json.Stringify.valueAlloc(a, std.json.Value{ .float = file_w }, .{});
        defer a.free(file_str);
        try testing.expectEqualStrings(file_str, loaded_str);
    }

    for ([_][]const u8{ "0.999", "0.98", "0.95", "0.985", "1", "1.0" }) |exit_text| {
        const json_doc = try std.fmt.allocPrint(a, "{{\"/m/exit\":{{\"loop\":true,\"loop_exit_cos\":{s}}}}}", .{exit_text});
        defer a.free(json_doc);
        var exit_file = try model_settings.parse(a, json_doc);
        defer exit_file.deinit();
        const ov = exit_file.lookup("/m/exit");
        var cfg = model_mod.ModelConfig{};
        model_load.applyModelSettings(&cfg, ov);
        const exit_rows = [_]ModelRow{.{
            .id = "exit",
            .path = "/m/exit",
            .state = "ready",
            .bytes = 10,
            .fit = .{ .arch = "loop_arch", .streams_experts = false, .has_vision = false, .supports_loop = true, .supports_loop_exit = true, .loop_available = true },
            .loaded = loadedWith(&cfg),
            .loop = .{ .supported = true, .exit_supported = true, .baked_available = true },
        }};
        const exit_body = try render(a, "/h/s.json", &exit_file, &exit_rows, &model_settings.shared().launch_locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
        defer a.free(exit_body);
        var exit_parsed = try std.json.parseFromSlice(std.json.Value, a, exit_body, .{});
        defer exit_parsed.deinit();
        const sm = exit_parsed.value.object.get("models").?.array.items[0].object;
        const loaded_v = sm.get("loaded_with").?.object.get("loop_exit_cos").?;
        const file_v = sm.get("settings").?.object.get("loop_exit_cos").?.object.get("file").?;
        const loaded_str = try std.json.Stringify.valueAlloc(a, loaded_v, .{});
        defer a.free(loaded_str);
        const file_str = try std.json.Stringify.valueAlloc(a, file_v, .{});
        defer a.free(file_str);
        try testing.expectEqualStrings(file_str, loaded_str);
    }

    // 6. Unloaded pure affine Qwen3.8 pack with a leftover `loop/` folder is gated off (supported=false, baked_available=false, save refused),
    //    whereas Qwen3.8 EXL3 (`.mcg`) and STQ (`.spec1`) packs with `loop/` are supported and available.
    if (@import("arch/meta.zig").ofModelType("qwen4_exp") != null) {
        var aff_tmp = testing.tmpDir(.{});
        defer aff_tmp.cleanup();
        try aff_tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"}}",
        });
        try aff_tmp.dir.createDirPath(io, "loop");
        try aff_tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var aff_buf: [std.fs.max_path_bytes]u8 = undefined;
        const aff_path = aff_buf[0..try aff_tmp.dir.realPath(io, &aff_buf)];

        var aff_row: ModelRow = .{ .id = "qwen-aff", .path = aff_path, .state = "unloaded", .bytes = 10 };
        aff_row.fit.arch = "qwen4_exp";
        readPackFacts(io, a, &aff_row, .{});
        try testing.expect(!aff_row.fit.supports_loop);
        try testing.expect(!aff_row.fit.loop_available);
        try testing.expect(!aff_row.loop.supported);
        try testing.expect(!aff_row.loop.baked_available);
        try testing.expect((try save(&host, arena, io, spath, ok_plan, aff_path, aff_row.fit)) == .refused);

        var exl3_tmp = testing.tmpDir(.{});
        defer exl3_tmp.cleanup();
        try exl3_tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},\"expert_quant\":{\"format\":\"exl3\",\"k\":2,\"codebook\":\"mcg\",\"window\":15}}",
        });
        try exl3_tmp.dir.createDirPath(io, "loop");
        try exl3_tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var exl3_buf: [std.fs.max_path_bytes]u8 = undefined;
        const exl3_path = exl3_buf[0..try exl3_tmp.dir.realPath(io, &exl3_buf)];

        var exl3_row: ModelRow = .{ .id = "qwen-exl3", .path = exl3_path, .state = "unloaded", .bytes = 10 };
        exl3_row.fit.arch = "qwen4_exp";
        readPackFacts(io, a, &exl3_row, .{});
        try testing.expect(exl3_row.fit.supports_loop);
        try testing.expect(exl3_row.fit.loop_available);
        try testing.expect(exl3_row.loop.supported);
        try testing.expect(exl3_row.loop.baked_available);

        var stq_tmp = testing.tmpDir(.{});
        defer stq_tmp.cleanup();
        try stq_tmp.dir.writeFile(io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"qwen4_exp\",\"quantization\":{\"bits\":8,\"group_size\":64,\"mode\":\"affine\"},\"expert_quant\":{\"format\":\"stq\",\"k\":4,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"}}",
        });
        try stq_tmp.dir.createDirPath(io, "loop");
        try stq_tmp.dir.writeFile(io, .{ .sub_path = "loop/loop_adapter_mlx.json", .data = "{}" });
        var stq_buf: [std.fs.max_path_bytes]u8 = undefined;
        const stq_path = stq_buf[0..try stq_tmp.dir.realPath(io, &stq_buf)];

        var stq_row: ModelRow = .{ .id = "qwen-stq", .path = stq_path, .state = "unloaded", .bytes = 10 };
        stq_row.fit.arch = "qwen4_exp";
        readPackFacts(io, a, &stq_row, .{});
        try testing.expect(stq_row.fit.supports_loop);
        try testing.expect(stq_row.fit.loop_available);
        try testing.expect(stq_row.loop.supported);
        try testing.expect(stq_row.loop.baked_available);
    }
}

test "settings api: unloaded and loaded BF16 cache-bias packs expose and save expert_cache_bias" {
    if (@import("arch/meta.zig").ofModelType("qwen4_moe") == null) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{
        .sub_path = "config.json",
        .data =
        \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_hidden_layers":4,"full_attention_interval":4,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,"max_position_embeddings":262144}}
        ,
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_path = path_buf[0..try tmp.dir.realPath(io, &path_buf)];

    var stub_row: ModelRow = .{ .id = "Qwen4-35B-A3B", .path = model_path, .state = "unloaded", .bytes = 10 };
    stub_row.fit.arch = "qwen4_moe";
    readPackFacts(io, a, &stub_row, .{});
    try testing.expect(stub_row.fit.streams_experts);
    try testing.expect(stub_row.fit.cache_bias);
    try testing.expect(!stub_row.fit.stq_experts);
    try testing.expect(model_settings.applies("expert_cache_bias", stub_row.fit));

    var loaded_cfg = model_mod.ModelConfig{
        .model_type = "qwen4_moe",
        .expert_layout = .bf16_fused,
        .num_hidden_layers = 4,
        .hidden_size = 2048,
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
    };
    const loaded_fit = arch_flags.settingsFit(&loaded_cfg);
    try testing.expect(loaded_fit.streams_experts);
    try testing.expect(loaded_fit.cache_bias);
    try testing.expect(!loaded_fit.stq_experts);
    try testing.expect(model_settings.applies("expert_cache_bias", loaded_fit));

    var file = try model_settings.parse(a, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const rows = [_]ModelRow{
        stub_row,
        .{ .id = "Qwen4-35B-A3B-loaded", .path = model_path, .state = "ready", .bytes = 10, .fit = loaded_fit, .loaded = loadedWith(&loaded_cfg) },
    };
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    for (parsed.value.object.get("models").?.array.items) |entry| {
        const obj = entry.object;
        var has_bias = false;
        for (obj.get("keys").?.array.items) |k| if (std.mem.eql(u8, k.string, "expert_cache_bias")) {
            has_bias = true;
        };
        try testing.expect(has_bias);
        if (obj.get("limits")) |lims| try testing.expect(lims.object.get("expert_cache_bias") == null);
    }

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const plan = parseRequest(arena, "{\"model\":\"Qwen4-35B-A3B\",\"set\":{\"expert_cache_bias\":0.25}}").ok;
    const preset_plan = parseRequest(arena, "{\"model\":\"Qwen4-35B-A3B\",\"set\":{\"expert_cache_bias\":\"medium\"}}").ok;
    const spath = try std.fmt.allocPrint(a, "{s}/model-settings.json", .{model_path});
    defer a.free(spath);
    var host: TestHost = .{ .io = io, .path = spath };
    try testing.expect((try save(&host, arena, io, spath, plan, model_path, stub_row.fit)) == .saved);
    try testing.expect((try save(&host, arena, io, spath, preset_plan, model_path, loaded_fit)) == .saved);
}

test "settings api: loop download metadata and version fields serialize only when supported is true" {
    const a = testing.allocator;
    var file = try model_settings.parse(a, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    var dl_loop: models_api.LoopProps = .{
        .supported = true,
        .baked_available = true,
        .download_repo = "sliderforthewin/Looped-DeepSeek-V4.1-Flash",
        .download_bytes = 125_976_981,
        .download_blocked_reason = "hf_cache",
        .download_state = .downloading,
        .download_bytes_done = 42_000_000,
        .update_available = true,
    };
    dl_loop.installed_version.set("r5a-000300");
    dl_loop.installed_fingerprint.set("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    dl_loop.latest_version.set("v41-000060");
    dl_loop.latest_fingerprint.set("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    dl_loop.download_error.set("network timeout");

    const rows = [_]ModelRow{
        .{ .id = "supported-model", .path = "/m/sup", .state = "unloaded", .bytes = 10, .fit = .{ .arch = "deepseek_v41", .streams_experts = true, .has_vision = false, .supports_loop = true, .loop_available = true }, .loop = dl_loop },
        .{ .id = "unsupported-model", .path = "/m/unsup", .state = "unloaded", .bytes = 10, .fit = .{ .arch = "mistral5", .streams_experts = false, .has_vision = false }, .loop = .{} },
    };
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const models = parsed.value.object.get("models").?.array.items;

    const sup_loop = models[0].object.get("loop").?.object;
    try testing.expect(sup_loop.get("supported").?.bool);
    try testing.expectEqualStrings("sliderforthewin/Looped-DeepSeek-V4.1-Flash", sup_loop.get("download_repo").?.string);
    try testing.expectEqual(@as(i64, 125_976_981), sup_loop.get("download_bytes").?.integer);
    try testing.expectEqualStrings("hf_cache", sup_loop.get("download_blocked_reason").?.string);
    try testing.expectEqualStrings("downloading", sup_loop.get("download_state").?.string);
    try testing.expectEqual(@as(i64, 42_000_000), sup_loop.get("download_bytes_done").?.integer);
    try testing.expectEqualStrings("network timeout", sup_loop.get("download_error").?.string);
    try testing.expectEqualStrings("r5a-000300", sup_loop.get("installed_version").?.string);
    try testing.expectEqualStrings("v41-000060", sup_loop.get("latest_version").?.string);
    try testing.expect(sup_loop.get("update_available").?.bool);

    const unsup_loop = models[1].object.get("loop").?.object;
    try testing.expect(!unsup_loop.get("supported").?.bool);
    try testing.expect(unsup_loop.get("download_repo") == null);
    try testing.expect(unsup_loop.get("download_state") == null);
    try testing.expect(unsup_loop.get("update_available") == null);
}

test "settings api: writeLimits reports accurate why for max_concurrent and prefill_chunk_min and narrows chunk choices" {
    const a = testing.allocator;
    var file = try model_settings.parse(a, "{}");
    defer file.deinit();
    const locks: model_settings.LaunchLocks = .{};
    const fit: model_settings.Fit = .{
        .arch = "qwen4_exp",
        .streams_experts = false,
        .has_vision = false,
        .context_cap = 131072,
        .prefill_chunk_ceiling = 4096,
        .max_concurrent_cap = 8,
    };
    const rows = [_]ModelRow{
        .{ .id = "m1", .path = "/m/a", .state = "ready", .bytes = 10, .fit = fit },
    };
    const body = try render(a, "/h/s.json", &file, &rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(body);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const lims = parsed.value.object.get("models").?.array.items[0].object.get("limits").?.object;

    // ctx_size still explains the context window.
    try testing.expectEqualStrings("This model's context window is 131072 tokens.", lims.get("ctx_size").?.object.get("why").?.string);

    // max_concurrent must explain decode concurrency, never "context window".
    const mc = lims.get("max_concurrent").?.object;
    try testing.expectEqual(@as(i64, 8), mc.get("max").?.integer);
    try testing.expect(std.mem.indexOf(u8, mc.get("why").?.string, "context window") == null);
    try testing.expect(std.mem.indexOf(u8, mc.get("why").?.string, "requests at once") != null);

    // prefill_chunk_min must explain prefill width (never "context window") and narrow choices to <= ceiling.
    const pcm = lims.get("prefill_chunk_min").?.object;
    try testing.expectEqual(@as(i64, 4096), pcm.get("max").?.integer);
    try testing.expect(std.mem.indexOf(u8, pcm.get("why").?.string, "context window") == null);
    try testing.expectEqualStrings("This model's prefill width reaches at most 4096 rows.", pcm.get("why").?.string);
    const choices = pcm.get("choices").?.array.items;
    try testing.expectEqual(@as(usize, 4), choices.len);
    try testing.expectEqualStrings("512", choices[0].string);
    try testing.expectEqualStrings("4096", choices[3].string);

    // refuseEdits still reports the detailed chunkMinAboveCeiling refusal for string or integer values above ceiling.
    var buf: [192]u8 = undefined;
    const ref_str = model_settings.refuseEdits(fit, null, &.{.{ .key = "prefill_chunk_min", .value = .{ .string = "8192" } }}, &buf).?;
    try testing.expectEqualStrings("prefill_chunk_min", ref_str.key);
    try testing.expect(std.mem.indexOf(u8, ref_str.why, "4096 rows") != null);

    // Ceiling == 16384 keeps all chunk choices (not narrowed), while ceiling < 512 narrows to empty choices, and exclusive_decode fixes max_concurrent at 1.
    const edge_rows = [_]ModelRow{
        .{ .id = "m_full", .path = "/m/b", .state = "ready", .bytes = 10, .fit = .{
            .arch = "qwen4_exp",
            .streams_experts = false,
            .has_vision = false,
            .prefill_chunk_ceiling = 16384,
            .exclusive_decode = true,
            .max_concurrent_cap = 1,
        } },
        .{ .id = "m_tiny", .path = "/m/c", .state = "ready", .bytes = 10, .fit = .{
            .arch = "qwen4_exp",
            .streams_experts = false,
            .has_vision = false,
            .prefill_chunk_ceiling = 256,
        } },
    };
    const edge_body = try render(a, "/h/s.json", &file, &edge_rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(edge_body);
    var edge_parsed = try std.json.parseFromSlice(std.json.Value, a, edge_body, .{});
    defer edge_parsed.deinit();
    const m_full_lims = edge_parsed.value.object.get("models").?.array.items[0].object.get("limits").?.object;
    const full_pcm = m_full_lims.get("prefill_chunk_min").?.object;
    try testing.expectEqual(@as(i64, 16384), full_pcm.get("max").?.integer);
    try testing.expect(full_pcm.get("choices") == null);
    try testing.expectEqualStrings("This model's prefill width reaches at most 16384 rows.", full_pcm.get("why").?.string);
    const excl_mc = m_full_lims.get("max_concurrent").?.object;
    try testing.expectEqual(@as(i64, 1), excl_mc.get("max").?.integer);
    try testing.expectEqualStrings("This model serves one request at a time.", excl_mc.get("why").?.string);

    const m_tiny_lims = edge_parsed.value.object.get("models").?.array.items[1].object.get("limits").?.object;
    const tiny_pcm = m_tiny_lims.get("prefill_chunk_min").?.object;
    try testing.expectEqual(@as(i64, 256), tiny_pcm.get("max").?.integer);

    // Models with `cache_bias = true` expose all 7 unified choices (`off..auto`, including `verylow` and `auto`)
    // without narrowing; models with `cache_bias = false` disable `expert_cache_bias`.
    const bias_rows = [_]ModelRow{
        .{ .id = "hy4_bias", .path = "/m/hy4", .state = "ready", .bytes = 10, .fit = .{
            .arch = "hy_v4_flash",
            .cache_bias = true,
            .streams_experts = true,
            .has_vision = false,
        } },
        .{ .id = "no_bias", .path = "/m/nb", .state = "ready", .bytes = 10, .fit = .{
            .arch = "plain_moe",
            .cache_bias = false,
            .streams_experts = true,
            .has_vision = false,
        } },
    };
    const bias_body = try render(a, "/h/s.json", &file, &bias_rows, &locks, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 20 << 30 });
    defer a.free(bias_body);
    var bias_parsed = try std.json.parseFromSlice(std.json.Value, a, bias_body, .{});
    defer bias_parsed.deinit();
    const hy4_lims = bias_parsed.value.object.get("models").?.array.items[0].object.get("limits").?.object;
    try testing.expect(hy4_lims.get("expert_cache_bias") == null);
    const nb_lim = bias_parsed.value.object.get("models").?.array.items[1].object.get("limits").?.object.get("expert_cache_bias").?.object;
    try testing.expect(nb_lim.get("disabled").?.bool);
    try testing.expectEqual(@as(usize, 0), tiny_pcm.get("choices").?.array.items.len);
    try testing.expectEqualStrings("This model's prefill width reaches at most 256 rows.", tiny_pcm.get("why").?.string);
}

test "settings api: server.board renders defaults, file values, and --fast-model lock, and validates POST edits" {
    const a = testing.allocator;
    for (model_settings.board_keys) |k| try testing.expect(!reachesLoad(k.name));

    // Render with defaults + mcp_root.
    {
        var empty = try model_settings.parse(a, "{}");
        defer empty.deinit();
        var locks: model_settings.LaunchLocks = .{};
        const body = try render(a, "/h/s.json", &empty, &.{}, &locks, .{
            .default_models_dir = "/h",
            .boot_roots = &.{},
            .ask_bytes = 20 << 30,
            .mcp_root = "/workspace/project",
            .default_workspace_root = "/h/.sushi/workspace",
        });
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const b = parsed.value.object.get("server").?.object.get("board").?.object;
        try testing.expectEqualStrings("/workspace/project", b.get("mcp_root").?.string);
        try testing.expectEqual(false, b.get("active").?.bool);
        try testing.expectEqual(false, b.get("enabled").?.object.get("default").?.bool);
        try testing.expectEqualStrings("saved; applies at the next start", b.get("enabled").?.object.get("applies").?.string);
        try testing.expect(b.get("fast_model").?.object.get("file").? == .null);
        try testing.expect(b.get("fast_model").?.object.get("flag").? == .null);
        try testing.expectEqualStrings("default", b.get("fast_model").?.object.get("source").?.string);
        const ws = b.get("workspace_root").?.object;
        try testing.expect(ws.get("file").? == .null);
        try testing.expect(ws.get("flag").? == .null);
        try testing.expectEqualStrings("/h/.sushi/workspace", ws.get("default").?.string);
        try testing.expectEqualStrings("default", ws.get("source").?.string);
        try testing.expectEqual(false, ws.get("locked").?.bool);
        try testing.expectEqualStrings("saved; applies at the next start", ws.get("applies").?.string);
        try testing.expectEqual(@as(i64, 90), b.get("default_compact_pct").?.object.get("default").?.integer);
        try testing.expectEqual(@as(i64, 50), b.get("default_compact_pct").?.object.get("min").?.integer);
        try testing.expectEqual(@as(i64, 98), b.get("default_compact_pct").?.object.get("max").?.integer);
        try testing.expectEqual(@as(i64, 0), b.get("default_compact_pct").?.object.get("off").?.integer);
        try testing.expectEqual(@as(i64, 96), b.get("default_max_turns").?.object.get("default").?.integer);
        try testing.expectEqual(@as(i64, 64_000), b.get("thinking_watchdog_chars").?.object.get("default").?.integer);
        try testing.expectEqualStrings("read_only", b.get("default_access").?.object.get("default").?.string);
    }

    // Render with persisted file values + --fast-model, --mcp-port, and --mcp-root launch locks.
    {
        var file = try model_settings.parse(a,
            \\{"server":{"mcp_port":12346,"board":{"enabled":true,"fast_model":"file-fast","workspace_root":"/saved/work","default_compact_pct":85,"default_max_turns":128,"default_access":"full_access"}}}
        );
        defer file.deinit();
        var locks: model_settings.LaunchLocks = .{};
        locks.fast_model.pin("cli-fast", .{});
        locks.mcp_port.pin("12347", .{});
        locks.mcp_root.pin("/cli/root", .{});
        const body = try render(a, "/h/s.json", &file, &.{}, &locks, .{
            .default_models_dir = "/h",
            .boot_roots = &.{},
            .ask_bytes = 20 << 30,
            .mcp_root = "/cli/root",
            .default_workspace_root = "/h/.sushi/workspace",
            .board_active = true,
        });
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const b = parsed.value.object.get("server").?.object.get("board").?.object;
        try testing.expectEqualStrings("/cli/root", b.get("mcp_root").?.string);
        try testing.expectEqual(true, b.get("active").?.bool);
        try testing.expectEqual(true, b.get("enabled").?.object.get("file").?.bool);
        try testing.expectEqual(true, b.get("enabled").?.object.get("default").?.bool);
        try testing.expectEqualStrings("12347", b.get("enabled").?.object.get("flag").?.string);
        try testing.expectEqualStrings("flag", b.get("enabled").?.object.get("source").?.string);
        try testing.expect(b.get("enabled").?.object.get("locked").?.bool);
        try testing.expectEqualStrings("set by --mcp-port until a start without it", b.get("enabled").?.object.get("applies").?.string);
        try testing.expectEqualStrings("file-fast", b.get("fast_model").?.object.get("file").?.string);
        try testing.expectEqualStrings("cli-fast", b.get("fast_model").?.object.get("flag").?.string);
        try testing.expectEqualStrings("flag", b.get("fast_model").?.object.get("source").?.string);
        try testing.expect(b.get("fast_model").?.object.get("locked").?.bool);
        const ws = b.get("workspace_root").?.object;
        try testing.expectEqualStrings("/saved/work", ws.get("file").?.string);
        try testing.expectEqualStrings("/cli/root", ws.get("flag").?.string);
        try testing.expectEqualStrings("/h/.sushi/workspace", ws.get("default").?.string);
        try testing.expectEqualStrings("flag", ws.get("source").?.string);
        try testing.expect(ws.get("locked").?.bool);
        try testing.expectEqualStrings("set by --mcp-root until a start without it", ws.get("applies").?.string);
        try testing.expectEqual(@as(i64, 85), b.get("default_compact_pct").?.object.get("file").?.integer);
        try testing.expectEqual(@as(i64, 128), b.get("default_max_turns").?.object.get("file").?.integer);
        try testing.expectEqualStrings("full_access", b.get("default_access").?.object.get("file").?.string);
    }

    // parseRequest accepts partial updates, empty fast_model clear, and full board reset; rejects invalid bounds/keys.
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ok = parseRequest(arena_state.allocator(),
        \\{"server":{"board":{"enabled":true,"fast_model":"","default_compact_pct":0,"default_max_turns":64,"default_access":"read_only"}}}
    );
    try testing.expectEqual(@as(usize, 5), ok.ok.board_edits.len);
    var saw_cleared_fast = false;
    for (ok.ok.board_edits) |e| {
        if (std.mem.eql(u8, e.key, "fast_model")) {
            try testing.expect(e.value == null);
            saw_cleared_fast = true;
        }
    }
    try testing.expect(saw_cleared_fast);

    const reset = parseRequest(arena_state.allocator(), "{\"server\":{\"board\":null}}");
    try testing.expect(reset.ok.board_reset);

    try expectRejected("{\"server\":{\"board\":{\"unknown_key\":1}}}", 400, "unknown_setting");
    try expectRejected("{\"server\":{\"board\":{\"default_compact_pct\":49}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"default_compact_pct\":99}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"default_max_turns\":0}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"default_max_turns\":257}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"thinking_watchdog_chars\":-1}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"thinking_watchdog_chars\":524289}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"thinking_watchdog_chars\":\"64000\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"thinking_watchdog_chars\":1.5}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"default_access\":\"admin\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"fast_model\":42}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"workspace_root\":\"relative/path\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"workspace_root\":\"/tmp/../etc\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"workspace_root\":\"~/../etc\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"workspace_root\":\"/tmp/a\\u0000b\"}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":{\"workspace_root\":123}}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"board\":123}}", 400, "invalid_request_error");
    try expectRejected("{\"server\":{\"board\":{}}}", 400, "invalid_request_error");
}

test "settings api: server.board.workspace_root validates existing dir, refuses when --mcp-root locked, and resets on null or empty" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    try tmp.dir.createDirPath(io, "ws_valid");
    try tmp.dir.writeFile(io, .{ .sub_path = "ws_file.txt", .data = "x" });

    var settings_buf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = try std.fmt.bufPrint(&settings_buf, "{s}/model-settings.json", .{base});
    var ws_valid_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ws_valid = try std.fmt.bufPrint(&ws_valid_buf, "{s}/ws_valid", .{base});
    var ws_missing_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ws_missing = try std.fmt.bufPrint(&ws_missing_buf, "{s}/no_such_dir", .{base});
    var ws_file_buf: [std.fs.max_path_bytes]u8 = undefined;
    const ws_file = try std.fmt.bufPrint(&ws_file_buf, "{s}/ws_file.txt", .{base});

    const saved_locks = model_settings.shared().launch_locks;
    const saved_locked = server_state.shared().mcp_root_locked;
    defer {
        model_settings.shared().launch_locks = saved_locks;
        server_state.shared().mcp_root_locked = saved_locked;
    }
    model_settings.shared().launch_locks = .{};
    server_state.shared().mcp_root_locked = false;

    const StubHost = struct {
        io: std.Io,
        path: []const u8,
        fn write(self: *@This(), arena: std.mem.Allocator, sections: []const model_settings.SectionEdits) !void {
            return model_settings.writeSectionsLocked(arena, self.io, self.path, sections);
        }
        fn forgetAll(_: *@This()) void {}
        fn forgetModel(_: *@This()) void {}
        fn cacheBudget(_: *@This(), _: ?std.json.Value) []const u8 {
            return "";
        }
        fn modelCacheBudget(_: *@This(), _: ?std.json.Value) void {}
        fn modelsDir(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn hfCache(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn rearmDisk(_: *@This()) void {}
    };
    var host = StubHost{ .io = io, .path = settings_path };
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. Valid existing directory persists cleanly (trailing slash trimmed).
    const body_ok = try std.fmt.allocPrint(arena, "{{\"server\":{{\"board\":{{\"workspace_root\":\"{s}/\"}}}}}}", .{ws_valid});
    const out_ok = try save(&host, arena, io, settings_path, parseRequest(arena, body_ok).ok, "", null);
    try testing.expect(out_ok == .saved);
    {
        var disk = model_settings.load(a, io, settings_path);
        defer disk.deinit();
        try testing.expectEqualStrings(ws_valid, model_settings.server(&disk).board.workspace_root.?);
    }

    // 2. Nonexistent directory is refused with clear human-readable message.
    const body_missing = try std.fmt.allocPrint(arena, "{{\"server\":{{\"board\":{{\"workspace_root\":\"{s}\"}}}}}}", .{ws_missing});
    const out_missing = try save(&host, arena, io, settings_path, parseRequest(arena, body_missing).ok, "", null);
    try testing.expect(out_missing == .refused);
    try testing.expectEqualStrings("workspace_root must be an existing directory", out_missing.refused);

    // 3. Regular file (not a directory) is refused.
    const body_file = try std.fmt.allocPrint(arena, "{{\"server\":{{\"board\":{{\"workspace_root\":\"{s}\"}}}}}}", .{ws_file});
    const out_file = try save(&host, arena, io, settings_path, parseRequest(arena, body_file).ok, "", null);
    try testing.expect(out_file == .refused);
    try testing.expectEqualStrings("workspace_root must be an existing directory", out_file.refused);

    // 4. Locked by --mcp-root refuses setting a valid directory, null / "" reset, and full board reset without clobbering disk.
    model_settings.shared().launch_locks.mcp_root.pin("{s}", .{ws_valid});
    server_state.shared().mcp_root_locked = true;
    const out_locked = try save(&host, arena, io, settings_path, parseRequest(arena, body_ok).ok, "", null);
    try testing.expect(out_locked == .refused);
    try testing.expect(std.mem.indexOf(u8, out_locked.refused, "--mcp-root") != null);
    const out_locked_null = try save(&host, arena, io, settings_path, parseRequest(arena, "{\"server\":{\"board\":{\"workspace_root\":null}}}").ok, "", null);
    try testing.expect(out_locked_null == .refused);
    const out_locked_empty = try save(&host, arena, io, settings_path, parseRequest(arena, "{\"server\":{\"board\":{\"workspace_root\":\"\"}}}").ok, "", null);
    try testing.expect(out_locked_empty == .refused);
    const out_locked_board_reset = try save(&host, arena, io, settings_path, parseRequest(arena, "{\"server\":{\"board\":null}}").ok, "", null);
    try testing.expect(out_locked_board_reset == .refused);
    try testing.expect(std.mem.indexOf(u8, out_locked_board_reset.refused, "--mcp-root") != null);
    {
        var disk = model_settings.load(a, io, settings_path);
        defer disk.deinit();
        try testing.expectEqualStrings(ws_valid, model_settings.server(&disk).board.workspace_root.?);
    }

    // 5. Unlocked null and "" both clear workspace_root back to default; combined boardMessage names both next-start keys.
    model_settings.shared().launch_locks = .{};
    server_state.shared().mcp_root_locked = false;
    const combined_plan = parseRequest(arena, "{\"server\":{\"board\":{\"enabled\":true,\"workspace_root\":null,\"default_max_turns\":64}}}").ok;
    try testing.expectEqualStrings(
        "saved; board enabled and workspace_root apply at the next start, other board settings apply at once",
        boardMessage(&model_settings.shared().launch_locks, combined_plan),
    );
    const out_clear_empty = try save(&host, arena, io, settings_path, parseRequest(arena, "{\"server\":{\"board\":{\"workspace_root\":\"\"}}}").ok, "", null);
    try testing.expect(out_clear_empty == .saved);
    {
        var disk = model_settings.load(a, io, settings_path);
        defer disk.deinit();
        try testing.expect(model_settings.server(&disk).board.workspace_root == null);
    }
    const out_set2 = try save(&host, arena, io, settings_path, parseRequest(arena, body_ok).ok, "", null);
    try testing.expect(out_set2 == .saved);
    const out_clear_null = try save(&host, arena, io, settings_path, parseRequest(arena, "{\"server\":{\"board\":{\"workspace_root\":null}}}").ok, "", null);
    try testing.expect(out_clear_null == .saved);
    {
        var disk = model_settings.load(a, io, settings_path);
        defer disk.deinit();
        try testing.expect(model_settings.server(&disk).board.workspace_root == null);
    }
}

test "settings api: saving server.board persists to file and updates live server_state" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var path_buf: [600]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

    const saved_flag = server_state.shared().fast_model_flag;
    defer {
        server_state.shared().fast_model_flag = saved_flag;
        server_state.applyBoardSettings(io, .{});
    }
    server_state.shared().fast_model_flag = null;
    server_state.applyBoardSettings(io, .{});

    const StubHost = struct {
        io: std.Io,
        path: []const u8,
        fn write(self: *@This(), arena: std.mem.Allocator, sections: []const model_settings.SectionEdits) !void {
            return model_settings.writeSectionsLocked(arena, self.io, self.path, sections);
        }
        fn forgetAll(_: *@This()) void {}
        fn forgetModel(_: *@This()) void {}
        fn cacheBudget(_: *@This(), _: ?std.json.Value) []const u8 {
            return "";
        }
        fn modelCacheBudget(_: *@This(), _: ?std.json.Value) void {}
        fn modelsDir(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn hfCache(_: *@This(), _: std.mem.Allocator) []const u8 {
            return "";
        }
        fn rearmDisk(_: *@This()) void {}
    };
    var host = StubHost{ .io = io, .path = path };

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const plan = parseRequest(arena_state.allocator(),
        \\{"server":{"board":{"enabled":true,"fast_model":"compact-4bpw","default_compact_pct":80,"default_max_turns":48,"thinking_watchdog_chars":131072,"default_access":"full_access"}}}
    ).ok;
    const out = try save(&host, arena_state.allocator(), io, path, plan, "", null);
    try testing.expect(out == .saved);

    // Live server_state reflects all saved board settings immediately.
    try testing.expect(server_state.boardEnabled());
    var fast_buf: [@import("flag_value.zig").MAX_FAST_MODEL_BYTES]u8 = undefined;
    try testing.expectEqualStrings("compact-4bpw", server_state.configuredFastModel(io, &fast_buf).?);
    try testing.expectEqual(@as(u8, 80), server_state.boardDefaultCompactPct());
    try testing.expectEqual(@as(u16, 48), server_state.boardDefaultMaxTurns());
    try testing.expectEqual(model_settings.BoardAccess.full_access, server_state.boardDefaultAccess());
    try testing.expectEqual(@as(usize, 131072), server_state.boardThinkingWatchdogChars());

    // Round-trip from disk matches live state.
    var disk = model_settings.load(a, io, path);
    defer disk.deinit();
    const b = model_settings.server(&disk).board;
    try testing.expectEqual(@as(?bool, true), b.enabled);
    try testing.expectEqualStrings("compact-4bpw", b.fast_model.?);
    try testing.expectEqual(@as(?u8, 80), b.default_compact_pct);
    try testing.expectEqual(@as(?u16, 48), b.default_max_turns);
    try testing.expectEqual(@as(?usize, 131072), b.thinking_watchdog_chars);
    try testing.expectEqual(@as(?model_settings.BoardAccess, .full_access), b.default_access);

    // Individual null reset restores thinking_watchdog_chars to default without clobbering siblings.
    const null_wd_plan = parseRequest(arena_state.allocator(), "{\"server\":{\"board\":{\"thinking_watchdog_chars\":null}}}").ok;
    try testing.expect((try save(&host, arena_state.allocator(), io, path, null_wd_plan, "", null)) == .saved);
    try testing.expectEqual(@as(usize, 64_000), server_state.boardThinkingWatchdogChars());
    {
        var disk2 = model_settings.load(a, io, path);
        defer disk2.deinit();
        const b2 = model_settings.server(&disk2).board;
        try testing.expectEqual(@as(?usize, null), b2.thinking_watchdog_chars);
        try testing.expectEqual(@as(?u16, 48), b2.default_max_turns);
    }

    // Re-set non-default watchdog, then verify full board reset clears both file and live server_state back to defaults.
    const set_wd_plan = parseRequest(arena_state.allocator(), "{\"server\":{\"board\":{\"thinking_watchdog_chars\":0}}}").ok;
    try testing.expect((try save(&host, arena_state.allocator(), io, path, set_wd_plan, "", null)) == .saved);
    try testing.expectEqual(@as(usize, 0), server_state.boardThinkingWatchdogChars());

    const reset_plan = parseRequest(arena_state.allocator(), "{\"server\":{\"board\":null}}").ok;
    const out2 = try save(&host, arena_state.allocator(), io, path, reset_plan, "", null);
    try testing.expect(out2 == .saved);
    try testing.expect(!server_state.boardEnabled());
    try testing.expect(server_state.configuredFastModel(io, &fast_buf) == null);
    try testing.expectEqual(@as(u8, 90), server_state.boardDefaultCompactPct());
    try testing.expectEqual(@as(u16, 96), server_state.boardDefaultMaxTurns());
    try testing.expectEqual(@as(usize, 64_000), server_state.boardThinkingWatchdogChars());
    try testing.expectEqual(model_settings.BoardAccess.read_only, server_state.boardDefaultAccess());
}

test "settings api: writeSpec emits reaches_load=false for non-load keys and applyModelEditsOnEntry hot-swaps safely" {
    const a = testing.allocator;
    const io = testing.io;
    // 1. `writeSpec` marks `.reaches_load = false` keys explicitly so WebUI `needsReload` skips them.
    var spec_out: std.Io.Writer.Allocating = .init(a);
    defer spec_out.deinit();
    const spec_json = try json_text.writeAllocating(&spec_out, .{}, struct {
        fn build(jw: *JsonWriter) std.Io.Writer.Error!void {
            try jw.beginArray();
            for (model_settings.model_keys) |k| try writeSpec(jw, k);
            try jw.endArray();
        }
    }.build);
    var parsed_specs = try std.json.parseFromSlice(std.json.Value, a, spec_json, .{});
    defer parsed_specs.deinit();
    var seen_pt = false;
    var seen_mt = false;
    var seen_temp = false;
    var seen_top_p = false;
    var seen_top_k = false;
    for (parsed_specs.value.array.items) |item| {
        const nm = item.object.get("name").?.string;
        if (std.mem.eql(u8, nm, "preserve_thinking")) {
            try testing.expectEqual(false, item.object.get("reaches_load").?.bool);
            seen_pt = true;
        } else if (std.mem.eql(u8, nm, "max_tokens")) {
            try testing.expectEqual(false, item.object.get("reaches_load").?.bool);
            seen_mt = true;
        } else if (std.mem.eql(u8, nm, "temperature")) {
            try testing.expectEqual(false, item.object.get("reaches_load").?.bool);
            try testing.expect(item.object.get("min_exclusive") == null);
            seen_temp = true;
        } else if (std.mem.eql(u8, nm, "top_p")) {
            try testing.expectEqual(false, item.object.get("reaches_load").?.bool);
            try testing.expectEqual(true, item.object.get("min_exclusive").?.bool);
            seen_top_p = true;
        } else if (std.mem.eql(u8, nm, "top_k")) {
            try testing.expectEqual(false, item.object.get("reaches_load").?.bool);
            seen_top_k = true;
        } else {
            try testing.expect(item.object.get("reaches_load") == null);
        }
    }
    try testing.expect(seen_pt and seen_mt and seen_temp and seen_top_p and seen_top_k);

    // 2. Live hot-reconfig on a ready entry with static ledger + RAM prefix cache.
    var reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/tmp/m", 1);
    var cfg: model_mod.ModelConfig = .{
        .model_type = "qwen4_exp",
        .max_position_embeddings = 65_536,
        .max_concurrent = 2,
        .static_prefill_chunk = 2048,
    };
    var ledger: @import("billing/ledger.zig").Ledger = .{};
    ledger.setBudget(32 << 30);
    const terms: @import("billing/ledger.zig").RequestTerms = .{ .per_token = 1024, .fixed = 64 << 20, .points = 0 };
    ledger.terms = terms;
    const model_bill: u64 = 16 << 30;
    const init_sc = static_bill.sealContext(&cfg, ledger.budget() - model_bill, terms);
    ledger.context.store(init_sc.fits, .release);
    ledger.sealFloor(model_bill, init_sc.ctx.tokens, init_sc.window, static_bill.sealFloorBytes(&cfg, ledger.budget(), model_bill, terms, init_sc.ctx.tokens));
    cfg.static_ledger = &ledger;
    defer cfg.static_ledger = null;

    entry.state = .ready;
    entry.config = &cfg;
    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 2 << 30);
    entry.prefix_cache.?.session_floor = 2;
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.config = null;
    }

    const empty_locks: model_settings.LaunchLocks = .{};
    // Zero-reload & in-place knobs all apply immediately (`applied == 7`) and update `loadedWith`.
    const live_edits = [_]Edit{
        .{ .key = "preserve_thinking", .value = .{ .bool = false } },
        .{ .key = "max_tokens", .value = .{ .integer = 4096 } },
        .{ .key = "max_kv_tokens", .value = .{ .integer = 32768 } },
        .{ .key = "ctx_size", .value = .{ .integer = 16384 } },
        .{ .key = "prefill_chunk_max", .value = .{ .string = "4096" } },
        .{ .key = "prefix_cache_mem_gb", .value = .{ .float = 1.5 } },
        .{ .key = "max_concurrent", .value = .{ .integer = 4 } },
    };
    const r1 = applyModelEditsOnEntry(a, entry, &live_edits, &empty_locks);
    try testing.expectEqual(@as(usize, live_edits.len), r1.applied);
    try testing.expectEqual(@as(?bool, false), cfg.overrides.preserve_thinking);
    try testing.expectEqual(@as(?u32, 4096), cfg.overrides.max_tokens);
    try testing.expectEqual(@as(u64, 32768), cfg.max_kv_tokens);
    try testing.expectEqual(@as(u32, 16384), cfg.overrides.ctx);
    try testing.expectEqual(@as(u32, 16384), ledger.servedContext());
    try testing.expectEqual(@as(?u32, 4096), cfg.overrides.prefill_chunk_max);
    try testing.expectEqual(@as(?u32, 15), cfg.overrides.prefix_cache_mem_tenths);
    try testing.expectEqual(@as(u64, 15 * (1 << 30) / 10), entry.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u32, 4), cfg.max_concurrent);
    try testing.expectEqual(@as(u32, 4), entry.prefix_cache.?.session_floor);

    // Unsafe / cold-reload-only knobs MUST NOT claim live apply (`applied == 0`):
    // - Cooler `max_concurrent` crossing `4 -> 1` (changes joined-row mode)
    // - `prefill_chunk_max = 1024` excluding fixed `static_prefill_chunk = 2048`
    // - `ctx_size = 65536` exceeding `max_kv_tokens = 32768`
    // - Cold-reload keys `kv_quant`, `vision`, `mtp`, `yarn_factor`
    const reload_edits = [_]Edit{
        .{ .key = "max_concurrent", .value = .{ .integer = 1 } },
        .{ .key = "prefill_chunk_max", .value = .{ .string = "1024" } },
        .{ .key = "ctx_size", .value = .{ .integer = 65536 } },
        .{ .key = "kv_quant", .value = .{ .string = "4" } },
        .{ .key = "vision", .value = .{ .bool = false } },
        .{ .key = "mtp", .value = .{ .bool = false } },
        .{ .key = "yarn_factor", .value = .{ .string = "2" } },
    };
    const r2 = applyModelEditsOnEntry(a, entry, &reload_edits, &empty_locks);
    try testing.expectEqual(@as(usize, 0), r2.applied);
    try testing.expectEqual(@as(u32, 4), cfg.max_concurrent);
    try testing.expectEqual(@as(u32, 16384), cfg.overrides.ctx);

    // Busy entry (`refcount > 0`) refuses ALL non-atomic config mutations so lockless HTTP readers never race.
    entry.refcount.store(1, .release);
    defer entry.refcount.store(0, .release);
    const busy_edits = [_]Edit{
        .{ .key = "preserve_thinking", .value = .{ .bool = true } },
        .{ .key = "max_tokens", .value = .{ .integer = 8192 } },
        .{ .key = "max_kv_tokens", .value = .{ .integer = 16384 } },
        .{ .key = "prefix_cache_mem_gb", .value = .{ .float = 2.0 } },
        .{ .key = "ctx_size", .value = .{ .integer = 8192 } },
        .{ .key = "max_concurrent", .value = .{ .integer = 2 } },
    };
    const r3 = applyModelEditsOnEntry(a, entry, &busy_edits, &empty_locks);
    try testing.expectEqual(@as(usize, 0), r3.applied);
    try testing.expectEqual(@as(?bool, false), cfg.overrides.preserve_thinking);
    try testing.expectEqual(@as(?u32, 4096), cfg.overrides.max_tokens);
    try testing.expectEqual(@as(u64, 32768), cfg.max_kv_tokens);
    try testing.expectEqual(@as(u32, 16384), cfg.overrides.ctx);
    try testing.expectEqual(@as(u32, 4), cfg.max_concurrent);
}

test "settings api: ban_script renders default off, choices, flag lock, saves to server_state, and rejects invalid values" {
    const a = testing.allocator;
    const saved_locks = model_settings.shared().launch_locks;
    const saved_file = server_state.banScriptFile();
    const saved_flag = runtime_state.banScriptFlag();
    defer {
        model_settings.shared().launch_locks = saved_locks;
        server_state.setBanScriptFile(saved_file);
        runtime_state.setBanScriptFlag(saved_flag);
    }
    model_settings.shared().launch_locks = .{};
    runtime_state.setBanScriptFlag(null);
    server_state.setBanScriptFile(null);

    const view: ServerView = .{ .default_models_dir = "/h/.sushi/models", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    {
        var file = try model_settings.parse(a, "{\"server\": {\"ban_script\": \"cjk\"}}");
        defer file.deinit();
        const body = try render(a, "/h/s.json", &file, &.{}, &locks, view);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const bs = parsed.value.object.get("server").?.object.get("ban_script").?.object;
        try testing.expectEqualStrings("cjk", bs.get("file").?.string);
        try testing.expectEqualStrings("off", bs.get("default").?.string);
        try testing.expectEqualStrings("file", bs.get("source").?.string);
        try testing.expect(!bs.get("locked").?.bool);
        try testing.expect(bs.get("flag").? == .null);
        const choices = bs.get("choices").?.array.items;
        try testing.expectEqual(@as(usize, 2), choices.len);
        try testing.expectEqualStrings("off", choices[0].string);
        try testing.expectEqualStrings("cjk", choices[1].string);
    }

    locks.ban_script.pin("cjk", .{});
    {
        var empty = try model_settings.parse(a, "{}");
        defer empty.deinit();
        const body = try render(a, "/h/s.json", &empty, &.{}, &locks, view);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const bs = parsed.value.object.get("server").?.object.get("ban_script").?.object;
        try testing.expect(bs.get("file").? == .null);
        try testing.expectEqualStrings("cjk", bs.get("flag").?.string);
        try testing.expectEqualStrings("flag", bs.get("source").?.string);
        try testing.expect(bs.get("locked").?.bool);
    }

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    try testing.expectEqualStrings("cjk", parseRequest(ar, "{\"server\":{\"ban_script\":\"cjk\"}}").ok.server_edits[0].value.?.string);
    try testing.expectEqualStrings("off", parseRequest(ar, "{\"server\":{\"ban_script\":\"off\"}}").ok.server_edits[0].value.?.string);
    try testing.expect(parseRequest(ar, "{\"server\":{\"ban_script\":null}}").ok.server_edits[0].value == null);
    try expectRejected("{\"server\":{\"ban_script\":\"latin\"}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"ban_script\":true}}", 400, "invalid_setting");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const path = try std.fmt.allocPrint(ar, "{s}/model-settings.json", .{dir});

    var host: TestHost = .{ .io = testing.io, .path = path };
    const out1 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"ban_script\":\"cjk\"}}").ok, "", null);
    try testing.expect(out1 == .saved);
    try testing.expectEqual(@as(?script_ban.Script, .cjk), server_state.banScriptFile());
    try testing.expectEqual(script_ban.Script.cjk, server_state.activeBanScript().value);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_all }, host.events[0..host.n_events]);

    host = .{ .io = testing.io, .path = path };
    const out2 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"ban_script\":null}}").ok, "", null);
    try testing.expect(out2 == .saved);
    try testing.expectEqual(@as(?script_ban.Script, null), server_state.banScriptFile());
    try testing.expectEqual(script_ban.Script.off, server_state.activeBanScript().value);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_all }, host.events[0..host.n_events]);

    // When --ban-script pins the launch lock, save() persists to file without triggering forget_all
    // and returns the flag-lock message while activeBanScript() keeps the flag value.
    model_settings.shared().launch_locks.ban_script.pin("cjk", .{});
    runtime_state.setBanScriptFlag(.cjk);
    host = .{ .io = testing.io, .path = path };
    const out3 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"ban_script\":\"off\"}}").ok, "", null);
    try testing.expect(out3 == .saved);
    try testing.expectEqual(@as(usize, 1), out3.saved.len);
    try testing.expectEqualStrings("saved; --ban-script still sets it until a start without it", out3.saved[0]);
    try testing.expectEqualSlices(TestHost.Event, &.{.write}, host.events[0..host.n_events]);
    try testing.expectEqual(@as(?script_ban.Script, .off), server_state.banScriptFile());
    const active = server_state.activeBanScript();
    try testing.expectEqual(script_ban.Script.cjk, active.value);
    try testing.expect(active.source == .flag);
}

test "settings api: kv_offload keys render defaults and locks, save to server_state, and reject invalid values" {
    const a = testing.allocator;
    // TestHost.forgetAll reads the margin via ceilingNow. Keep this settings test GPU-independent.
    const saved_ceiling = bills_machine.staticCeilingOverride().*;
    defer bills_machine.staticCeilingOverride().* = saved_ceiling;
    bills_machine.staticCeilingOverride().* = 100 << 30;
    const saved_locks = model_settings.shared().launch_locks;
    const saved_mode = server_state.kvOffloadFile();
    const saved_flag = runtime_state.shared().kv_offload_flag;
    const saved_dir_flag = runtime_state.shared().kv_offload_dir_flag;
    defer {
        model_settings.shared().launch_locks = saved_locks;
        server_state.setKvOffloadFile(saved_mode);
        server_state.setKvOffloadDirFile(testing.io, null);
        runtime_state.shared().kv_offload_flag = saved_flag;
        runtime_state.shared().kv_offload_dir_flag = saved_dir_flag;
    }
    model_settings.shared().launch_locks = .{};
    runtime_state.shared().kv_offload_flag = null;
    runtime_state.shared().kv_offload_dir_flag = null;
    server_state.setKvOffloadFile(null);
    server_state.setKvOffloadDirFile(testing.io, null);

    const view: ServerView = .{ .default_models_dir = "/h/.sushi/models", .boot_roots = &.{}, .ask_bytes = 20 << 30 };
    var locks: model_settings.LaunchLocks = .{};
    {
        var file = try model_settings.parse(a, "{\"server\": {\"kv_offload\": \"on\", \"kv_offload_dir\": \"/var/kv\"}}");
        defer file.deinit();
        const body = try render(a, "/h/s.json", &file, &.{}, &locks, view);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const srv = parsed.value.object.get("server").?.object;
        const mode = srv.get("kv_offload").?.object;
        try testing.expectEqualStrings("on", mode.get("file").?.string);
        try testing.expectEqualStrings("off", mode.get("default").?.string);
        try testing.expectEqualStrings("file", mode.get("source").?.string);
        try testing.expect(!mode.get("locked").?.bool);
        try testing.expect(mode.get("flag").? == .null);
        const choices = mode.get("choices").?.array.items;
        try testing.expectEqual(@as(usize, 2), choices.len);
        try testing.expectEqualStrings("off", choices[0].string);
        try testing.expectEqualStrings("on", choices[1].string);
        try testing.expectEqualStrings("/var/kv", srv.get("kv_offload_dir").?.object.get("file").?.string);
        try testing.expect(srv.get("kv_offload_ram_gb") == null);
    }
    locks.kv_offload.pin("off", .{});
    {
        var empty = try model_settings.parse(a, "{}");
        defer empty.deinit();
        const body = try render(a, "/h/s.json", &empty, &.{}, &locks, view);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const mode = parsed.value.object.get("server").?.object.get("kv_offload").?.object;
        try testing.expect(mode.get("file").? == .null);
        try testing.expectEqualStrings("off", mode.get("flag").?.string);
        try testing.expectEqualStrings("flag", mode.get("source").?.string);
        try testing.expect(mode.get("locked").?.bool);
    }

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const ar = arena_state.allocator();
    try testing.expectEqualStrings("on", parseRequest(ar, "{\"server\":{\"kv_offload\":\"on\"}}").ok.server_edits[0].value.?.string);
    try testing.expect(parseRequest(ar, "{\"server\":{\"kv_offload\":null}}").ok.server_edits[0].value == null);
    try expectRejected("{\"server\":{\"kv_offload\":\"maybe\"}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"kv_offload\":true}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"kv_offload\":\"auto\"}}", 400, "invalid_setting");
    try expectRejected("{\"server\":{\"kv_offload_ram_gb\":8}}", 400, "unknown_setting");
    try expectRejected("{\"server\":{\"kv_offload_dir\":\"relative\"}}", 400, "invalid_setting");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(testing.io, &dir_buf)];
    const path = try std.fmt.allocPrint(ar, "{s}/model-settings.json", .{dir});

    model_settings.shared().launch_locks = .{};
    var host: TestHost = .{ .io = testing.io, .path = path };
    const out1 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"kv_offload\":\"on\",\"kv_offload_dir\":\"/var/kv\"}}").ok, "", null);
    try testing.expect(out1 == .saved);
    try testing.expectEqual(@as(?kv_offload_types.Mode, .on), server_state.kvOffloadFile());
    var dir_out: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqualStrings("/var/kv", server_state.activeKvOffloadDir(testing.io, &dir_out).?);
    const active = server_state.activeKvOffloadConfig(testing.io, &dir_out);
    try testing.expectEqual(kv_offload_types.Mode.on, active.mode);
    try testing.expectEqualSlices(TestHost.Event, &.{ .write, .forget_all }, host.events[0..host.n_events]);

    host = .{ .io = testing.io, .path = path };
    const out2 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"kv_offload\":null,\"kv_offload_dir\":null}}").ok, "", null);
    try testing.expect(out2 == .saved);
    try testing.expectEqual(@as(?kv_offload_types.Mode, null), server_state.kvOffloadFile());
    try testing.expectEqual(@as(?[]const u8, null), server_state.activeKvOffloadDir(testing.io, &dir_out));
    try testing.expectEqual(kv_offload_types.Mode.off, server_state.activeKvOffloadMode().value);

    // A launch flag keeps outranking the saved value, and saving under it does not force a reload.
    model_settings.shared().launch_locks.kv_offload.pin("off", .{});
    runtime_state.shared().kv_offload_flag = .off;
    host = .{ .io = testing.io, .path = path };
    const out3 = try save(&host, ar, testing.io, path, parseRequest(ar, "{\"server\":{\"kv_offload\":\"on\"}}").ok, "", null);
    try testing.expect(out3 == .saved);
    try testing.expectEqualStrings("saved; --kv-offload still sets it until a start without it", out3.saved[0]);
    try testing.expectEqualSlices(TestHost.Event, &.{.write}, host.events[0..host.n_events]);
    try testing.expectEqual(@as(?kv_offload_types.Mode, .on), server_state.kvOffloadFile());
    const flagged = server_state.activeKvOffloadMode();
    try testing.expectEqual(kv_offload_types.Mode.off, flagged.value);
    try testing.expect(flagged.source == .flag);
}

test "settings api: Engram edits survive save and reload as a choice and a boolean" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const path = try std.fmt.allocPrint(a, "{s}/model-settings.json", .{dir});
    defer a.free(path);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const plan = parseRequest(arena.allocator(),
        \\{"model":"pack","set":{"engram_cache_rows":"8M","engram_resident_scales":false}}
    ).ok;
    try model_settings.writeEdits(a, io, path, "/pack", plan.model_edits);
    var file = model_settings.load(a, io, path);
    defer file.deinit();
    const o = file.lookup("/pack");
    try testing.expectEqualStrings("8M", overrideValue(o, "engram_cache_rows").?.string);
    try testing.expect(!overrideValue(o, "engram_resident_scales").?.bool);
}

test "settings api: engram RAM by choice accounts for disk scales and clamped table rows" {
    var file = try model_settings.parse(testing.allocator, "{}");
    defer file.deinit();
    const rows = [_]ModelRow{.{ .id = "table", .path = "/m/a", .state = "unloaded", .bytes = 5, .fit = .{
        .arch = "a",
        .streams_experts = false,
        .has_vision = false,
        .has_engram = true,
        .has_engram_scales = true,
        .engram_geometry = .{ .rows = .{ 64, 0, 0, 0 }, .width = 256, .sdim = 8, .scale_bytes = 512, .auto_rows = 1 << 20 },
    } }};
    const body = try render(testing.allocator, "/h/s.json", &file, &rows, &.{}, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0 });
    defer testing.allocator.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, body, .{});
    defer parsed.deinit();
    const limits = parsed.value.object.get("models").?.array.items[0].object.get("limits").?.object;
    const costs = limits.get("engram_cache_rows").?.object;
    const auto = costs.get("auto_scales").?.object;
    try testing.expect(!auto.get("off").?.bool and !auto.get("1M").?.bool);
    try testing.expect(!limits.get("engram_resident_scales").?.object.get("auto_on").?.bool);
    const ram = costs.get("bytes").?.object;
    try testing.expectEqual(@as(i64, 0), ram.get("off").?.integer);
    try testing.expectEqual(ram.get("1M").?.integer + 512, costs.get("disk_bytes").?.object.get("4M").?.integer);
    try testing.expectEqual(@as(i64, 512), limits.get("engram_resident_scales").?.object.get("on_bytes").?.integer);
}

test "settings api: expert_cache_bias hot-swap rescales cached ratios across presets, preserves live calibrator, and clears on raw" {
    if (arch_config.ofConfigType("deepseek_v41") == null) return error.SkipZigTest;
    const a = testing.allocator;
    var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("dsv", "/tmp/dsv-auto-test", 1);

    const saved_flag = model_settings.shared().expert_cache_bias_flag;
    defer model_settings.shared().expert_cache_bias_flag = saved_flag;
    model_settings.shared().expert_cache_bias_flag = null;

    const expert_stream = @import("expert_stream_types.zig");
    var eng: expert_stream.Engine = .{
        .allocator = a,
        .geometry = .{ .layers = 4, .experts = 8, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .cache_bytes = 1, .expert_bytes = 1, .slots_per_layer = 1, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = undefined,
        .layers = &.{},
        .s = .{ .ctx = null },
        .forward_clock = undefined,
        .cache_bias = 0.70,
        .cache_bias_label = "medium",
        .bias_auto_key = 0xdead_beef_cafe_1234,
    };
    defer {
        if (eng.cache_bias_per_layer) |bl| a.free(bl);
        if (eng.bias_auto_ratios) |r| a.free(r);
        if (eng.bias_auto) |cal| cal.deinit();
    }
    const prof = try a.dupe(f32, &.{ 0.4, 0.8, 1.2, 1.6 });
    eng.cache_bias_per_layer = prof;
    const cal0 = try bias_auto_mod.Calibrator.init(a, 4, 8);
    eng.bias_auto = cal0;
    eng.bias_auto_tick = 999_999;

    var cfg: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_layout = .trellis_k4,
    };
    cfg.overrides.expert_cache_bias = .{ .preset = .medium };
    var xfm: trunk_mod.Trunk = undefined;
    xfm.arch = @import("arch/meta.zig").ofModelType("deepseek_v41").?;
    xfm.config = cfg;
    xfm.expert_stream = &eng;
    entry.state = .ready;
    entry.config = &cfg;
    entry.handle = arch_handle.handleOf(&xfm);
    defer {
        entry.handle = null;
        entry.config = null;
    }

    const empty_locks: model_settings.LaunchLocks = .{};
    // 1. Preset -> preset while calibrating MUST preserve live pointers and update target mean.
    const r_same = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "high" } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_same.applied);
    try testing.expectEqual(@as(?[]const f32, prof), eng.cache_bias_per_layer);
    try testing.expectEqual(@as(?*bias_auto_mod.Calibrator, cal0), eng.bias_auto);
    try testing.expectApproxEqAbs(@as(f32, 1.20), eng.cache_bias, 1e-6);

    // 2. Preset -> explicit raw float detaches and frees both profile and calibrator cleanly.
    const r_raw = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .float = 0.75 } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_raw.applied);
    try testing.expect(eng.cache_bias_per_layer == null);
    try testing.expect(eng.bias_auto == null);
    try testing.expectApproxEqAbs(@as(f32, 0.75), eng.cache_bias, 1e-6);

    // 3. Raw -> preset with no cached ratios arms a fresh calibrator and resets bias_auto_tick to 0.
    const r_cal = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "high" } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_cal.applied);
    try testing.expect(eng.bias_auto != null);
    try testing.expectEqual(@as(u64, 0), eng.bias_auto_tick);

    // 4. With cached ratios in memory, preset -> preset (`verylow`, `low`) rescales in-place with zero recalibration.
    if (eng.bias_auto) |c_old| c_old.deinit();
    eng.bias_auto = null;
    const ratios = try a.dupe(f32, &.{ 0.5, 1.0, 1.0, 1.5 });
    eng.bias_auto_ratios = ratios;
    const r_vlow = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "verylow" } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_vlow.applied);
    try testing.expect(eng.bias_auto == null);
    try testing.expectApproxEqAbs(@as(f32, 0.20), eng.cache_bias, 1e-6);
    try testing.expectEqualStrings("verylow", eng.cache_bias_label.?);
    const low_ptr = eng.cache_bias_per_layer.?;
    try testing.expectApproxEqAbs(@as(f32, 0.10), low_ptr[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.30), low_ptr[3], 1e-6);

    const r_low = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "low" } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_low.applied);
    try testing.expect(eng.bias_auto == null);
    try testing.expectEqual(@as(?[]f32, low_ptr), eng.cache_bias_per_layer);
    try testing.expectApproxEqAbs(@as(f32, 0.40), eng.cache_bias, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.20), low_ptr[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.60), low_ptr[3], 1e-6);

    // 5. Qwen4 (`CacheBiasScale.unified`) switching between presets reuses `cache_bias_per_layer` in-place.
    if (arch_config.ofConfigType("qwen4_exp") != null) {
        cfg.model_type = "qwen4_exp";
        cfg.expert_layout = .bf16_fused;
        xfm.config = cfg;
        const r_qw = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_qw.applied);
        try testing.expect(eng.bias_auto == null);
        try testing.expectEqual(@as(?[]f32, low_ptr), eng.cache_bias_per_layer);
        try testing.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.35), eng.cache_bias_per_layer.?[0], 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.05), eng.cache_bias_per_layer.?[3], 1e-6);
    }

    // 6. Allocation failure on initial auto allocation leaves live scalar bias/label untouched.
    const r_raw2 = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .float = 0.40 } }}, &empty_locks);
    try testing.expectEqual(@as(usize, 1), r_raw2.applied);
    try testing.expect(eng.cache_bias_per_layer == null);
    {
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        eng.allocator = failing.allocator();
        eng.bias_ctrl.allocator = failing.allocator();
        const r_oom = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "high" } }}, &empty_locks);
        eng.allocator = a;
        eng.bias_ctrl.allocator = a;
        try testing.expectEqual(@as(usize, 0), r_oom.applied);
        try testing.expect(eng.cache_bias_per_layer == null);
        try testing.expectApproxEqAbs(@as(f32, 0.40), eng.cache_bias, 1e-6);
        try testing.expect(eng.cache_bias_label == null);
    }

    // 6b. Cold calibration OOM (no cached ratios yet) leaves live scalar bias/label untouched and allocates no partial calibrator.
    {
        const saved_ratios = eng.bias_auto_ratios;
        eng.bias_auto_ratios = null;
        defer eng.bias_auto_ratios = saved_ratios;
        var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
        eng.allocator = failing.allocator();
        eng.bias_ctrl.allocator = failing.allocator();
        const r_cold_oom = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "high" } }}, &empty_locks);
        eng.allocator = a;
        eng.bias_ctrl.allocator = a;
        try testing.expectEqual(@as(usize, 0), r_cold_oom.applied);
        try testing.expect(eng.bias_auto == null);
        try testing.expect(eng.cache_bias_per_layer == null);
        try testing.expectApproxEqAbs(@as(f32, 0.40), eng.cache_bias, 1e-6);
        try testing.expect(eng.cache_bias_label == null);
    }

    // 7. Active prefix cache blocks any layout-key change (low -> max or medium -> raw at same mean);
    // an attached HotPrefixCache with no active tier allows it.
    {
        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1024);
        defer {
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
        }
        cfg.model_type = "deepseek_v41";
        cfg.expert_layout = .trellis_k4;
        cfg.overrides.expert_cache_bias = .{ .preset = .medium };
        xfm.config = cfg;
        eng.cache_bias = 0.70;
        eng.cache_bias_label = "medium";
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "max" } }}, &empty_locks).applied);
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .float = 0.70 } }}, &empty_locks).applied);
        // Same layout key (medium -> medium) is still allowed live; medium -> auto is blocked (distinct layout key).
        try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &empty_locks).applied);
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &empty_locks).applied);
        // With all tiers inactive (`ram_enabled = false`, `seats_ram_enabled = false`, `disk = null`), layout change succeeds.
        entry.prefix_cache.?.ram_enabled = false;
        entry.prefix_cache.?.seats_ram_enabled = false;
        try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "max" } }}, &empty_locks).applied);
        try testing.expectApproxEqAbs(@as(f32, 2.00), eng.cache_bias, 1e-6);
    }

    // 8. Static `SUSHI_BIAS_PROFILE` (`cache_bias_per_layer != null`, `bias_auto_ratios == null`, `bias_auto == null`)
    // refuses live edits instead of destroying the env profile or claiming a switch applied.
    {
        if (eng.cache_bias_per_layer) |bl| a.free(bl);
        const env_prof = try a.dupe(f32, &.{ 0.3, 0.6, 0.9, 1.2 });
        eng.cache_bias_per_layer = env_prof;
        const saved_ratios = eng.bias_auto_ratios;
        eng.bias_auto_ratios = null;
        eng.bias_auto = null;
        defer {
            eng.bias_auto_ratios = saved_ratios;
            if (eng.cache_bias_per_layer) |bl| a.free(bl);
            eng.cache_bias_per_layer = null;
        }
        eng.cache_bias = 0.50;
        eng.cache_bias_label = "medium";
        cfg.model_type = "deepseek_v41";
        cfg.expert_layout = .trellis_k4;
        cfg.overrides.expert_cache_bias = .{ .preset = .medium };
        xfm.config = cfg;
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "off" } }}, &empty_locks).applied);
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "high" } }}, &empty_locks).applied);
        try testing.expectEqual(@as(?[]f32, env_prof), eng.cache_bias_per_layer);
        try testing.expectApproxEqAbs(@as(f32, 0.50), eng.cache_bias, 1e-6);
    }

    // 10. Sealed Cooler (`static_ledger != null`) allows `off -> >0` iff `spec_pen` is already allocated (`>0 -> off -> >0` symmetry).
    {
        var dummy_ledger: @import("billing/ledger.zig").Ledger = .{};
        cfg.static_ledger = &dummy_ledger;
        xfm.config = cfg;
        defer {
            cfg.static_ledger = null;
            xfm.config = cfg;
            eng.layers = &.{};
        }
        var layers = [_]@import("expert_stream_types.zig").LayerState{.{
            .cache = @import("expert_stream_types.zig").GroupCache.empty(a),
            .active = true,
            .borrowed = false,
            .spec_fixed = true,
            .spec_pen = .{ .ctx = null },
        }};
        eng.layers = &layers;
        eng.cache_bias = 0.0;
        eng.cache_bias_label = null;
        // Missing `spec_pen` refuses `0 -> >0`.
        try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .float = 0.5 } }}, &empty_locks).applied);
        // Pre-allocated `spec_pen` allows `0 -> >0` symmetrically (e.g. after `>0 -> off`).
        layers[0].spec_pen = .{ .ctx = @ptrFromInt(0x1000) };
        try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .float = 0.5 } }}, &empty_locks).applied);
        try testing.expectApproxEqAbs(@as(f32, 0.5), eng.cache_bias, 1e-6);
        layers[0].spec_pen = .{ .ctx = null };
    }

    // 11. `auto` arms `bias_adaptive`, pinning disarms it, active prefix cache blocks `medium <-> auto`,
    //     `refreshSpec` rollback restores `old_adaptive`, and `pick_tolerance > 0` / `tp.on()` suppress it.
    {
        cfg.model_type = "deepseek_v41";
        cfg.expert_layout = .trellis_k4;
        cfg.overrides.expert_cache_bias = .{ .preset = .medium };
        xfm.config = cfg;
        eng.cache_bias = 0.70;
        eng.cache_bias_label = "medium";
        eng.bias_adaptive = null;

        // Arming `auto` initializes `bias_adaptive` at unified `medium` (0.70), strictly bounded in `[verylow=0.20, high=1.20]` (never `max=2.00`).
        try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &empty_locks).applied);
        try testing.expect(eng.bias_adaptive != null);
        try testing.expectApproxEqAbs(@as(f32, 0.70), eng.bias_adaptive.?.target, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.20), eng.bias_adaptive.?.floor, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 1.20), eng.bias_adaptive.?.ceiling, 1e-6);
        try testing.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
        try testing.expectEqualStrings("auto", eng.cache_bias_label.?);

        // `warming` suppresses `finishForward` feeding; 64 real decode forwards rescale `cache_bias_per_layer`
        // in place; `resetBiasAdaptive()` restores `target`, `cache_bias`, and `cache_bias_per_layer` to start.
        {
            var layers = [_]@import("expert_stream_types.zig").LayerState{.{
                .cache = @import("expert_stream_types.zig").GroupCache.empty(a),
            }};
            eng.layers = &layers;
            defer eng.layers = &.{};
            eng.forward_clock = @import("expert_stream_types.zig").Clock.init();
            const prof_ptr = eng.cache_bias_per_layer.?.ptr;

            eng.setWarming(true);
            for (0..bias_auto_mod.Adaptive.adjust_every + 4) |_| {
                eng.beginForward();
                layers[0].stats.union_members = 10;
                layers[0].stats.hits = 5;
                eng.finishForward(1);
            }
            try testing.expectEqual(@as(u64, 0), eng.bias_adaptive.?.forwards);
            try testing.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
            eng.setWarming(false);

            for (0..bias_auto_mod.Adaptive.adjust_every) |_| {
                eng.beginForward();
                layers[0].stats.union_members = 10;
                layers[0].stats.hits = 5;
                eng.finishForward(1);
            }
            const want_up: f32 = 0.70 * bias_auto_mod.Adaptive.up_mult;
            try testing.expectEqual(@as(u64, bias_auto_mod.Adaptive.adjust_every), eng.bias_adaptive.?.forwards);
            try testing.expectEqual(prof_ptr, eng.cache_bias_per_layer.?.ptr);
            try testing.expectApproxEqAbs(want_up, eng.bias_adaptive.?.target, 1e-6);
            try testing.expectApproxEqAbs(want_up, eng.cache_bias, 1e-6);
            try testing.expectApproxEqAbs(want_up * 0.5, eng.layerBias(0), 1e-6);
            try testing.expectApproxEqAbs(want_up * 1.5, eng.layerBias(3), 1e-6);

            eng.resetBiasAdaptive();
            try testing.expectEqual(@as(u64, 0), eng.bias_adaptive.?.forwards);
            try testing.expectApproxEqAbs(@as(f32, 0.70), eng.bias_adaptive.?.target, 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 0.70), eng.cache_bias, 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 0.35), eng.layerBias(0), 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 1.05), eng.layerBias(3), 1e-6);
        }

        // `refreshSpec` failure rolls back walked `bias_adaptive` + `cache_bias` + `per_layer` across both
        // preset switches (`auto -> medium`) and detaching transitions (`auto -> off`) under total OOM.
        {
            const walked: f32 = 0.85;
            eng.bias_adaptive.?.target = walked;
            eng.bias_ctrl.adaptive.?.target = walked;
            eng.cache_bias = walked;
            eng.bias_ctrl.target_delta = walked;
            bias_auto_mod.scaleProfileInto(eng.cache_bias_per_layer.?, eng.bias_auto_ratios.?, walked);
            _ = eng.bias_adaptive.?.feed(1, 2);
            try testing.expectEqual(@as(u64, 1), eng.bias_adaptive.?.forwards);
            const prof_ptr = eng.cache_bias_per_layer.?.ptr;
            var layer_cache = try @import("expert_stream_types.zig").GroupCache.init(a, 1, 8);
            defer layer_cache.deinit();
            var layers = [_]@import("expert_stream_types.zig").LayerState{.{
                .cache = layer_cache,
                .active = true,
                .borrowed = false,
                .spec_fixed = false,
                .spec_slots = .{ .ctx = @ptrFromInt(0x1000) },
            }};
            eng.layers = &layers;
            defer {
                layers[0].spec_slots = .{ .ctx = null };
                eng.layers = &.{};
            }
            var failing = testing.FailingAllocator.init(a, .{ .fail_index = 0 });
            eng.allocator = failing.allocator();
            eng.bias_ctrl.allocator = failing.allocator();
            const r_rb = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &empty_locks);
            const r_rb_off = applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "off" } }}, &empty_locks);
            eng.allocator = a;
            eng.bias_ctrl.allocator = a;
            try testing.expectEqual(@as(usize, 0), r_rb.applied);
            try testing.expectEqual(@as(usize, 0), r_rb_off.applied);
            try testing.expect(eng.bias_adaptive != null);
            try testing.expectEqual(@as(u64, 1), eng.bias_adaptive.?.forwards);
            try testing.expectApproxEqAbs(@as(f64, 0.5), eng.bias_adaptive.?.ema, 1e-12);
            try testing.expectApproxEqAbs(walked, eng.bias_adaptive.?.target, 1e-6);
            try testing.expectApproxEqAbs(walked, eng.cache_bias, 1e-6);
            try testing.expectApproxEqAbs(walked, eng.bias_ctrl.target_delta, 1e-6);
            try testing.expectEqual(prof_ptr, eng.cache_bias_per_layer.?.ptr);
            try testing.expectApproxEqAbs(walked * 0.5, eng.layerBias(0), 1e-6);
            try testing.expectApproxEqAbs(walked * 1.5, eng.layerBias(3), 1e-6);
            try testing.expectEqualStrings("auto", eng.cache_bias_label.?);
        }

        // Active prefix cache blocks both `auto -> medium` and `medium -> auto`.
        {
            entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1024);
            defer {
                if (entry.prefix_cache) |*hc| hc.deinit();
                entry.prefix_cache = null;
            }
            try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &empty_locks).applied);
            try testing.expect(eng.bias_adaptive != null);
        }

        // Pinning to `medium` (without active prefix cache) disarms `bias_adaptive`.
        try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "medium" } }}, &empty_locks).applied);
        try testing.expect(eng.bias_adaptive == null);

        // Active prefix cache blocks `medium -> auto` as well.
        {
            entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 4, 1024);
            defer {
                if (entry.prefix_cache) |*hc| hc.deinit();
                entry.prefix_cache = null;
            }
            try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &empty_locks).applied);
            try testing.expect(eng.bias_adaptive == null);
        }

        // `pick_tolerance > 0` suppresses `bias_adaptive`.
        {
            const saved_tol = expert_plan.shared().pick_tolerance;
            defer expert_plan.shared().pick_tolerance = saved_tol;
            expert_plan.shared().pick_tolerance = 0.1;
            try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &empty_locks).applied);
            try testing.expect(eng.bias_adaptive == null);
        }

        // Tensor parallelism (`tp.on()`) suppresses `bias_adaptive`.
        {
            const plan_api = @import("tensor/plan/plan_api.zig");
            const saved_mode = plan_api.current().mode;
            const saved_planned = tp.shared().planned_size;
            defer {
                plan_api.current().mode = saved_mode;
                tp.shared().planned_size = saved_planned;
            }
            plan_api.current().mode = .dry;
            tp.shared().planned_size = 2;
            try testing.expect(tp.on());
            try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "expert_cache_bias", .value = .{ .string = "auto" } }}, &empty_locks).applied);
            try testing.expect(eng.bias_adaptive == null);
        }
    }
}

test "settings api: live prefix_cache_mem_gb and disk detach respect resolver, ssd_first, and disk ask" {
    const a = testing.allocator;
    const empty_locks: model_settings.LaunchLocks = .{};

    const Resolver = struct {
        fn clampHalf(_: *model_mod.ModelConfig, requested: u64, _: scheduler.BudgetRevise, idle_out: *u64) u64 {
            const clamped = requested / 2;
            idle_out.* = clamped / 2;
            return clamped;
        }
    };

    var cfg: model_mod.ModelConfig = .{
        .model_type = "llama",
        .full_attention_interval = 0,
        .max_concurrent = 2,
    };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.plan.disk = .{ .mode = .cap, .bytes = 8 << 30, .source = .model_key };
    cfg.prefix_cache.setDiskAsk(cfg.prefix_cache.plan.disk);

    var xfm: trunk_mod.Trunk = undefined;
    xfm.config = cfg;
    xfm.expert_stream = null;

    var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("test-pc", "/tmp/test-pc", 1);
    entry.state = .ready;
    entry.config = &cfg;
    xfm.arch_state = .{};
    entry.handle = arch_handle.fixtureHandle(&xfm);
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.handle = null;
        entry.config = null;
    }

    const clamp_half = scheduler.control_plane.wrapMemResolver(Resolver.clampHalf);

    // 1. Null prefix_cache enabling 2 GiB live clamps via mem_resolver.
    const r_on = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 1), r_on.applied);
    try testing.expect(entry.prefix_cache != null);
    try testing.expectEqual(@as(u64, 1 << 30), entry.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), cfg.prefix_cache.resolvedRamBytes());
    try testing.expect(entry.prefix_cache.?.ram_enabled);
    try testing.expect(cfg.prefix_cache.isRamActive());
    try testing.expect(xfm.config.prefix_cache.isRamActive());
    try testing.expectEqual(@as(u64, 1 << 30), xfm.config.prefix_cache.resolvedRamBytes());

    // 2. SSD-first model updates ram_enabled, max_kv_bytes, max_entries, ssd_idle_mem on edit and clears on 0.
    entry.prefix_cache.?.ssd_first = true;
    const r_ssd_edit = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 4 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 1), r_ssd_edit.applied);
    try testing.expect(entry.prefix_cache.?.ram_enabled);
    try testing.expectEqual(@as(u64, 2 << 30), entry.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 1 << 30), entry.prefix_cache.?.ssd_idle_mem);
    try testing.expectEqual(@as(u64, 1 << 30), cfg.prefix_cache.resolvedRamBytes());
    try testing.expect(entry.prefix_cache.?.max_entries > 0);

    const r_ssd_off = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 1), r_ssd_off.applied);
    try testing.expect(!entry.prefix_cache.?.ram_enabled);
    try testing.expectEqual(@as(u64, 0), entry.prefix_cache.?.max_kv_bytes);
    try testing.expectEqual(@as(u64, 0), entry.prefix_cache.?.max_entries);
    try testing.expectEqual(@as(u64, 0), entry.prefix_cache.?.ssd_idle_mem);
    try testing.expect(!cfg.prefix_cache.isRamActive());
    try testing.expect(!xfm.config.prefix_cache.isRamActive());
    try testing.expect(!xfm.config.prefix_cache.hasResolvedRamBytes());
    try testing.expect(!cfg.prefix_cache.hasResolvedRamBytes());

    // 3. SSD-only KV offload (`kvp_required`) keeps RAM snapshots inactive even on positive live RAM edits.
    var fake_disk_kvp: kv_disk_cache.DiskTier = undefined;
    fake_disk_kvp.ssd_first = false;
    fake_disk_kvp.kvp_required = true;
    fake_disk_kvp.kvp_pins = .{};
    fake_disk_kvp.writer = null;
    entry.prefix_cache.?.ssd_first = false;
    entry.prefix_cache.?.ram_enabled = false;
    entry.prefix_cache.?.disk = fake_disk_kvp;
    errdefer entry.prefix_cache.?.disk = null;
    const r_kvp = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 1), r_kvp.applied);
    try testing.expect(!entry.prefix_cache.?.ram_enabled);
    try testing.expect(!cfg.prefix_cache.isRamActive());
    try testing.expect(!xfm.config.prefix_cache.isRamActive());
    try testing.expect(!xfm.config.prefix_cache.hasResolvedRamBytes());
    entry.prefix_cache.?.disk = null;

    // 4. Non-SSD-first model with disk != null promotes hc.ssd_first & d.ssd_first when RAM is disabled live.
    var fake_disk: kv_disk_cache.DiskTier = undefined;
    fake_disk.ssd_first = false;
    fake_disk.kvp_required = false;
    fake_disk.kvp_pins = .{};
    fake_disk.writer = null;
    entry.prefix_cache.?.ssd_first = false;
    entry.prefix_cache.?.ram_enabled = true;
    entry.prefix_cache.?.max_kv_bytes = 1 << 30;
    entry.prefix_cache.?.max_entries = 32;
    entry.prefix_cache.?.disk = fake_disk;
    const saved_ssd_first = prefix_cache_mod.shared().ssd_first_override;
    prefix_cache_mod.shared().ssd_first_override = true;
    defer prefix_cache_mod.shared().ssd_first_override = saved_ssd_first;
    const r_promote = applyModelEditsOnEntry(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
    );
    try testing.expectEqual(@as(usize, 1), r_promote.applied);
    try testing.expect(entry.prefix_cache.?.ssd_first);
    try testing.expect(entry.prefix_cache.?.disk.?.ssd_first);
    try testing.expect(!entry.prefix_cache.?.ram_enabled);

    // 4. Live prefix_cache_disk_gb: >0 -> 0 detach updates disk ask on both entry.config and xfm.config.
    entry.prefix_cache.?.ssd_first = false;
    const r_detach = applyModelEditsOnEntry(
        a,
        entry,
        &.{.{ .key = "prefix_cache_disk_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
    );
    try testing.expectEqual(@as(usize, 1), r_detach.applied);
    try testing.expect(r_detach.detached_disk != null);
    try testing.expect(entry.prefix_cache.?.disk == null);
    try testing.expectEqual(prefix_policy.DiskCacheAsk.Mode.off, bills_policy.diskAskFor(&cfg).mode);
    try testing.expect(!bills_policy.diskTierOn(&cfg));
    try testing.expectEqual(@as(u64, 0), bills_policy.diskBytesFor(&cfg));
    try testing.expectEqual(@as(u32, 0), bills_policy.effectiveSsmCheckpointStride(256, bills_policy.ramTierOn(&cfg), bills_policy.diskBytesFor(&cfg)));
    try testing.expectEqual(prefix_policy.DiskCacheAsk.Mode.off, xfm.config.prefix_cache.diskAsk().mode);
    try testing.expectEqual(@as(u64, 0), xfm.config.prefix_cache.diskAsk().bytes);

    // 5. Seated RAM cache resolves seat_ram_cap via mem_resolver, marks hot_changed, and refuses live disable.
    entry.prefix_cache.?.ram_enabled = false;
    entry.prefix_cache.?.seats_ram_enabled = true;
    entry.prefix_cache.?.seat_ram_cap = 20 << 30;
    const r_seat_drop = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 1), r_seat_drop.applied);
    try testing.expect(r_seat_drop.hot_changed);
    try testing.expect(entry.prefix_cache.?.seats_ram_enabled);
    try testing.expect(!entry.prefix_cache.?.ram_enabled);
    try testing.expectEqual(@as(u64, 1 << 30), entry.prefix_cache.?.seat_ram_cap);
    try testing.expectEqual(@as(u64, 1 << 30), cfg.prefix_cache.resolvedRamBytes());
    try testing.expectEqual(@as(u64, 1 << 30), xfm.config.prefix_cache.resolvedRamBytes());
    const r_seat_off = applyModelEditsOnEntryWithResolver(
        a,
        entry,
        &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
        clamp_half,
    );
    try testing.expectEqual(@as(usize, 0), r_seat_off.applied);
    try testing.expect(entry.prefix_cache.?.seats_ram_enabled);
    try testing.expectEqual(@as(u64, 1 << 30), entry.prefix_cache.?.seat_ram_cap);
}

test "settings api: live prefix_cache_mem_gb configures and clears checkpoint stride, max, and lean_points on Mistral 5 and SSM" {
    const a = testing.allocator;
    const empty_locks: model_settings.LaunchLocks = .{};
    const saved_stride = runtime_state.shared().ssm_checkpoint_stride;
    const saved_max = runtime_state.shared().ssm_checkpoint_max;
    defer {
        runtime_state.shared().ssm_checkpoint_stride = saved_stride;
        runtime_state.shared().ssm_checkpoint_max = saved_max;
    }
    runtime_state.shared().ssm_checkpoint_stride = 256;
    runtime_state.shared().ssm_checkpoint_max = 16;

    // 1. Mistral 5 (checkpointsRequired + lean_points + distinct entryCheckpointMax).
    {
        var cfg: model_mod.ModelConfig = .{
            .model_type = "mistral5",
            .max_concurrent = 2,
        };
        cfg.prefix_cache.stamped = true;
        var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("m5-live-pc", "/tmp/m5-live-pc", 1);
        entry.state = .ready;
        entry.config = &cfg;
        defer {
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.config = null;
        }

        // Disabled checkpoint stride refuses live RAM prefix cache on checkpoint-required archs.
        runtime_state.shared().ssm_checkpoint_stride = 0;
        const r_no_cp = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 0), r_no_cp.applied);
        try testing.expect(entry.prefix_cache == null);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);

        // Live-enabling 0 -> 2 GiB initializes stride, checkpoint max, entry cap, and lean_points.
        runtime_state.shared().ssm_checkpoint_stride = 256;
        const r_on = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_on.applied);
        try testing.expect(entry.prefix_cache != null);
        try testing.expectEqual(@as(u32, 256), entry.ssm_checkpoint_stride);
        try testing.expectEqual(prefix_arch.checkpointMax(&cfg, 16), entry.ssm_checkpoint_max);
        try testing.expectEqual(prefix_arch.entryCheckpointMax(&cfg, 16), entry.prefix_cache.?.ssm_checkpoint_max);
        try testing.expect(entry.prefix_cache.?.lean_points != null);

        // Disabling RAM back to 0 with no disk tier clears ssm_checkpoint_stride so no stale capture runs.
        const r_off = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_off.applied);
        try testing.expect(!entry.prefix_cache.?.ram_enabled);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);

        // Re-enabling RAM restores stride and keeps lean_points / entryCheckpointMax synced.
        const r_re = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_re.applied);
        try testing.expect(entry.prefix_cache.?.ram_enabled);
        try testing.expectEqual(@as(u32, 256), entry.ssm_checkpoint_stride);
        try testing.expectEqual(prefix_arch.entryCheckpointMax(&cfg, 16), entry.prefix_cache.?.ssm_checkpoint_max);
        try testing.expect(entry.prefix_cache.?.lean_points != null);

        // With disk attached, disabling RAM keeps ssm_checkpoint_stride active; detaching disk clears it.
        var fake_disk: kv_disk_cache.DiskTier = undefined;
        fake_disk.ssd_first = false;
        fake_disk.kvp_required = false;
        fake_disk.kvp_pins = .{};
        fake_disk.writer = null;
        entry.prefix_cache.?.disk = fake_disk;
        errdefer entry.prefix_cache.?.disk = null;
        const r_ram_off_disk_on = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_ram_off_disk_on.applied);
        try testing.expectEqual(@as(u32, 256), entry.ssm_checkpoint_stride);
        entry.prefix_cache.?.ssd_first = false;
        const r_disk_off = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_disk_gb", .value = .{ .integer = 0 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_disk_off.applied);
        try testing.expect(r_disk_off.detached_disk != null);
        try testing.expect(entry.prefix_cache.?.disk == null);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);
    }

    // 2. Hybrid SSM model (`full_attention_interval > 0`) live-enables when checkpoints are enabled and clears on disable.
    {
        var cfg: model_mod.ModelConfig = .{
            .model_type = "qwen4_exp",
            .full_attention_interval = 4,
            .max_concurrent = 2,
        };
        cfg.prefix_cache.stamped = true;
        var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("ssm-live-pc", "/tmp/ssm-live-pc", 1);
        entry.state = .ready;
        entry.config = &cfg;
        defer {
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.config = null;
        }

        const r_on = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_on.applied);
        try testing.expect(entry.prefix_cache != null);
        try testing.expectEqual(@as(u32, 256), entry.ssm_checkpoint_stride);
        try testing.expectEqual(prefix_arch.checkpointMax(&cfg, 16), entry.ssm_checkpoint_max);
        try testing.expectEqual(prefix_arch.entryCheckpointMax(&cfg, 16), entry.prefix_cache.?.ssm_checkpoint_max);

        const r_off = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 0 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 1), r_off.applied);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);
    }

    // 3. Sealed Cooler static_ledger qwen4_exp model refuses live tier changes that raise sealed RequestTerms.
    if (comptime @hasField(@import("arch/meta.zig").Tag, "qwen4")) {
        var cfg: model_mod.ModelConfig = .{
            .model_type = "qwen4_exp",
            .hidden_size = 2560,
            .num_hidden_layers = 48,
            .full_attention_interval = 4,
            .num_attention_heads = 24,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 32,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .max_concurrent = 2,
            .static_prefill_chunk = 2048,
        };
        cfg.prefix_cache.stamped = true;
        cfg.prefix_cache.plan.ram = .{ .enabled = false, .bytes = 0, .source = .model_key };
        cfg.prefix_cache.setDiskAsk(.{ .mode = .off, .bytes = 0, .source = .model_key });
        const cur_terms = bills_ledger.ledgerTermsAt(&cfg, bills_policy.defaultKvBits(&cfg), cfg.static_prefill_chunk).?;
        var ledger: @import("billing/ledger.zig").Ledger = .{};
        ledger.terms = cur_terms;
        cfg.static_ledger = &ledger;
        defer cfg.static_ledger = null;

        var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("q4-ledger-pc", "/tmp/q4-ledger-pc", 1);
        entry.state = .ready;
        entry.config = &cfg;
        defer {
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.config = null;
        }

        // 0 -> 2 GiB raises `points` (GDN checkpoints) past sealed `cur_terms.points == 0` -> refused.
        const r_refused = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 0), r_refused.applied);
        try testing.expect(entry.prefix_cache == null);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);

        // Existing HotPrefixCache with ram_enabled=false (`was_off` branch) is also refused.
        entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 0, 0);
        entry.prefix_cache.?.ram_enabled = false;
        const r_was_off = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 0), r_was_off.applied);
        try testing.expect(!entry.prefix_cache.?.ram_enabled);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);
    }

    // 4. Sealed Cooler static_ledger dsv41 model refuses live 0 -> >0 RAM enable (per_token 1x -> 5x).
    if (comptime @hasField(@import("arch/meta.zig").Tag, "dsv41")) {
        var cfg: model_mod.ModelConfig = .{
            .model_type = "deepseek_v41",
            .max_concurrent = 2,
            .static_prefill_chunk = 2048,
        };
        try arch_config.populateReleaseOwn(&cfg, "dsv41");
        cfg.prefix_cache.stamped = true;
        cfg.prefix_cache.plan.ram = .{ .enabled = false, .bytes = 0, .source = .model_key };
        cfg.prefix_cache.setDiskAsk(.{ .mode = .off, .bytes = 0, .source = .model_key });
        const cur_terms = bills_ledger.ledgerTermsAt(&cfg, bills_policy.defaultKvBits(&cfg), cfg.static_prefill_chunk).?;
        var ledger: @import("billing/ledger.zig").Ledger = .{};
        ledger.terms = cur_terms;
        cfg.static_ledger = &ledger;
        defer cfg.static_ledger = null;

        var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
        defer reg.deinit();
        const entry = try reg.registerStub("dsv41-ledger-pc", "/tmp/dsv41-ledger-pc", 1);
        entry.state = .ready;
        entry.config = &cfg;
        defer {
            if (entry.prefix_cache) |*hc| hc.deinit();
            entry.prefix_cache = null;
            entry.config = null;
        }

        const r_refused = applyModelEditsOnEntry(a, entry, &.{.{ .key = "prefix_cache_mem_gb", .value = .{ .integer = 2 } }}, &empty_locks);
        try testing.expectEqual(@as(usize, 0), r_refused.applied);
        try testing.expect(entry.prefix_cache == null);
        try testing.expectEqual(@as(u32, 0), entry.ssm_checkpoint_stride);
    }
}

test "settings api: Hugging Face cache snapshot settings persist across revisions through save and render" {
    const a = testing.allocator;
    const io = testing.io;
    const saved = SavedGlobals.take();
    defer saved.restore();
    model_settings.shared().launch_locks = .{};

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buf, "{s}/model-settings.json", .{dir});

    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const rev1 = "/hub/models--org--pack/snapshots/rev1";
    const rev2 = "/hub/models--org--pack/snapshots/rev2";
    const fit: model_settings.Fit = .{ .arch = "qwen4_exp", .streams_experts = false, .has_vision = false };
    const view: ServerView = .{ .default_models_dir = "/models", .boot_roots = &.{}, .ask_bytes = 20 << 30 };

    var host: TestHost = .{ .io = io, .path = path };
    try testing.expect(try save(&host, arena, io, path, parseRequest(arena, "{\"model\":\"org/pack\",\"set\":{\"ctx_size\":8192}}").ok, rev1, fit) == .saved);

    // Render for a newer snapshot revision reads the repo-id section saved under rev1.
    {
        var file = model_settings.load(a, io, path);
        defer file.deinit();
        const rows = [_]ModelRow{.{ .id = "org/pack", .path = rev2, .state = "unloaded", .bytes = 100, .fit = fit, .from_hf_cache = true }};
        const body = try render(a, path, &file, &rows, &model_settings.shared().launch_locks, view);
        defer a.free(body);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const ctx = parsed.value.object.get("models").?.array.items[0].object.get("settings").?.object.get("ctx_size").?.object;
        try testing.expectEqual(@as(i64, 8192), ctx.get("file").?.integer);
        try testing.expectEqualStrings("file", ctx.get("source").?.string);
    }

    // Saving on rev2 updates the repo-id section in place and clearing removes it cleanly.
    try testing.expect(try save(&host, arena, io, path, parseRequest(arena, "{\"model\":\"org/pack\",\"set\":{\"mtp\":false}}").ok, rev2, fit) == .saved);
    {
        var file = model_settings.load(a, io, path);
        defer file.deinit();
        try testing.expectEqual(@as(usize, 1), file.parsed.?.value.object.count());
        try testing.expectEqual(@as(?u32, 8192), file.lookup(rev2).ctx_size);
        try testing.expectEqual(@as(?bool, false), file.lookup(rev2).mtp);
    }
    try testing.expect(try save(&host, arena, io, path, parseRequest(arena, "{\"model\":\"org/pack\",\"set\":{\"ctx_size\":null,\"mtp\":null}}").ok, rev2, fit) == .saved);
    var cleared = model_settings.load(a, io, path);
    defer cleared.deinit();
    try testing.expectEqual(@as(usize, 0), cleared.parsed.?.value.object.count());
}

test "settings api: live prefix_cache_disk_gb=0 refuses to detach kvp_required or pinned disk tier" {
    const a = testing.allocator;
    const empty_locks: model_settings.LaunchLocks = .{};
    var cfg: model_mod.ModelConfig = .{
        .model_type = "dsv41",
        .max_concurrent = 2,
    };
    cfg.prefix_cache.stamped = true;
    cfg.prefix_cache.setDiskAsk(.{ .mode = .cap, .bytes = 2 << 30, .source = .model_key });

    var reg = try model_registry_mod.ModelRegistry.init(a, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("kvp-live-detach", "/tmp/kvp-live-detach", 1);
    entry.state = .ready;
    entry.config = &cfg;
    entry.prefix_cache = prefix_cache_mod.HotPrefixCache.initWithMem(a, 0, 0);
    defer {
        if (entry.prefix_cache) |*hc| {
            hc.disk = null;
            hc.deinit();
        }
        entry.prefix_cache = null;
        entry.config = null;
    }

    var fake_disk_kvp: kv_disk_cache.DiskTier = undefined;
    fake_disk_kvp.ssd_first = false;
    fake_disk_kvp.kvp_required = true;
    fake_disk_kvp.kvp_pins = .{};
    fake_disk_kvp.writer = null;
    entry.prefix_cache.?.ssd_first = false;
    entry.prefix_cache.?.ram_enabled = false;
    entry.prefix_cache.?.disk = fake_disk_kvp;

    const r = applyModelEditsOnEntry(
        a,
        entry,
        &.{.{ .key = "prefix_cache_disk_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
    );
    try testing.expectEqual(@as(usize, 0), r.applied);
    try testing.expect(r.detached_disk == null);
    try testing.expect(entry.prefix_cache.?.disk != null);

    // Also refuse when kvp_required is false but a kvp entry is actively pinned.
    entry.prefix_cache.?.disk.?.kvp_required = false;
    try entry.prefix_cache.?.disk.?.kvp_pins.pin(42);
    const r_pinned = applyModelEditsOnEntry(
        a,
        entry,
        &.{.{ .key = "prefix_cache_disk_gb", .value = .{ .integer = 0 } }},
        &empty_locks,
    );
    try testing.expectEqual(@as(usize, 0), r_pinned.applied);
    try testing.expect(r_pinned.detached_disk == null);
    try testing.expect(entry.prefix_cache.?.disk != null);
}

test "settings api: ssd_prefetch accepts auto and 0..100, rejects floats/out-of-range, and renders loaded_with and defaults cleanly" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const path = try std.fmt.allocPrint(a, "{s}/model-settings.json", .{dir});
    defer a.free(path);

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();

    // Valid POSTs: "auto", 0, 65, 100.
    const auto_plan = parseRequest(ar, "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":\"auto\"}}").ok;
    try testing.expectEqualStrings("auto", auto_plan.model_edits[0].value.?.string);
    try model_settings.writeEdits(a, io, path, "/pack", auto_plan.model_edits);
    var file = model_settings.load(a, io, path);
    defer file.deinit();
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .auto), file.lookup("/pack").ssd_prefetch);
    try testing.expectEqualStrings("auto", overrideValue(file.lookup("/pack"), "ssd_prefetch").?.string);

    const zero_plan = parseRequest(ar, "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":0}}").ok;
    try testing.expectEqual(@as(i64, 0), zero_plan.model_edits[0].value.?.integer);

    // Invalid POSTs: float 6.5, negative -1, >100, numeric string "40", wrong case "AUTO", empty string, bool.
    for ([_][]const u8{
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":6.5}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":-1}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":101}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":\"40\"}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":\"AUTO\"}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":\"\"}}",
        "{\"model\":\"pack\",\"set\":{\"ssd_prefetch\":true}}",
    }) |bad_body| {
        const rej = parseRequest(ar, bad_body).rejected;
        try testing.expectEqual(@as(u16, 400), rej.status);
        try testing.expectEqualStrings("invalid_setting", rej.err_type);
    }
    var exp_buf: [160]u8 = undefined;
    try testing.expectEqualStrings("auto, or a whole number from 0 to 100", model_settings.expectedText(&exp_buf, model_settings.findKey(&model_settings.model_keys, "ssd_prefetch").?));

    // GET /v1/settings renders spec with choices=["auto"], allow_int=true, min=0, max=100,
    // and emits file="auto", loaded_with="auto", defaults=0 cleanly.
    const rows = [_]ModelRow{.{
        .id = "pack",
        .path = "/pack",
        .state = "ready",
        .bytes = 10,
        .fit = .{ .arch = "a", .streams_experts = true, .has_vision = false, .prefetch = true, .stq_experts = true },
        .loaded = .{ .ssd_prefetch = .auto },
        .defaults = .{ .ssd_prefetch = .{ .pct = 0 } },
    }};
    const body = try render(a, path, &file, &rows, &.{}, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0 });
    defer a.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();

    var found_spec = false;
    for (parsed.value.object.get("model_keys").?.array.items) |item| {
        const obj = item.object;
        if (!std.mem.eql(u8, obj.get("name").?.string, "ssd_prefetch")) continue;
        found_spec = true;
        try testing.expectEqualStrings("choice", obj.get("type").?.string);
        try testing.expectEqual(@as(usize, 1), obj.get("choices").?.array.items.len);
        try testing.expectEqualStrings("auto", obj.get("choices").?.array.items[0].string);
        try testing.expect(obj.get("allow_int").?.bool);
        try testing.expectEqual(@as(f64, 0), switch (obj.get("min").?) {
            .integer => |i| @as(f64, @floatFromInt(i)),
            .float => |f| f,
            else => unreachable,
        });
        try testing.expectEqual(@as(f64, 100), switch (obj.get("max").?) {
            .integer => |i| @as(f64, @floatFromInt(i)),
            .float => |f| f,
            else => unreachable,
        });
    }
    try testing.expect(found_spec);

    const m = parsed.value.object.get("models").?.array.items[0].object;
    try testing.expectEqualStrings("auto", m.get("settings").?.object.get("ssd_prefetch").?.object.get("file").?.string);
    try testing.expectEqualStrings("auto", m.get("loaded_with").?.object.get("ssd_prefetch").?.string);
    try testing.expectEqual(@as(i64, 0), m.get("defaults").?.object.get("ssd_prefetch").?.integer);
}

test "settings api: engram_cache_rows limits expose 256K and 512K with exact byte counts when min_rows is 256K" {
    const a = testing.allocator;
    var file = try model_settings.parse(a, "{}");
    defer file.deinit();
    const store = @import("engram_store_types.zig");
    const geo: store.CacheGeometry = .{
        .rows = .{ 164_741_344, 164_741_344, 164_741_344, 164_741_344 },
        .width = 98,
        .min_rows = 256 << 10,
        .max_rows = 8 << 20,
        .auto_rows = 1 << 20,
    };
    const rows = [_]ModelRow{.{
        .id = "engram-model",
        .path = "/m/engram",
        .state = "unloaded",
        .bytes = 10,
        .fit = .{
            .arch = "a",
            .streams_experts = true,
            .has_vision = true,
            .has_engram = true,
            .has_engram_scales = false,
            .engram_geometry = geo,
        },
    }};
    const body = try render(a, "/h/s.json", &file, &rows, &.{}, .{ .default_models_dir = "/h", .boot_roots = &.{}, .ask_bytes = 0 });
    defer a.free(body);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const lim = parsed.value.object.get("models").?.array.items[0].object.get("limits").?.object.get("engram_cache_rows").?.object;
    const choices = lim.get("choices").?.array.items;
    const want = [_][]const u8{ "off", "256K", "512K", "1M", "2M", "4M", "8M" };
    try testing.expectEqual(want.len, choices.len);
    for (want, choices) |w, got| try testing.expectEqualStrings(w, got.string);
    const bytes = lim.get("bytes").?.object;
    try testing.expectEqual(@as(i64, @intCast(geo.bytes(256 << 10, true))), bytes.get("256K").?.integer);
    try testing.expectEqual(@as(i64, @intCast(geo.bytes(512 << 10, true))), bytes.get("512K").?.integer);
    try testing.expectEqual(@as(i64, @intCast(geo.bytes(1 << 20, true))), bytes.get("1M").?.integer);
}

test "settings api: ssd_prefetch live hot-swap matrix preserves probed max_bps, stops prefetcher on 0/null, and guards locks/busy" {
    const a = testing.allocator;
    const io = testing.io;
    const dsv_tag = @import("arch/meta.zig").ofModelType("deepseek_v41") orelse return;
    const expert_stream = @import("expert_stream_types.zig");
    const Credit = expert_stream.PrefetchCredit;

    var reg = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("dsv", "/tmp/dsv", 1);

    var eng: expert_stream.Engine = .{
        .allocator = a,
        .geometry = .{ .layers = 4, .experts = 8, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .slots_per_layer = 4, .cache_bytes = 0, .expert_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = .{ .allocator = a, .geometry = .{ .layers = 4, .experts = 8, .hidden = 64, .intermediate = 64 }, .files = &.{}, .spans = &.{} },
        .layers = &.{},
        .s = .{ .ctx = null },
        .forward_clock = undefined,
    };
    try eng.attachTestFillPool();
    defer eng.destroyTestFillPool();
    defer eng.stopPrefetcher();

    var cfg: model_mod.ModelConfig = .{
        .model_type = "deepseek_v41",
        .expert_layout = .trellis_k4,
    };
    var xfm: trunk_mod.Trunk = undefined;
    xfm.arch = dsv_tag;
    xfm.config = cfg;
    xfm.expert_stream = &eng;
    entry.state = .ready;
    entry.config = &cfg;
    entry.handle = arch_handle.handleOf(&xfm);
    defer {
        entry.handle = null;
        entry.config = null;
    }

    const empty_locks: model_settings.LaunchLocks = .{};

    // 1. Loaded with 0 (prefetcher == null): 0 -> auto and 0 -> 40 require reload; 0 -> 0 and 0 -> null apply live.
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .string = "auto" } }}, &empty_locks).applied);
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 40 } }}, &empty_locks).applied);
    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 0 } }}, &empty_locks).applied);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 0 }), cfg.overrides.ssd_prefetch);
    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = null }}, &empty_locks).applied);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, null), cfg.overrides.ssd_prefetch);

    // 2. Start a real prefetcher at 40% of 4 GB/s: 40 -> auto hot-swaps credit live without re-probing.
    try eng.startPrefetch(Credit.init(40, 4e9, 4));
    cfg.overrides.ssd_prefetch = .{ .pct = 40 };
    xfm.config.overrides.ssd_prefetch = .{ .pct = 40 };

    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .string = "auto" } }}, &empty_locks).applied);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .auto), cfg.overrides.ssd_prefetch);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .auto), xfm.config.overrides.ssd_prefetch);
    const credit_auto = eng.prefetchCredit() orelse return error.TestUnexpectedResult;
    try testing.expect(credit_auto.auto);
    try testing.expectEqual(@as(f64, @floatFromInt(@import("prefetch_plan.zig").auto_start_pct)), credit_auto.pct);
    try testing.expectEqual(@as(f64, 4e9), credit_auto.max_bps);
    try testing.expectEqual(@as(u32, 9), credit_auto.cooldown);

    // 3. auto -> 55 hot-swaps back to fixed credit while keeping probed max_bps.
    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 55 } }}, &empty_locks).applied);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 55 }), cfg.overrides.ssd_prefetch);
    const credit_55 = eng.prefetchCredit() orelse return error.TestUnexpectedResult;
    try testing.expect(!credit_55.auto);
    try testing.expectEqual(@as(f64, 55), credit_55.pct);
    try testing.expectEqual(@as(f64, 4e9), credit_55.max_bps);

    // 4. Launch lock, CLI flag (`cfg.ssd_prefetch != null`), and busy entry (`refcount > 0`) all block live mutation.
    var locked: model_settings.LaunchLocks = .{};
    locked.modelMut("ssd_prefetch").pin("auto", .{});
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 0 } }}, &locked).applied);
    cfg.ssd_prefetch = .auto;
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 0 } }}, &empty_locks).applied);
    cfg.ssd_prefetch = null;
    entry.refcount.store(1, .release);
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 0 } }}, &empty_locks).applied);
    entry.refcount.store(0, .release);
    try testing.expect(eng.prefetcher != null);

    // 5. 55 -> 0 stops the prefetcher live; subsequent 0 -> auto requires reload.
    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .integer = 0 } }}, &empty_locks).applied);
    try testing.expect(eng.prefetcher == null);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 0 }), cfg.overrides.ssd_prefetch);
    try testing.expectEqual(@as(usize, 0), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = .{ .string = "auto" } }}, &empty_locks).applied);

    // 6. auto -> null (clear override back to default 0) also stops the prefetcher live.
    try eng.startPrefetch(Credit.initAuto(65, 4e9, 4));
    cfg.overrides.ssd_prefetch = .auto;
    try testing.expectEqual(@as(usize, 1), applyModelEditsOnEntry(a, entry, &.{.{ .key = "ssd_prefetch", .value = null }}, &empty_locks).applied);
    try testing.expect(eng.prefetcher == null);
    try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, null), cfg.overrides.ssd_prefetch);
}

test "settings api: Live save hot-swaps ssd_prefetch auto -> 50 -> 0 via postAdmin and updates loaded_with" {
    const a = testing.allocator;
    const io = testing.io;
    const meta_mod = @import("arch/meta.zig");
    const tag = meta_mod.ofModelType("hy_v4_flash") orelse meta_mod.ofModelType("deepseek_v41") orelse return;
    const model_type: []const u8 = if (meta_mod.ofModelType("hy_v4_flash") != null) "hy_v4_flash" else "deepseek_v41";
    const expert_stream = @import("expert_stream_types.zig");
    const Credit = expert_stream.PrefetchCredit;

    comptime std.debug.assert(@hasDecl(Live, "applyModelEdits"));

    const saved_locks = model_settings.shared().launch_locks;
    defer model_settings.shared().launch_locks = saved_locks;
    model_settings.shared().launch_locks = .{};

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const settings_path = try savedFile(&tmp, &pbuf, "{\"\\/tmp\\/hy4\": {\"ssd_prefetch\": \"auto\"}}");

    var sch = scheduler.Scheduler.initForTest(io, a);
    sch.registry = try model_registry_mod.ModelRegistry.init(a, io, null, 2, 0, null);
    defer {
        sch.registry.deinit();
        sch.admin.deinit(a);
    }

    const entry = try sch.registry.registerStub("hy4", "/tmp/hy4", 1);
    var eng: expert_stream.Engine = .{
        .allocator = a,
        .geometry = .{ .layers = 4, .experts = 8, .hidden = 64, .intermediate = 64 },
        .plan = .{ .resident = false, .slots_per_layer = 4, .cache_bytes = 0, .expert_bytes = 0, .workspace_bytes = 0, .bounce_bytes = 0, .layer_bytes = 0, .prefill_peak_bytes = 0 },
        .store = .{ .allocator = a, .geometry = .{ .layers = 4, .experts = 8, .hidden = 64, .intermediate = 64 }, .files = &.{}, .spans = &.{} },
        .layers = &.{},
        .s = .{ .ctx = null },
        .forward_clock = undefined,
    };
    try eng.attachTestFillPool();
    defer eng.destroyTestFillPool();
    defer eng.stopPrefetcher();
    try eng.startPrefetch(Credit.initAuto(65, 11.5e9, 4));

    var cfg: model_mod.ModelConfig = .{
        .model_type = model_type,
        .expert_layout = .trellis_k4,
        .expert_streaming = true,
        .overrides = .{ .ssd_prefetch = .auto },
    };
    var xfm: trunk_mod.Trunk = undefined;
    xfm.arch = tag;
    xfm.config = cfg;
    xfm.expert_stream = &eng;
    entry.state = .ready;
    entry.config = &cfg;
    entry.handle = arch_handle.handleOf(&xfm);
    defer {
        entry.handle = null;
        entry.config = null;
    }

    const AdminWorker = struct {
        fn noopLoad(_: *anyopaque, _: *scheduler.LoadRequest) bool {
            return false;
        }
        fn noopUnload(_: *anyopaque, _: *scheduler.UnloadRequest) void {}
        fn runClear(ctx: *anyopaque, req: *@import("prefix_cache_ops_types.zig").ClearRequest) void {
            const s: *scheduler.Scheduler = @ptrCast(@alignCast(ctx));
            const wio = s.localIo();
            req.done_mu.lockUncancelable(wio);
            defer req.done_mu.unlock(wio);
            if (req.action == .set_cap and req.entry.state == .ready) {
                req.outcome = .cleared;
                req.entry.disk_stats.publish(.{ .namespace = 1, .budget = req.cap_bytes, .used = 0 });
            }
            req.done = true;
            req.done_cond.broadcast(wio);
        }

        fn run(s: *scheduler.Scheduler) void {
            const wio = s.localIo();
            while (true) {
                var cmd: ?scheduler.AdminCmd = null;
                {
                    s.queue_mu.lockUncancelable(wio);
                    defer s.queue_mu.unlock(wio);
                    while (s.admin.len() == 0 and !s.shutdown.load(.acquire)) {
                        s.queue_cond.waitUncancelable(wio, &s.queue_mu);
                    }
                    if (s.admin.len() > 0) {
                        cmd = s.admin.popSettledLocked(true);
                    } else if (s.shutdown.load(.acquire)) {
                        return;
                    }
                }
                if (cmd) |c| {
                    _ = scheduler.AdminQueue.runCommand(c, .{
                        .ctx = s,
                        .run_load = noopLoad,
                        .run_unload = noopUnload,
                        .run_clear = runClear,
                    });
                }
            }
        }
    };

    const worker = try std.Thread.spawn(.{}, AdminWorker.run, .{&sch});
    defer {
        sch.queue_mu.lockUncancelable(io);
        sch.shutdown.store(true, .release);
        sch.queue_cond.broadcast(io);
        sch.queue_mu.unlock(io);
        worker.join();
    }

    const fit = arch_flags.settingsFit(&cfg);
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. POST {"model": "hy4", "set": {"ssd_prefetch": "auto"}}
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"ssd_prefetch\":\"auto\"}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expectEqual(@as(usize, 1), live.model_apply.applied_count);
        try testing.expectEqualStrings("applied to the running model", modelApplyMessage(true, live.model_apply, plan.model_edits.len));
        try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .auto), loadedWith(entry.config.?).ssd_prefetch);
        const credit = eng.prefetchCredit() orelse return error.TestUnexpectedResult;
        try testing.expect(credit.auto);
        try testing.expectEqual(@as(f64, 11.5e9), credit.max_bps);
    }

    // 2. POST {"model": "hy4", "set": {"ssd_prefetch": 50}}
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"ssd_prefetch\":50}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expectEqual(@as(usize, 1), live.model_apply.applied_count);
        try testing.expectEqualStrings("applied to the running model", modelApplyMessage(true, live.model_apply, plan.model_edits.len));
        try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 50 }), loadedWith(entry.config.?).ssd_prefetch);
        const credit = eng.prefetchCredit() orelse return error.TestUnexpectedResult;
        try testing.expect(!credit.auto);
        try testing.expectEqual(@as(f64, 50), credit.pct);
        try testing.expectEqual(@as(f64, 11.5e9), credit.max_bps);
    }

    // 3. POST {"model": "hy4", "set": {"ssd_prefetch": 0}}
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"ssd_prefetch\":0}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expectEqual(@as(usize, 1), live.model_apply.applied_count);
        try testing.expectEqualStrings("applied to the running model", modelApplyMessage(true, live.model_apply, plan.model_edits.len));
        try testing.expectEqual(@as(?model_settings.SsdPrefetchMode, .{ .pct = 0 }), loadedWith(entry.config.?).ssd_prefetch);
        try testing.expect(eng.prefetcher == null);
    }

    // 4. POST {"model": "hy4", "set": {"prefix_cache_disk_gb": 20}} via Live -> applyModelEditsLive step 1
    entry.disk_stats.publish(.{ .namespace = 1, .budget = 10 << 30, .used = 0 });
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"prefix_cache_disk_gb\":20}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expect(live.model_apply.disk_resized);
        try testing.expectEqual(@as(usize, 1), live.model_apply.applied_count);
        try testing.expectEqualStrings("applied to the running tier", modelApplyMessage(true, live.model_apply, plan.model_edits.len));
        try testing.expectEqual(@as(?u32, 20), loadedWith(entry.config.?).prefix_cache_disk_gb);
        try testing.expectEqual(@as(u64, 20 << 30), entry.disk_stats.snapshot().budget);
    }

    // 5. Combined edit hits both step 1 (disk resize) and step 2 (ReconfigWork) in one Live save
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"prefix_cache_disk_gb\":24,\"temperature\":0.4}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expect(live.model_apply.disk_resized);
        try testing.expectEqual(@as(usize, 2), live.model_apply.applied_count);
        try testing.expectEqualStrings("applied to the running model", modelApplyMessage(true, live.model_apply, plan.model_edits.len));
        try testing.expectEqual(@as(?u32, 24), loadedWith(entry.config.?).prefix_cache_disk_gb);
        try testing.expectEqual(@as(?f64, 0.4), loadedWith(entry.config.?).temperature);
        try testing.expectEqual(@as(u64, 24 << 30), entry.disk_stats.snapshot().budget);
    }

    // 6. Live `prefix_cache_disk_gb: 0` on a declined tier clears decline synchronously without
    //    leaving a stale `rearm.forced = true`, while a subsequent positive cap still wakes rearm.
    entry.disk_stats.publish(.{});
    entry.config.?.prefix_cache.setModelDiskGb(500);
    entry.config.?.prefix_cache.setDiskAsk(.{ .mode = .cap, .bytes = 500 << 30, .source = .model_key });
    entry.config.?.prefix_cache.setDiskDeclined(true);
    sch.tiers_declined.store(1, .release);
    sch.rearm.forced.store(false, .release);
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"prefix_cache_disk_gb\":0}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expect(live.model_apply.disk_settled);
        try testing.expect(!entry.config.?.prefix_cache.diskDeclined());
        try testing.expectEqual(@as(u32, 0), sch.tiers_declined.load(.acquire));
        try testing.expect(!sch.rearm.forced.load(.acquire));
    }
    entry.config.?.prefix_cache.setModelDiskGb(null);
    entry.config.?.prefix_cache.setDiskAsk(.{ .mode = .auto, .bytes = disk_placement.DEFAULT_DISK_CAP, .source = .default });
    entry.config.?.prefix_cache.setDiskDeclined(true);
    {
        const plan = switch (parseRequest(arena, "{\"model\":\"hy4\",\"set\":{\"prefix_cache_disk_gb\":4}}")) {
            .ok => |p| p,
            .rejected => return error.TestUnexpectedResult,
        };
        var live: Live = .{ .sch = &sch, .io = io, .path = settings_path, .model = entry };
        const saved = try save(&live, arena, io, settings_path, plan, entry.path, fit);
        try testing.expect(saved == .saved);
        try testing.expect(!live.model_apply.disk_settled);
        try testing.expectEqual(@as(?u32, 4), entry.config.?.prefix_cache.modelDiskGbOr(entry.config.?.overrides.prefix_cache_disk_gb));
        try testing.expect(sch.rearm.forced.load(.acquire));
    }
}
