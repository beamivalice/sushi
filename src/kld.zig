const std = @import("std");
const io_util = @import("io_util.zig");
const mlx = @import("tensor.zig");
const gpu_mem = @import("gpu_mem.zig");
const log = @import("log.zig");
const model_mod = @import("model.zig");
const model_parse = @import("model_parse.zig");
const chat_mod = @import("text_chat.zig").chat;
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const model_handle = @import("model_handle.zig");
const trunk = @import("trunk.zig");
const expert_plan = @import("expert_plan_types.zig");
const split = @import("unit_split.zig");
const trunk_kld_abi = @import("trunk_kld_abi.zig");
const mlb_kld_call = @import("mlb_kld_call.zig");
const checkpoint_catalog = @import("checkpoint_catalog.zig");
const model_settings_mod = @import("model_settings.zig");
const arch_flags = @import("arch/flags.zig");
const prefix_arch = @import("arch/prefix.zig");
const server_state = @import("runtime_state.zig");
const hidden_capture = @import("hidden_capture.zig");
const fp8_block = @import("fp8_block.zig");
const offline = @import("arch/offline.zig");
const arch_config = @import("arch/config.zig");
const cooler_side = @import("cooler_side.zig");
const fixture_mod = @import("kld_fixture.zig");
const cli_error = @import("cli_error.zig");
const loop_spec = @import("loop_spec.zig");
const wired_pin = @import("wired_pin.zig");
const expectError = @import("test_expect.zig").expectError;
const kld_types = @import("kld_types.zig");
const testing = std.testing;

fn kldMlbBackend() type {
    const root = @import("module_root");
    return if (@hasDecl(root, "kld_mlb_backend")) root.kld_mlb_backend else root.model_load_billing_backend;
}

pub const Command = kld_types.Command;
pub const Options = kld_types.Options;
pub const Loaded = kld_types.Loaded;
pub const Out = kld_types.Out;

pub const ArgError = error{
    MissingSubcommand,
    UnknownSubcommand,
    UnknownFlag,
    MissingFlagValue,
    BadFlagValue,
    /// A `--loop [<dir|off>]`, `--no-loop`, `--loop-depth`, `--loopcd-omega`, `--loopcd-ref` or `--loop-exit-cos` value
    /// `loop_spec.parseOption` refuses (`sushi serve` prints the same words and exits 1).
    BadLoopValue,
    MissingModel,
    MissingPrompts,
    MissingOut,
    MissingFixture,
    ConflictingFlags,
    ConflictingBudgetFlags,
    WeightBudgetExceedsMemoryBudget,
    TeacherMustBeLossless,
    LayerMajorFlagWithoutLayerMajor,
};

const ValueFlag = enum {
    model,
    prompts,
    out,
    fixture,
    json,
    label,
    tokens,
    top_k,
    limit,
    ctx_size,
    kv_quant,
    qwen_gdn,
    drop_expert,
    memory_budget_gb,
    weight_budget_gb,
    ssd_budget_gb,
    ssd_prefetch,
    engram_cache_rows,
    engram_resident_scales,
    expert_pick_tolerance,
    expert_cache_bias,
    wired,
    wired_margin_gib,
    batch_windows,
    imatrix_windows,
    pause_file,
    loop_sweep,
    lora,
};

const value_flags = [_]struct { []const u8, ValueFlag }{
    .{ "--model", .model },
    .{ "--prompts", .prompts },
    .{ "--out", .out },
    .{ "--fixture", .fixture },
    .{ "--json", .json },
    .{ "--label", .label },
    .{ "--tokens", .tokens },
    .{ "--top-k", .top_k },
    .{ "--limit", .limit },
    .{ "--max-windows", .limit },
    .{ "--ctx-size", .ctx_size },
    .{ "--kv-quant", .kv_quant },
    .{ "--qwen-gdn", .qwen_gdn },
    .{ "--drop-expert", .drop_expert },
    .{ "--memory-budget-gb", .memory_budget_gb },
    .{ "--weight-budget-gb", .weight_budget_gb },
    .{ "--ssd-budget-gb", .ssd_budget_gb },
    .{ "--engram-cache-rows", .engram_cache_rows },
    .{ "--engram-resident-scales", .engram_resident_scales },
    .{ "--ssd-prefetch", .ssd_prefetch },
    .{ "--expert-pick-tolerance", .expert_pick_tolerance },
    .{ "--expert-cache-bias", .expert_cache_bias },
    .{ "--wired", .wired },
    .{ "--wired-margin-gib", .wired_margin_gib },
    .{ "--batch-windows", .batch_windows },
    .{ "--imatrix-windows", .imatrix_windows },
    .{ "--pause-file", .pause_file },
    .{ "--loop-sweep", .loop_sweep },
    .{ "--lora", .lora },
};

fn valueFlag(name: []const u8) ?ValueFlag {
    for (value_flags) |row| if (std.mem.eql(u8, name, row[0])) return row[1];
    return null;
}

pub fn parseArgs(args: []const []const u8) ArgError!Options {
    if (args.len == 0) return error.MissingSubcommand;
    var o = Options{};
    if (std.mem.eql(u8, args[0], "capture")) {
        o.command = .capture;
    } else if (std.mem.eql(u8, args[0], "compare")) {
        o.command = .compare;
    } else if (std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) {
        o.help = true;
        return o;
    } else {
        return error.UnknownSubcommand;
    }

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            o.help = true;
            return o;
        } else if (std.mem.eql(u8, a, "--no-template")) {
            o.no_template = true;
        } else if (std.mem.eql(u8, a, "--no-mtp")) {
            if (o.mtp == true) return error.ConflictingFlags;
            o.mtp = false;
        } else if (std.mem.eql(u8, a, "--mtp")) {
            if (o.mtp == false) return error.ConflictingFlags;
            o.mtp = true;
        } else if (std.mem.eql(u8, a, "--layer-major")) {
            o.layer_major = true;
        } else if (std.mem.eql(u8, a, "--no-head-rows")) {
            o.no_head_rows = true;
        } else if (std.mem.eql(u8, a, "--think")) {
            // A plain switch: `--no-think` is the way back off, matching `--mtp` / `--no-mtp` below.
            o.think = true;
        } else if (std.mem.eql(u8, a, "--no-think")) {
            o.think = false;
        } else if (std.mem.eql(u8, a, "--no-logits")) {
            o.no_logits = true;
        } else if (loop_spec.parseOption(&o.loop, args, &i)) |parsed| {
            switch (parsed) {
                .applied => {},
                // The shared serve parser's refusal words surface as the parser's own error code.
                .refused => return error.BadLoopValue,
            }
        } else if (valueFlag(a)) |flag| {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            const v = args[i];
            switch (flag) {
                .model => o.model_dir = v,
                .prompts => o.prompts = v,
                .out => o.out_dir = v,
                .fixture => o.fixture = v,
                .json => o.json_out = v,
                .label => o.label = v,
                .tokens => o.tokens = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .top_k => o.top_k = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .limit => o.limit = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .ctx_size => o.ctx_size = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .kv_quant => {
                    o.kv_quant_config = trunk.KVQuantConfig.fromJsonValue(.{ .string = v }) orelse return error.BadFlagValue;
                    o.kv_quant_given = true;
                },
                .qwen_gdn => o.qwen_gdn_f32 = model_mod.parseQwenGdn(v) orelse return error.BadFlagValue,
                .drop_expert => o.drop_expert = @import("expert_usage.zig").parseCount(v) orelse return error.BadFlagValue,
                .memory_budget_gb => {
                    const parsed = if (comptime split.call_model_load_billing_extern)
                        mlb_kld_call.kldParseBudgetFlag(.memory_budget_gb, v) catch return error.BadFlagValue
                    else blk: {
                        const sb = kldMlbBackend().billing_budget;
                        const t = sb.parseMemoryBudgetGbTenths(v) catch return error.BadFlagValue;
                        break :blk mlb_kld_call.KldBudgetParseResult{ .tenths = t, .bytes = sb.memoryBudgetTenthsToBytes(t) };
                    };
                    o.memory_budget_tenths = parsed.tenths;
                    o.memory_budget_bytes = parsed.bytes;
                },
                .weight_budget_gb => {
                    const parsed = if (comptime split.call_model_load_billing_extern)
                        mlb_kld_call.kldParseBudgetFlag(.weight_budget_gb, v) catch return error.BadFlagValue
                    else blk: {
                        const sb = kldMlbBackend().billing_budget;
                        const t = sb.parseWeightBudgetGbTenths(v) catch return error.BadFlagValue;
                        break :blk mlb_kld_call.KldBudgetParseResult{ .tenths = t, .bytes = sb.memoryBudgetTenthsToBytes(t) };
                    };
                    o.weight_budget_tenths = parsed.tenths;
                    o.weight_budget_bytes = parsed.bytes;
                },
                .ssd_budget_gb => o.ssd_budget_bytes = if (comptime split.call_model_load_billing_extern)
                    (mlb_kld_call.kldParseBudgetFlag(.ssd_budget_gb, v) catch return error.BadFlagValue).bytes
                else
                    kldMlbBackend().billing_budget.parseSsdBudgetGb(v) catch return error.BadFlagValue,
                .engram_cache_rows => o.engram.rows = @import("flag_value.zig").EngramRows.parse(v) orelse return error.BadFlagValue,
                .engram_resident_scales => o.engram.scales = @import("flag_value.zig").EngramScales.parse(v) orelse return error.BadFlagValue,
                .ssd_prefetch => o.ssd_prefetch = model_mod.parseSsdPrefetchMode(v) orelse return error.BadFlagValue,
                .expert_pick_tolerance => o.pick_tolerance = expert_plan.parsePickTolerance(v) catch return error.BadFlagValue,
                .expert_cache_bias => o.cache_bias = expert_plan.parseCacheBias(v) catch return error.BadFlagValue,
                .wired => o.wired_mode = wired_pin.parseMode(v) orelse return error.BadFlagValue,
                .wired_margin_gib => o.wired_margin_bytes = if (comptime split.call_model_load_billing_extern)
                    (mlb_kld_call.kldParseBudgetFlag(.wired_margin_gib, v) catch return error.BadFlagValue).bytes
                else
                    kldMlbBackend().billing_machine.parseWiredMarginGib(v) catch return error.BadFlagValue,
                .batch_windows => o.batch_windows = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .imatrix_windows => o.imatrix_windows = std.fmt.parseInt(u32, v, 10) catch return error.BadFlagValue,
                .pause_file => o.pause_file = v,
                .loop_sweep => {
                    if (o.loop_sweep_len >= o.loop_sweep_buf.len) return error.BadFlagValue;
                    o.loop_sweep_buf[o.loop_sweep_len] = v;
                    o.loop_sweep_len += 1;
                },
                .lora => {
                    o.lora.dir = @import("lora_spec.zig").parseDir(v) orelse return error.BadFlagValue;
                },
            }
        } else {
            return error.UnknownFlag;
        }
    }
    const ssd_tenths: u32 = if (comptime split.call_model_load_billing_extern)
        mlb_kld_call.kldCheckBudgetConflict(o.weight_budget_bytes, o.ssd_budget_bytes) catch return error.ConflictingBudgetFlags
    else blk: {
        const sb = kldMlbBackend().billing_budget;
        sb.checkBudgetFlagConflict(o.weight_budget_bytes, o.ssd_budget_bytes) catch return error.ConflictingBudgetFlags;
        break :blk if (o.ssd_budget_bytes > 0) sb.bytesToMemoryBudgetTenthsCeil(o.ssd_budget_bytes) else 0;
    };
    const eff_w_tenths: u32 = if (o.weight_budget_tenths > 0)
        o.weight_budget_tenths
    else if (o.ssd_budget_bytes > 0)
        ssd_tenths
    else
        0;
    if (o.memory_budget_tenths > 0 and eff_w_tenths > o.memory_budget_tenths) return error.WeightBudgetExceedsMemoryBudget;
    if (o.tokens == 0) return error.BadFlagValue;
    if (!o.layer_major and (o.batch_windows != 0 or o.imatrix_windows != 0 or o.pause_file.len != 0 or o.no_head_rows)) return error.LayerMajorFlagWithoutLayerMajor;
    if (o.model_dir.len == 0) return error.MissingModel;
    switch (o.command) {
        .capture => {
            if (o.prompts.len == 0) return error.MissingPrompts;
            if (o.out_dir.len == 0) return error.MissingOut;
            if (o.pick_tolerance > 0 or (if (o.cache_bias) |b| b.isActive() else false) or o.drop_expert != 0) return error.TeacherMustBeLossless;
        },
        .compare => {
            if (o.fixture.len == 0) return error.MissingFixture;
            if (o.no_logits or o.no_head_rows) return error.ConflictingFlags;
        },
    }
    return o;
}

pub const USAGE =
    \\usage:
    \\  sushi kld capture --model <dir> --prompts <src> --out <dir> [options]
    \\  sushi kld compare --model <dir> --fixture <dir> [options]
    \\
    \\  <src> may be standard4 (bundled two code and two prose prompts),
    \\  a captured fixture dir (its prompts are reused), a directory of
    \\  *.txt files (one prompt each, sorted by name), or a .jsonl of
    \\  {"id":...,"prompt":...} lines; a line may give "prompt_ids":[...]
    \\  (token ids, used as given) instead of "prompt", and with it
    \\  "continuation_ids":[...] that capture scores teacher-forced
    \\  instead of generating a continuation.
    \\
    \\  SUSHI_HIDDEN_OUT=<dir> makes capture append each prompt forward's
    \\  residual at every block boundary to <dir> (boundary-XX.bin, tokens.bin).
    \\
    \\options:
    \\  --model <dir>         pack or checkpoint to capture from / score
    \\  --prompts <src>       capture: the prompt source (see above)
    \\  --out <dir>           capture: fixture output directory
    \\  --fixture <dir>       compare: teacher fixture directory
    \\  --tokens <n>          greedy tokens per prompt to capture (default 64)
    \\  --top-k <n>           top_k recorded in baseline.json (default 10)
    \\  --label <s>           label/run recorded in the output (default sushi)
    \\  --limit <n>           only the first n prompts (0 = all)
    \\  --max-windows <n>     alias for --limit when capturing prompt windows
    \\  --no-template         feed the raw prompt text, no chat template
    \\  --json <file>         compare: write the numbers as JSON
    \\  --ctx-size <n>        context length override
    \\  --kv-quant <16|8|6|4> KV cache quantization (16 = BF16, also off)
    \\  --qwen-gdn <32|16>    Qwen only: bits of the GatedDeltaNet recurrent state (default 32 =
    \\                        f32; 16 = bf16, the decay gate is f32 either way). A student at 16 is
    \\                        scored against the f32 teacher. A GLM pack has no GDN arm and refuses it.
    \\  --drop-expert <n>     compare only, on a pack with an expert usage list: drop the n least-used routed experts of every layer by
    \\                        the pack's expert_usage.json (a multiple of 8; 0 = off). The teacher is never pruned.
    \\  --memory-budget-gb <n[.d]>  total RAM budget (GiB, up to 1 decimal digit) for expert streaming: weights, cache,
    \\                        scratch and serving overhead all stay within <n[.d]> GiB. Optional, and it never changes
    \\                        the KLD: without it the load takes model-settings, else serve's RAM default.
    \\  --weight-budget-gb <n[.d]>  cap resident weights + streamed expert cache/scratch (GiB, up to 1 decimal digit).
    \\                        Composable with --memory-budget-gb when weight budget <= memory budget to reserve
    \\                        headroom for KV cache and prefill chunks.
    \\  --ssd-budget-gb <n>   backwards-compatible alias for --weight-budget-gb (integer GiB).
    \\                        Pass only one of --weight-budget-gb or --ssd-budget-gb.
    \\  --engram-cache-rows <auto|off|0|256K|512K|1M|2M|4M|8M|16M>  Rows per Engram table.
    \\  --engram-resident-scales <auto|on|off>  Keep e8m0 scales in RAM.
    \\                        DeepSeek auto uses 4M rows and RAM scales (~3.76 GB) on >=256 GiB, 1M and disk (~0.57 GB) below.
    \\  --ssd-prefetch <n|auto>  streamed-expert prefetch read cap: percent (0..100, default 0) or `auto` (starts at 65, adapts 10..100); 0 = no prefetch
    \\  --mtp                 keep the MTP head resident (refused under streaming)
    \\  --no-mtp              do not keep it (the default; the teacher runs without a head)
    \\  --expert-pick-tolerance <n>  compare only, LOSSY (deprecated; prefer --expert-cache-bias): swap a missed streamed expert for a cached one within n (0..0.6)
    \\  --expert-cache-bias <level|n>  compare only, LOSSY, DeepSeek-V4.1, Qwen 4, Mistral 5 (Nano/Flash), and Hy4.1 Flash: preset (off|verylow|low|medium|high|max|auto) or raw log-weight tolerance delta (0..2) at decode widths. Every active preset auto-calibrates per layer from router flip gaps (v4 normalized ratios, clamped to [0.25x, 3.0x] of preset mean; reused across brackets), and `auto` starts at `medium` (0.70) and walks strictly inside [verylow (0.20), high (1.20)] from live decode hit rates
    \\  --wired <auto|on|off>   keep loaded model weights, expert slabs, and arenas pinned in wired RAM via mlock on macOS (default: auto)
    \\  --wired-margin-gib <n>  extra headroom under iogpu.wired_limit_mb (default: 0 = auto,
    \\                          integers
++ std.fmt.comptimePrint(" {d}..{d})\n", .{ model_settings_mod.wired_margin_gib_min, model_settings_mod.wired_margin_gib_max }) ++
    \\  --layer-major         native GLM BF16 teacher, streamed or resident calibration capture, --tokens 1:
    \\                        rerun to resume at the last committed batch. Resident calibration takes
    \\                        --no-template with prompt, text, messages or prompt_ids in JSONL.
    \\  --imatrix-windows <n> layer-major: SUSHI_IMATRIX_OUT counts only the first n windows (0 = all)
    \\  --batch-windows <n>   windows per layer-major batch (default: from the budget, at most 32)
    \\  --pause-file <path>   layer-major: idle after the current batch while <path> exists (<path>.ack)
    \\  --no-head-rows        layer-major capture: omit calib/head-in.{bf16,f32} (default: written for E2E KL tuning)
    \\  --loop [<dir|off>]    load the hidden loop adapter: <dir>, or the baked <model-dir>/loop/ when bare;
    \\                        'off' forces it off (default: off, or model-settings.json `loop`)
    \\  --no-loop             force the loop adapter off, outranking model-settings.json `loop: true`
    \\  --loop-depth <n>      recurrent pass count 1..8 (0/unset = the export's trained passes); >= 2 asks for looping
    \\  --loopcd-omega <w>    LoopCD-Hidden extrapolation weight 0..4 (0 = off), applied at the final pass
    \\  --loopcd-ref <r>      LoopCD-Hidden reference pass: 'prev' (T-2) or 'first' (0)
    \\  --loop-exit-cos <c>   token-level adaptive early-exit cosine threshold 0.95..1 (1 = off)
    \\  --loop-sweep <spec>   load the model once and run multiple loop arms in-place without reloading:
    \\                        comma-separated arms (or @<file> with one arm per line), each 'stock' or
    \\                        '[label:]d=<1..8>[:w=<0..4>][:ref=<first|prev>][:exit=<0.95..1>][:think=<0|1>]'
    \\                        (repeatable; writes per-arm subdirs/JSON plus sweep.json and a summary table)
    \\  --lora <dir>          load a non-recurrent LoRA adapter directory (adapter_config.json + adapter.safetensors)
    \\  --no-logits           capture only: omit logits.f32 while still recording strict NLL, PPL, entropy, and tokens
    \\  --think / --no-think  score the prompt with thinking on or off: passes the same boolean to chat
    \\                        templating and `ForwardCtx.enable_thinking`, so `--loopcd-omega > 0` fires
    \\                        (on) or stays silent (off). Unset, scores off so existing fixtures stay unchanged.
    \\
;

pub fn kvCacheFormat(cfg: trunk.KVQuantConfig) []const u8 {
    return switch (cfg.scheme) {
        .off => "bf16",
        .sym_i8 => "sym_i8",
        .affine => switch (cfg.bits) {
            4 => "affine4",
            6 => "affine6",
            8 => "affine8",
            else => "affine",
        },
    };
}

/// The thinking state a `kld` run scores with: `--think` / `--no-think` when given, else `false` — the state every
/// existing teacher fixture was captured in, so an unflagged run stays bit-for-bit identical. The same value is
/// passed to `chat_mod.formatChat` / `renderChatTemplate` (`promptIds` / `renderPrompt`) and stamped on
/// `ForwardCtx.enable_thinking` (`scoringCtx`), so the rendered prompt and the forward never disagree:
/// `loop_spec.cdApplies` then lets `--loopcd-omega > 0` fire exactly when `--think` asked for it.
pub fn kldThinking(opts: Options) bool {
    return opts.think orelse false;
}

/// `defaultCtx` for a scored forward, stamped with the thinking mode above.
fn scoringCtx(l: *Loaded, opts: Options) model_handle.ForwardCtx {
    var ctx = l.xfm.defaultCtx();
    ctx.enable_thinking = kldThinking(opts);
    return ctx;
}

/// An incompatible `--loop` / `--no-loop` / `--loop-depth` / `--loopcd-*` / `--loop-exit-cos` combination, named with
/// the same words `qwen4_loop.refusal` / `dsv41_loop.refusal` use at load, so `cmdKld` can refuse it before it reads
/// a prompt file or opens any weights (`archFlagRefusal` only covers what the arch itself cannot act on).
fn loopComboRefusal(spec: loop_spec.LoopSpec) ?[]const u8 {
    if (spec.no_loop) {
        if (spec.depth) |d| if (d >= 2) return "--loop-depth >= 2 cannot be combined with --no-loop or --loop off";
        if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) return "--loopcd-omega and --loopcd-ref cannot be combined with --no-loop";
        if (spec.exit_cos != loop_spec.default_exit_cos or spec.exit_cos_given) return "--loop-exit-cos cannot be combined with --no-loop";
        return null;
    }
    if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) {
        if (!spec.isRequested()) return "--loopcd-omega and --loopcd-ref need --loop";
        if (spec.depth) |d| if (d < 2) return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    }
    if ((spec.exit_cos != loop_spec.default_exit_cos or spec.exit_cos_given) and !spec.isRequested()) return "--loop-exit-cos needs --loop";
    return null;
}

/// Refuses flag combinations incompatible with `--loop-sweep` before loading any weights.
fn loopSweepRefusal(opts: Options) ?[]const u8 {
    if (opts.loop_sweep_len == 0) return null;
    if (opts.lora.isRequested()) return "--lora cannot be combined with --loop-sweep";
    if (opts.layer_major) return "--loop-sweep cannot be combined with --layer-major";
    if (opts.loop.no_loop) return "--loop-sweep cannot be combined with --no-loop or --loop off";
    if (opts.loop.depth != null or opts.loop.cd_omega != 0 or opts.loop.cd_omega_given or opts.loop.cd_ref_given or opts.loop.exit_cos != loop_spec.default_exit_cos or opts.loop.exit_cos_given) {
        return "--loop-sweep sets per-arm depth/cd_omega/cd_ref/exit_cos; drop --loop-depth, --loopcd-*, and --loop-exit-cos";
    }
    return null;
}

/// Builds the single-load `Options` used to boot a `--loop-sweep` session once at the sweep's max depth.
fn sweepLoadOptions(opts: Options, sweep: *const loop_spec.SweepList) Options {
    var load = opts;
    if (sweep.needsLoopAdapter()) {
        load.loop.enabled = true;
        load.loop.loop_flag_given = true;
        load.loop.no_loop = false;
        load.loop.depth = sweep.maxDepth();
        load.loop.cd_omega = 0;
        load.loop.cd_omega_given = true;
        load.loop.cd_ref = .prev;
        load.loop.cd_ref_given = false;
        load.loop.exit_cos = loop_spec.default_exit_cos;
        load.loop.exit_cos_given = false;
    } else {
        load.loop = .{ .no_loop = true };
    }
    return load;
}

/// `applyModelSettings` -> `settings_resolve.resolveLoop` reads the process-global launch spec `server_state.loop_flag`,
/// which only `sushi serve` sets at boot. kld's parse owns `opts.loop`, so scope the global to it for the resolve
/// (save/restore, like `model_load/settings.zig:985`) and restore it after, so CLI > model-settings.json > default-off
/// holds without ever leaking a mutated `server_state.loop_flag` across calls or tests.
fn applyKldModelSettings(io: std.Io, allocator: std.mem.Allocator, config: *model_mod.ModelConfig, opts: Options) void {
    const saved_loop_flag = server_state.shared().loop_flag;
    defer server_state.shared().loop_flag = saved_loop_flag;
    server_state.shared().loop_flag = opts.loop;
    kldMlbBackend().load_settings.applyKldSettings(config, model_settings_mod.overrideFor(allocator, io, opts.model_dir), opts);
}

/// Resolves streaming budget for a `kld` load. When `opts.ignore_model_settings_budget` is set (layer-major
/// capture pinned to the two-slot floor), clears saved model-settings budget keys so they never leak in or conflict.
pub fn resolveKldBudget(config: *model_mod.ModelConfig, opts: Options) !kldMlbBackend().billing_budget.CheckedBudget {
    if (opts.ignore_model_settings_budget) {
        config.overrides.memory_budget_tenths = 0;
        config.overrides.weight_budget_tenths = 0;
        config.overrides.ssd_budget_gb = 0;
        config.overrides.budget_settings_conflict = false;
    }
    return kldMlbBackend().billing_budget.resolveBudgetCheckedDual(
        config,
        opts.memory_budget_tenths,
        opts.weight_budget_tenths,
        opts.ssd_budget_bytes,
        null,
        null,
    );
}

pub fn loadModelRaw(io: std.Io, allocator: std.mem.Allocator, opts: Options) anyerror!*anyopaque {
    return @ptrCast(try loadModel(io, allocator, opts));
}

pub fn loadModel(io: std.Io, allocator: std.mem.Allocator, opts: Options) anyerror!*Loaded {
    if (comptime split.call_trunk_kld_extern and !split.is_bento) {
        const raw = try trunk_kld_abi.callHashed("kld_loadModel", @TypeOf(loadModelRaw), .{ io, allocator, opts });
        return @ptrCast(@alignCast(raw));
    }
    const self = try allocator.create(Loaded);
    errdefer allocator.destroy(self);
    model_mod.shared().qwen_gdn_f32 = opts.qwen_gdn_f32;
    model_mod.shared().drop_expert = opts.drop_expert;
    model_mod.shared().ssd_prefetch = opts.ssd_prefetch;
    self.* = .{
        .allocator = allocator,
        .io = io,
        .config = try model_parse.parseConfig(io, allocator, opts.model_dir),
        .tok = undefined,
        .chat_config = undefined,
        .weights = undefined,
        .xfm = undefined,
    };
    errdefer self.config.deinit(allocator);
    if (opts.ngram_bf16_dir.len > 0 and arch_config.isOf(&self.config, "qwen4")) {
        if (self.config.ngram_bf16_dir) |old| allocator.free(old);
        self.config.ngram_bf16_dir = try allocator.dupe(u8, opts.ngram_bf16_dir);
    }
    try offline.refuse(&self.config, opts);
    self.config.engram_flags = opts.engram;
    if (@import("lora_spec.zig").comboRefusal(opts.lora, opts.loop)) |why| {
        log.err("{s}\n", .{why});
        return error.LaunchFlagUnsupported;
    }
    if (arch_flags.archFlagRefusal(&self.config, .{ .drop_expert = opts.drop_expert != 0, .ssd_prefetch = opts.ssd_prefetch != null, .loop = opts.loop, .lora = opts.lora })) |why| {
        log.err("{s}\n", .{why});
        return error.LaunchFlagUnsupported;
    }
    const is_streamed: bool = if (comptime split.call_model_load_billing_extern) blk: {
        const s = try mlb_kld_call.kldPrepareConfig(io, allocator, &self.config, &opts);
        if (exactTeacherLine(opts.command, &self.config)) |line| log.info("{s}\n", .{line});
        break :blk s;
    } else blk: {
        const mlb = kldMlbBackend();
        applyKldModelSettings(io, allocator, &self.config, opts);
        if (opts.test_skip_warm) self.config.test_skip_warm = true;
        mlb.load_settings.stampLoopAvailability(io, &self.config, opts.model_dir);
        mlb.load_settings.stampLoraAvailabilityWith(io, &self.config, opts.model_dir, opts.lora, "", opts.loop.anyFlagGiven());
        var launch_buf: [384]u8 = undefined;
        if (mlb.load_settings.launchRefusalFor(&launch_buf, &self.config, if (opts.kv_quant_given) opts.kv_quant_config else null, opts.ctx_size, trunk.Trunk.mtpHeadKvQuantFlag().*, .offline)) |r| {
            log.err("{s}\n", .{r.line});
            return r.err;
        }
        if (exactTeacherLine(opts.command, &self.config)) |line| log.info("{s}\n", .{line});
        self.config.overrides.ctx = model_settings_mod.contextPick(opts.ctx_size, self.config.overrides.ctx).value;
        const checked_budget = try resolveKldBudget(&self.config, opts);
        break :blk checked_budget.streamed;
    };
    // Layer-major capture buys only the two-slot floor, so the checked budget is weights_only. The CLI
    // --memory-budget-gb tier still sizes the host Engram caches, so stamp it for the plan and the trunk load.
    if (opts.engram_memory_budget_tenths > 0) self.config.expert_memory_budget_tenths = opts.engram_memory_budget_tenths;
    try offline.beforeLoad(&self.config, opts);
    errdefer offline.afterUnload(&self.config);
    var cat_owned: ?checkpoint_catalog.CheckpointCatalog = checkpoint_catalog.CheckpointCatalog.openWithOptions(
        allocator,
        io,
        opts.model_dir,
        .{
            .scan_subdirs = self.config.pack_revision != null,
            .tolerate_bad_index = self.config.expert_layout != .trellis_k4,
        },
    ) catch null;
    defer if (cat_owned) |*c| c.deinit();
    const cat_ptr: ?*const checkpoint_catalog.CheckpointCatalog = if (cat_owned) |*c| c else null;
    const cat_scope_opt: ?checkpoint_catalog.CheckpointCatalog.Scope = if (cat_ptr) |c| c.enter() else null;
    defer if (cat_scope_opt) |sc| sc.end();

    if (opts.resident_calibration) self.config.stream_mtp_head = opts.mtp orelse false;
    if (is_streamed) {
        const rs_summary: mlb_kld_call.KldStreamingSummary = if (comptime split.call_model_load_billing_extern)
            try mlb_kld_call.kldResolveStreaming(io, allocator, &self.config, cat_ptr, &opts)
        else blk: {
            const mlb = kldMlbBackend();
            const budget = try mlb.billing_budget.resolveBudgetDual(
                opts.memory_budget_tenths,
                opts.weight_budget_tenths,
                opts.ssd_budget_bytes,
                self.config.overrides.memory_budget_tenths,
                self.config.overrides.weight_budget_tenths,
                self.config.overrides.ssd_budget_gb,
                self.config.supportsExpertStreaming(),
            );
            var settle: mlb.billing_machine.SettleBudget = .{};
            const rs = try mlb.load_streaming.resolveStreamingBudgetPlan(io, allocator, .{
                .profile = if (opts.resident_calibration) .offline else .kld,
                .model_dir = opts.model_dir,
                .config = &self.config,
                .catalog = cat_ptr,
                .budget = budget,
                .mtp_flag = opts.mtp,
                .settle_budget = &settle,
            });
            if (opts.resident_calibration and !self.config.expert_resident) return error.CaptureNeedsResidentExperts;
            break :blk .{
                .cache_bytes = rs.plan.cache.cache_bytes,
                .slots_per_layer = rs.plan.cache.slots_per_layer,
            };
        };
        log.info("[kld] expert streaming: cache {d:.2} GB, {d} slots/layer\n", .{
            @as(f64, @floatFromInt(rs_summary.cache_bytes)) / 1e9,
            rs_summary.slots_per_layer,
        });
    }

    if (cooler_side.formatGap(&self.config) != null) return error.CoolerRequired;

    self.tok = try tokenizer_mod.loadTokenizer(io, allocator, opts.model_dir);
    errdefer self.tok.deinit();
    self.chat_config = try chat_mod.loadChatConfig(io, allocator, opts.model_dir, self.config.model_type);
    errdefer self.chat_config.deinit();

    if (comptime split.call_model_load_billing_extern) {
        try mlb_kld_call.kldLoadTrunkAndSetup(io, allocator, opts.model_dir, &self.config, cat_ptr, opts.kv_quant_config, &self.weights, &self.xfm);
    } else {
        const mlb = kldMlbBackend();
        try mlb.load_weights.loadTrunkCore(io, allocator, .{
            .profile = .kld,
            .model_dir = opts.model_dir,
            .config = &self.config,
            .catalog = cat_ptr,
            .out_weights = &self.weights,
            .out_xfm = &self.xfm,
        });
        errdefer {
            self.xfm.deinit();
            self.weights.deinit();
        }
        try mlb.load_weights.applyRuntimeSetup(.{
            .profile = .kld,
            .config = &self.config,
            .xfm = &self.xfm,
            .kv_quant = opts.kv_quant_config,
        });
    }
    errdefer {
        self.xfm.deinit();
        self.weights.deinit();
    }
    try offline.afterLoad(&self.xfm, self.config, opts.kv_quant_config);
    // `loadTrunkCore` activated the adapter (`qwen4_loop.loadForConfig` / dsv41 `kld.afterLoad` stamp
    // `config.loop.active`, `depth`, `cd_omega`, `cd_ref`), so say what the scored forwards will really run.
    if (self.config.loop.active) {
        if (self.config.loop.spec.isRequested()) log.info("[kld] loop: active depth={d} cd_omega={d} cd_ref={s}\n", .{
            self.config.loop.depth,
            self.config.loop.cd_omega,
            @tagName(self.config.loop.cd_ref),
        });
        if (self.config.loop.exit_cos > 0 and self.config.loop.exit_cos < loop_spec.default_exit_cos) log.info("[kld] loop: early exit cos={d}\n", .{self.config.loop.exit_cos});
    } else if (opts.loop.isRequested()) {
        log.info("[kld] loop: requested but inactive (no baked <model-dir>/loop/ adapter, or --loop-depth 1)\n", .{});
    }
    return self;
}

fn logitsVocab(logits: mlx.mlx_array) !usize {
    const shape = mlx.getShape(logits);
    if (shape.len != 3) return error.KldLogitsShape;
    return @intCast(shape[2]);
}

pub fn readLastRow(xfm: *trunk.Trunk, logits: mlx.mlx_array, dst: []f32) !void {
    const shape = mlx.getShape(logits);
    if (shape.len != 3 or @as(usize, @intCast(shape[2])) != dst.len) return error.KldLogitsShape;
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    if (shape[1] == 1) {
        try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{shape[2]}, 1, xfm.s));
    } else {
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ 0, shape[1] - 1, 0 }, 3, &[_]c_int{ 1, shape[1], shape[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, xfm.s));
        try mlx.check(mlx.mlx_reshape(&row, sliced, &[_]c_int{shape[2]}, 1, xfm.s));
    }
    var row_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row_f32);
    try mlx.check(mlx.mlx_astype(&row_f32, row, .float32, xfm.s));
    var contiguous = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contiguous);
    try mlx.check(mlx.mlx_contiguous(&contiguous, row_f32, false, xfm.s));
    try mlx.check(mlx.mlx_array_eval(contiguous));
    const data = mlx.mlx_array_data_float32(contiguous) orelse return error.KldLogitsUnreadable;
    @memcpy(dst, data[0..dst.len]);
}

fn promptIds(allocator: std.mem.Allocator, l: *Loaded, opts: Options, p: fixture_mod.Prompt) ![]u32 {
    if (p.ids) |ids| return allocator.dupe(u32, ids);
    const text = p.text;
    if (opts.no_template) return l.tok.encodeRequest(allocator, text);
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = text }};
    return chat_mod.formatChat(allocator, &l.tok, &messages, &l.chat_config, null, null, kldThinking(opts), null, false);
}

fn renderPrompt(allocator: std.mem.Allocator, l: *Loaded, opts: Options, p: fixture_mod.Prompt) ![]const u8 {
    if (p.ids) |ids| return l.tok.decode(allocator, ids);
    const text = p.text;
    if (opts.no_template) return allocator.dupe(u8, text);
    const messages = [_]chat_mod.Message{.{ .role = "user", .content = text }};
    return chat_mod.renderChatTemplate(allocator, &messages, &l.chat_config, null, null, kldThinking(opts), null, false);
}

/// Prompts prefill in serving-width chunks, identically at capture and compare: the chunk width is part of
/// the numerics, and a long prompt's whole-prompt forward outgrows memory. A prompt within one chunk is one forward.
/// The width is the architecture's serving start width, so no box and no prompt length changes it.
pub fn promptChunk(config: *const model_mod.ModelConfig) usize {
    return config.prefillStartWidth();
}

pub fn forwardPrompt(allocator: std.mem.Allocator, l: *Loaded, ctx: *model_handle.ForwardCtx, ids: []const u32) !mlx.mlx_array {
    return forwardPromptChunks(allocator, l, ctx, ids, promptChunk(&l.config));
}

pub fn forwardPromptChunks(allocator: std.mem.Allocator, l: *Loaded, ctx: *model_handle.ForwardCtx, ids: []const u32, chunk: usize) !mlx.mlx_array {
    if (ids.len == 0 or chunk == 0) return error.EmptyPrompt;
    const prompt_i32 = try allocator.alloc(i32, ids.len);
    defer allocator.free(prompt_i32);
    for (ids, 0..) |t, i| prompt_i32[i] = @intCast(t);
    var logits = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(logits);
    var start: usize = 0;
    while (start < ids.len) {
        const end = @min(ids.len, start + chunk);
        const part = try mlx.newData(prompt_i32[start..end].ptr, &[_]c_int{ 1, @intCast(end - start) }, .int32);
        defer _ = mlx.mlx_array_free(part);
        const next = try l.xfm.forwardWith(ctx, part);
        _ = mlx.mlx_array_free(logits);
        logits = next;
        start = end;
    }
    return logits;
}

/// The prompt forward; with `hidden`, every block boundary of it is appended there.
fn forwardPromptCapture(allocator: std.mem.Allocator, l: *Loaded, ctx: *model_handle.ForwardCtx, ids: []const u32, hidden: ?*hidden_capture.Writer) !mlx.mlx_array {
    const w = hidden orelse return forwardPrompt(allocator, l, ctx, ids);
    if (try offline.capturePrompt(allocator, l, ctx, ids, w, promptChunk(&l.config))) |logits| return logits;
    const layers = l.config.num_hidden_layers;
    const layer_ids = try allocator.alloc(u32, layers);
    defer allocator.free(layer_ids);
    for (layer_ids, 0..) |*id, i| id.* = @intCast(i);
    const rows = try allocator.alloc(mlx.mlx_array, layers + 1);
    defer allocator.free(rows);
    for (rows) |*r| r.* = mlx.mlx_array_new();
    defer for (rows) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var cl: model_handle.CaptureLayers = .{ .ids = layer_ids, .out = rows[1..], .input = &rows[0] };
    ctx.capture_layers = &cl;
    defer ctx.capture_layers = null;
    // Boundary rows are captured from one forward, so a hidden capture takes the prompt whole.
    const logits = try forwardPromptChunks(allocator, l, ctx, ids, ids.len);
    errdefer _ = mlx.mlx_array_free(logits);
    try w.append(l.xfm.s, ids, rows);
    return logits;
}

fn forwardOne(l: *Loaded, ctx: *model_handle.ForwardCtx, token: u32) !mlx.mlx_array {
    const data = [_]i32{@intCast(token)};
    const input = try mlx.newData(&data, &[_]c_int{ 1, 1 }, .int32);
    defer _ = mlx.mlx_array_free(input);
    return l.xfm.forwardWith(ctx, input);
}

/// The RoPE the loaded model runs under, as a capture stamps it and a compare reports it.
pub fn ropeOf(config: *const model_mod.ModelConfig) fixture_mod.Rope {
    const flag = model_parse.getConfigOverrides() != null;
    return .{
        .yarn = config.rope_yarn,
        .factor = if (config.rope_yarn) config.yarn_factor else 1,
        .original = if (config.rope_yarn) config.yarn_orig_max_pos else config.max_position_embeddings,
        .window = config.max_position_embeddings,
        .source = if (config.overrides.yarn_factor != null) (if (flag) .both else .model_settings) else if (flag) .launch_flag else .none,
    };
}

fn ropeLine(out: *Out, who: []const u8, rope: ?fixture_mod.Rope) void {
    var buf: [160]u8 = undefined;
    out.print("[kld] RoPE {s}: {s}\n", .{ who, if (rope) |r| r.text(&buf) else "not recorded" });
}

fn writeRopeField(w: *std.Io.Writer, key: []const u8, rope: ?fixture_mod.Rope) !void {
    try w.print(",\n  \"{s}\": ", .{key});
    if (rope) |r| try r.writeJson(w) else try w.writeAll("null");
}

pub fn capturedSsdBudgetGb(config: *const model_mod.ModelConfig, flag_bytes: u64) u64 {
    if (!config.expert_streaming) return 0;
    if (config.expert_ssd_budget_bytes > 0) return config.expert_ssd_budget_bytes >> 30;
    return flag_bytes >> 30;
}

/// Whether TF32 tiles are active on this process (`false` under `SUSHI_ENABLE_TF32=0` / legacy `MLX_ENABLE_TF32=0` or on non-NAX GPUs).
pub fn captureTf32Enabled() bool {
    return @import("tensor/matmul.zig").tf32Units();
}

/// Atomically stamps `"tf32": <bool>` onto `<out_dir>/baseline.json` so teacher fixtures record TF32 state.
pub fn stampBaselineTf32(allocator: std.mem.Allocator, io: std.Io, out_dir: []const u8, tf32_enabled: bool) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "baseline.json", allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadBaselineJson;
    try parsed.value.object.put(parsed.arena.allocator(), "tf32", .{ .bool = tf32_enabled });
    const out_raw = try std.json.Stringify.valueAlloc(allocator, parsed.value, .{ .whitespace = .indent_2 });
    defer allocator.free(out_raw);
    try dir.writeFile(io, .{ .sub_path = "baseline.json.tmp", .data = out_raw });
    try dir.rename("baseline.json.tmp", dir, "baseline.json", io);
}

pub const CaptureSummary = struct {
    prompts: usize,
    positions: usize,
    mean_nll: f64,
    self_ppl: f64,
    mean_entropy: f64,
    elapsed_secs: f64,
};

pub fn runCapture(io: std.Io, allocator: std.mem.Allocator, l: *Loaded, opts: Options, out: *Out) !void {
    _ = try runCaptureSummary(io, allocator, l, opts, out);
}

pub fn runCaptureSummary(io: std.Io, allocator: std.mem.Allocator, l: *Loaded, opts: Options, out: *Out) !CaptureSummary {
    fp8_block.shared().reference_route = true;
    defer fp8_block.shared().reference_route = false;
    var prompts = try fixture_mod.loadPrompts(allocator, io, opts.prompts, opts.limit);
    defer prompts.deinit();
    if (prompts.items.len == 0) return error.NoPromptsFound;
    try io_util.makeDirPath(io, opts.out_dir);
    ropeLine(out, "capture", ropeOf(&l.config));
    const hidden = if (opts.hidden_out.len > 0)
        try hidden_capture.Writer.open(allocator, io, opts.hidden_out, l.config.num_hidden_layers, offline.hiddenCaptureWidth(&l.config))
    else
        null;
    defer if (hidden) |w| w.close();

    var records: std.ArrayList(fixture_mod.PromptRecord) = .empty;
    defer {
        for (records.items) |r| r.deinit(allocator);
        records.deinit(allocator);
    }
    const started = std.Io.Timestamp.now(io, .awake);
    for (prompts.items, 0..) |p, index| {
        try l.xfm.resetCache();
        const rendered = try renderPrompt(allocator, l, opts, p);
        defer allocator.free(rendered);
        const ids = try promptIds(allocator, l, opts, p);
        defer allocator.free(ids);
        if (ids.len == 0) return error.EmptyPrompt;

        var writer = try fixture_mod.PromptWriter.beginWithLogits(allocator, io, opts.out_dir, index, p.id, !opts.no_logits);
        defer writer.deinit();
        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(allocator);

        // The prompt and the tokens it scores.
        const total_rows = ids.len + (if (p.force) |f| f.len else opts.tokens);
        l.xfm.bindOwnRows(total_rows);
        var ctx = scoringCtx(l, opts);
        try prefix_arch.bindRows(&l.xfm, &ctx, total_rows);
        var logits = try forwardPromptCapture(allocator, l, &ctx, ids, hidden);
        defer _ = mlx.mlx_array_free(logits);
        const vocab = try logitsVocab(logits);
        const row = try allocator.alloc(f32, vocab);
        defer allocator.free(row);

        const steps: u32 = if (p.force) |f| @intCast(f.len) else opts.tokens;
        var step: u32 = 0;
        while (step < steps) : (step += 1) {
            try readLastRow(&l.xfm, logits, row);
            const chosen = fixture_mod.pickToken(p.force, step, row);
            try writer.appendRow(row, chosen);
            try generated.append(allocator, chosen);
            if (step + 1 == steps) break;
            const next = try forwardOne(l, &ctx, chosen);
            _ = mlx.mlx_array_free(logits);
            logits = next;
        }

        const record = try writer.finish(p.text, rendered, ids, generated.items);
        try records.append(allocator, record);
        out.print("[kld] {d}/{d} {s}: prompt={d} tok, generated={d}, nll={d:.9}, ppl={d:.6}, H={d:.6}\n", .{
            index + 1,
            prompts.items.len,
            record.id,
            record.prompt_tokens,
            record.generated_tokens,
            record.strict_nll_mean,
            record.strict_perplexity,
            record.entropy_mean,
        });
    }
    const elapsed_ns: u64 = @intCast(started.untilNow(io, .awake).nanoseconds);
    const elapsed_secs = @as(f64, @floatFromInt(elapsed_ns)) / 1e9;

    var nll_weighted: f64 = 0;
    var ent_weighted: f64 = 0;
    var total_positions: usize = 0;
    for (records.items) |r| {
        const w_pos: f64 = @floatFromInt(r.generated_tokens);
        nll_weighted += r.strict_nll_mean * w_pos;
        ent_weighted += r.entropy_mean * w_pos;
        total_positions += r.generated_tokens;
    }
    const mean_nll = if (total_positions > 0) nll_weighted / @as(f64, @floatFromInt(total_positions)) else 0;
    const mean_entropy = if (total_positions > 0) ent_weighted / @as(f64, @floatFromInt(total_positions)) else 0;
    const self_ppl = @exp(mean_nll);

    try fixture_mod.writeBaseline(allocator, io, opts.out_dir, .{
        .rope = ropeOf(&l.config),
        .label = opts.label,
        .model = opts.model_dir,
        .run = opts.label,
        .kv_cache_format = arch_flags.kvFormat(&l.config) orelse kvCacheFormat(opts.kv_quant_config),
        .inference_profile = "greedy",
        .prompt_set = opts.prompts,
        .ssd_budget_gb = capturedSsdBudgetGb(&l.config, if (opts.ssd_budget_bytes > 0) opts.ssd_budget_bytes else if (opts.weight_budget_bytes > 0) opts.weight_budget_bytes else opts.memory_budget_bytes),
        .tokens_per_prompt = opts.tokens,
        .top_k = opts.top_k,
        .elapsed_secs = elapsed_secs,
    }, records.items);
    try stampBaselineTf32(allocator, io, opts.out_dir, captureTf32Enabled());
    const peak_bytes = gpu_mem.peakBytes();
    out.print("[kld] captured {d} prompts x {d} tokens into {s} in {d:.1}s (mean strict NLL {d:.9}, self-PPL {d:.6}, entropy {d:.6} nats, peak active {d:.2} GB)\n", .{
        records.items.len,
        opts.tokens,
        opts.out_dir,
        elapsed_secs,
        mean_nll,
        self_ppl,
        mean_entropy,
        @as(f64, @floatFromInt(peak_bytes)) / 1e9,
    });
    return .{
        .prompts = records.items.len,
        .positions = total_positions,
        .mean_nll = mean_nll,
        .self_ppl = self_ppl,
        .mean_entropy = mean_entropy,
        .elapsed_secs = elapsed_secs,
    };
}

pub const PromptScore = struct {
    id: []const u8,
    kld: f64,
    top1: usize,
    positions: usize,
    nll: f64,
    cosine_similarity: f64,
    cosine_loss: f64,
    eos_pos: ?usize = null,
    kld_to_eos: f64 = 0,
    top1_to_eos: usize = 0,
    positions_to_eos: usize = 0,
    nll_to_eos: f64 = 0,
    cosine_similarity_to_eos: f64 = 0,
    cosine_loss_to_eos: f64 = 0,
    worst_cosine_loss: f64 = 0,
    worst_cosine_loss_to_eos: f64 = 0,
    per_position_kld: []const f64 = &.{},
};

// MLX allocator counters intentionally exclude mmap/page-cache-backed n-gram storage.
const MemoryReport = struct {
    model_active_bytes: usize,
    peak_active_bytes: usize,
    final_active_bytes: usize,
    final_cache_bytes: usize,
};

fn writeMemoryReportFields(w: *std.Io.Writer, report: MemoryReport) !void {
    try w.print("\"model_active_bytes\":{d},\"peak_active_bytes\":{d},\"final_active_bytes\":{d},\"final_cache_bytes\":{d}", .{
        report.model_active_bytes,
        report.peak_active_bytes,
        report.final_active_bytes,
        report.final_cache_bytes,
    });
}

fn writeMassBucketFields(w: *std.Io.Writer, b: fixture_mod.MassBuckets) !void {
    try w.print("\"confident_positions\": {d}, \"confident_mean_kld\": {d}, \"confident_mean_top1\": {d}, \"confident_mean_nll\": {d}, \"confident_worst_kld\": {d}, ", .{
        b.confident.positions,
        b.confident.meanKld(),
        b.confident.meanTop1(),
        b.confident.meanNll(),
        b.confident.worst_kld,
    });
    try w.print("\"uncertain_positions\": {d}, \"uncertain_mean_kld\": {d}, \"uncertain_mean_top1\": {d}, \"uncertain_mean_nll\": {d}, \"uncertain_worst_kld\": {d}, \"worst_kld\": {d}", .{
        b.uncertain.positions,
        b.uncertain.meanKld(),
        b.uncertain.meanTop1(),
        b.uncertain.meanNll(),
        b.uncertain.worst_kld,
        b.worstKld(),
    });
}

fn writeMassBucketLine(w: *std.Io.Writer, label: []const u8, b: fixture_mod.MassBuckets) !void {
    try w.print("[kld] {s}: teacher top-{d} mass >= {d:.3} confident={d} KLD={d:.9} top1={d:.6} NLL={d:.9} uncertain={d} KLD={d:.9} top1={d:.6} NLL={d:.9} worst_kld={d:.9}\n", .{
        label,
        fixture_mod.TOP_MASS_K,
        fixture_mod.CONFIDENT_MASS,
        b.confident.positions,
        b.confident.meanKld(),
        b.confident.meanTop1(),
        b.confident.meanNll(),
        b.uncertain.positions,
        b.uncertain.meanKld(),
        b.uncertain.meanTop1(),
        b.uncertain.meanNll(),
        b.worstKld(),
    });
}

fn printMassBuckets(allocator: std.mem.Allocator, out: *Out, label: []const u8, b: fixture_mod.MassBuckets) !void {
    var line: std.Io.Writer.Allocating = .init(allocator);
    defer line.deinit();
    try writeMassBucketLine(&line.writer, label, b);
    if (!out.silent) fixture_mod.writeAllFd(1, line.written()) catch {};
}

pub const CompareSummary = struct {
    prompts: usize,
    positions: usize,
    mean_kld: f64,
    mean_top1: f64,
    mean_nll: f64,
    mean_kld_eos: f64,
    mean_top1_eos: f64,
    mean_nll_eos: f64,
    mean_cosine_similarity: f64,
    elapsed_secs: f64,
};

pub fn runCompare(io: std.Io, allocator: std.mem.Allocator, l: *Loaded, opts: Options, out: *Out) !void {
    _ = try runCompareSummary(io, allocator, l, opts, out);
}

pub fn runCompareSummary(io: std.Io, allocator: std.mem.Allocator, l: *Loaded, opts: Options, out: *Out) !CompareSummary {
    const started = std.Io.Timestamp.now(io, .awake);
    var memory: MemoryReport = undefined;
    memory.model_active_bytes = gpu_mem.activeBytes();
    gpu_mem.resetPeak();

    var base = try fixture_mod.readBaseline(allocator, io, opts.fixture);
    defer base.deinit();
    const count = if (opts.limit > 0 and opts.limit < base.prompts.len) opts.limit else base.prompts.len;
    if (count == 0) return error.NoPromptsFound;
    const student_rope = ropeOf(&l.config);
    ropeLine(out, "teacher", base.rope);
    ropeLine(out, "student", student_rope);

    var scores: std.ArrayList(PromptScore) = .empty;
    defer scores.deinit(allocator);
    defer for (scores.items) |sc| allocator.free(sc.per_position_kld);
    var total_kld: f64 = 0;
    var total_kld_eos: f64 = 0;
    var total_nll_eos: f64 = 0;
    var total_cosine_similarity: f64 = 0;
    var total_cosine_loss: f64 = 0;
    var total_cosine_similarity_eos: f64 = 0;
    var total_cosine_loss_eos: f64 = 0;
    var worst_cosine_loss: f64 = 0;
    var worst_cosine_loss_eos: f64 = 0;
    var total_top1_eos: usize = 0;
    var total_positions_eos: usize = 0;
    var eos_set: std.ArrayList(u32) = .empty;
    defer eos_set.deinit(allocator);
    for (l.config.eos_token_ids[0..l.config.num_eos_tokens]) |e| try eos_set.append(allocator, e);
    if (l.tok.encode(allocator, "<|im_end|>")) |im_end| {
        defer allocator.free(im_end);
        if (im_end.len == 1) try eos_set.append(allocator, im_end[0]);
    } else |_| {}
    var total_nll: f64 = 0;
    var total_top1: usize = 0;
    var total_positions: usize = 0;
    var buckets: fixture_mod.MassBuckets = .{};

    out.print("{s:<48} {s:>14} {s:>10} {s:>14}\n", .{ "prompt", "KLD", "top1", "NLL" });
    for (base.prompts[0..count]) |fp| {
        try l.xfm.resetCache();
        const tokens = try fixture_mod.readPromptTokens(allocator, io, opts.fixture, fp.dir);
        defer tokens.deinit(allocator);
        const generated = tokens.generated;

        const teacher = try fixture_mod.TeacherLogits.open(allocator, opts.fixture, fp.dir, generated.len);
        defer teacher.close();

        const teacher_row = try allocator.alloc(f32, teacher.vocab);
        defer allocator.free(teacher_row);
        const model_row = try allocator.alloc(f32, teacher.vocab);
        defer allocator.free(model_row);

        // The prompt and the teacher's generated tokens it scores.
        const total_rows = tokens.prompt.len + generated.len;
        l.xfm.bindOwnRows(total_rows);
        var ctx = scoringCtx(l, opts);
        try prefix_arch.bindRows(&l.xfm, &ctx, total_rows);
        var logits = try forwardPrompt(allocator, l, &ctx, tokens.prompt);
        defer _ = mlx.mlx_array_free(logits);

        var prompt_kld: f64 = 0;
        var prompt_nll: f64 = 0;
        var prompt_cosine_similarity: f64 = 0;
        var prompt_cosine_loss: f64 = 0;
        var prompt_worst_cosine_loss: f64 = 0;
        var prompt_top1: usize = 0;
        const eos_pos = fixture_mod.firstEosPosition(generated, eos_set.items);
        const n_eos = fixture_mod.positionsToEos(generated, eos_set.items);
        var kld_eos: f64 = 0;
        var nll_eos: f64 = 0;
        var cosine_similarity_eos: f64 = 0;
        var cosine_loss_eos: f64 = 0;
        var worst_cosine_loss_eos_prompt: f64 = 0;
        var top1_eos: usize = 0;
        const per_pos = try allocator.alloc(f64, generated.len);
        for (generated, 0..) |token, position| {
            try teacher.readRow(position, teacher_row);
            if (position > 0) {
                const next = try forwardOne(l, &ctx, generated[position - 1]);
                _ = mlx.mlx_array_free(logits);
                logits = next;
            }
            try readLastRow(&l.xfm, logits, model_row);
            const score = try fixture_mod.scoreRow(teacher_row, model_row, token);
            buckets.add(score);
            prompt_kld += score.kld;
            prompt_nll += score.nll;
            prompt_cosine_similarity += score.cosine_similarity;
            prompt_cosine_loss += score.cosine_loss;
            if (score.cosine_loss > prompt_worst_cosine_loss) prompt_worst_cosine_loss = score.cosine_loss;
            if (score.top1) prompt_top1 += 1;
            per_pos[position] = score.kld;
            if (position < n_eos) {
                kld_eos += score.kld;
                nll_eos += score.nll;
                cosine_similarity_eos += score.cosine_similarity;
                cosine_loss_eos += score.cosine_loss;
                if (score.cosine_loss > worst_cosine_loss_eos_prompt) worst_cosine_loss_eos_prompt = score.cosine_loss;
                if (score.top1) top1_eos += 1;
            }
        }
        const positions: f64 = @floatFromInt(generated.len);
        const positions_eos: f64 = @floatFromInt(n_eos);
        try scores.append(allocator, .{
            .id = fp.id,
            .kld = prompt_kld / positions,
            .top1 = prompt_top1,
            .positions = generated.len,
            .nll = prompt_nll / positions,
            .cosine_similarity = prompt_cosine_similarity / positions,
            .cosine_loss = prompt_cosine_loss / positions,
            .eos_pos = eos_pos,
            .kld_to_eos = kld_eos / positions_eos,
            .top1_to_eos = top1_eos,
            .positions_to_eos = n_eos,
            .nll_to_eos = nll_eos / positions_eos,
            .cosine_similarity_to_eos = cosine_similarity_eos / positions_eos,
            .cosine_loss_to_eos = cosine_loss_eos / positions_eos,
            .worst_cosine_loss = prompt_worst_cosine_loss,
            .worst_cosine_loss_to_eos = worst_cosine_loss_eos_prompt,
            .per_position_kld = per_pos,
        });
        total_kld += prompt_kld;
        total_nll += prompt_nll;
        total_cosine_similarity += prompt_cosine_similarity;
        total_cosine_loss += prompt_cosine_loss;
        if (prompt_worst_cosine_loss > worst_cosine_loss) worst_cosine_loss = prompt_worst_cosine_loss;
        total_top1 += prompt_top1;
        total_positions += generated.len;
        total_kld_eos += kld_eos;
        total_nll_eos += nll_eos;
        total_cosine_similarity_eos += cosine_similarity_eos;
        total_cosine_loss_eos += cosine_loss_eos;
        if (worst_cosine_loss_eos_prompt > worst_cosine_loss_eos) worst_cosine_loss_eos = worst_cosine_loss_eos_prompt;
        total_top1_eos += top1_eos;
        total_positions_eos += n_eos;
        out.print("{s:<48} {d:>14.9} {d:>6}/{d:<3} {d:>14.9}   to-eos {d:>12.9} {d:>3}/{d:<3} {d:>12.9}\n", .{
            fp.id,
            prompt_kld / positions,
            prompt_top1,
            generated.len,
            prompt_nll / positions,
            kld_eos / positions_eos,
            top1_eos,
            n_eos,
            nll_eos / positions_eos,
        });
    }

    const positions_f: f64 = @floatFromInt(total_positions);
    const mean_kld = total_kld / positions_f;
    const mean_nll = total_nll / positions_f;
    const mean_top1 = @as(f64, @floatFromInt(total_top1)) / positions_f;
    const positions_eos_f: f64 = @floatFromInt(@max(total_positions_eos, 1));
    const mean_kld_eos = total_kld_eos / positions_eos_f;
    const mean_nll_eos = total_nll_eos / positions_eos_f;
    const mean_cosine_similarity = total_cosine_similarity / positions_f;
    const mean_cosine_loss = total_cosine_loss / positions_f;
    const mean_cosine_similarity_eos = total_cosine_similarity_eos / positions_eos_f;
    const mean_cosine_loss_eos = total_cosine_loss_eos / positions_eos_f;
    const mean_top1_eos = @as(f64, @floatFromInt(total_top1_eos)) / positions_eos_f;
    memory.peak_active_bytes = gpu_mem.peakBytes();
    memory.final_active_bytes = gpu_mem.activeBytes();
    memory.final_cache_bytes = gpu_mem.cacheBytes();

    out.print("{s:<48} {d:>14.9} {d:>6}/{d:<3} {d:>14.9}   to-eos {d:>12.9} {d:>3}/{d:<3} {d:>12.9}\n", .{ "mean", mean_kld, total_top1, total_positions, mean_nll, mean_kld_eos, total_top1_eos, total_positions_eos, mean_nll_eos });
    out.print("[kld] {s}: to-first-EOS mean KLD={d:.9} top1={d:.6} NLL={d:.9} cosine={d:.9} loss={d:.9} worst_loss={d:.9} over {d} positions\n", .{
        opts.label,
        mean_kld_eos,
        mean_top1_eos,
        mean_nll_eos,
        mean_cosine_similarity_eos,
        mean_cosine_loss_eos,
        worst_cosine_loss_eos,
        total_positions_eos,
    });
    out.print("[kld] {s}: mean KLD={d:.9} top1={d:.6} NLL={d:.9} cosine={d:.9} loss={d:.9} worst_loss={d:.9} over {d} prompts / {d} positions\n", .{
        opts.label,
        mean_kld,
        mean_top1,
        mean_nll,
        mean_cosine_similarity,
        mean_cosine_loss,
        worst_cosine_loss,
        scores.items.len,
        total_positions,
    });
    try printMassBuckets(allocator, out, opts.label, buckets);

    if (opts.json_out.len > 0) {
        var f = try std.Io.Dir.cwd().createFile(io, opts.json_out, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writer(io, &buf);
        const w = &fw.interface;
        try w.writeAll("{\n  \"schema\": ");
        try fixture_mod.writeJsonString(w, fixture_mod.COMPARE_SCHEMA);
        try w.writeAll(",\n  \"tool\": ");
        try fixture_mod.writeJsonString(w, fixture_mod.TOOL);
        try w.writeAll(",\n  \"label\": ");
        try fixture_mod.writeJsonString(w, opts.label);
        try w.writeAll(",\n  \"model\": ");
        try fixture_mod.writeJsonString(w, opts.model_dir);
        try w.writeAll(",\n  \"fixture\": ");
        try fixture_mod.writeJsonString(w, opts.fixture);
        try w.writeAll(",\n  \"kv_cache_format\": ");
        try fixture_mod.writeJsonString(w, arch_flags.kvFormat(&l.config) orelse kvCacheFormat(opts.kv_quant_config));
        try w.print(",\n  \"expert_pick_tolerance\": {d}", .{opts.pick_tolerance});
        try w.print(",\n  \"expert_cache_bias\": {d}", .{l.config.effectiveExpertCacheBias()});
        try writeRopeField(w, "teacher_rope", base.rope);
        try writeRopeField(w, "student_rope", student_rope);
        try w.writeAll(",\n  ");
        try writeMemoryReportFields(w, memory);
        try w.print(",\n  \"mean_kld\": {d},\n  \"mean_top1\": {d},\n  \"mean_nll\": {d},\n  \"mean_cosine_similarity\": {d},\n  \"mean_cosine_loss\": {d},\n  \"worst_cosine_loss\": {d},\n  \"positions\": {d}", .{
            mean_kld,
            mean_top1,
            mean_nll,
            mean_cosine_similarity,
            mean_cosine_loss,
            worst_cosine_loss,
            total_positions,
        });
        try w.print(",\n  \"mean_kld_to_eos\": {d},\n  \"mean_top1_to_eos\": {d},\n  \"mean_nll_to_eos\": {d},\n  \"mean_cosine_similarity_to_eos\": {d},\n  \"mean_cosine_loss_to_eos\": {d},\n  \"worst_cosine_loss_to_eos\": {d},\n  \"positions_to_eos\": {d}", .{
            mean_kld_eos,
            mean_top1_eos,
            mean_nll_eos,
            mean_cosine_similarity_eos,
            mean_cosine_loss_eos,
            worst_cosine_loss_eos,
            total_positions_eos,
        });
        try w.writeAll(",\n  ");
        try writeMassBucketFields(w, buckets);
        try w.writeAll(",\n  \"prompts\": [\n");
        for (scores.items, 0..) |s, i| {
            try w.writeAll("    {\"id\": ");
            try fixture_mod.writeJsonString(w, s.id);
            try w.print(", \"kld\": {d}, \"top1\": {d}, \"positions\": {d}, \"nll\": {d}, \"cosine_similarity\": {d}, \"cosine_loss\": {d}, \"worst_cosine_loss\": {d}", .{
                s.kld,
                s.top1,
                s.positions,
                s.nll,
                s.cosine_similarity,
                s.cosine_loss,
                s.worst_cosine_loss,
            });
            if (s.eos_pos) |e| try w.print(", \"eos_pos\": {d}", .{e}) else try w.writeAll(", \"eos_pos\": null");
            try w.print(", \"kld_to_eos\": {d}, \"top1_to_eos\": {d}, \"positions_to_eos\": {d}, \"nll_to_eos\": {d}, \"cosine_similarity_to_eos\": {d}, \"cosine_loss_to_eos\": {d}, \"worst_cosine_loss_to_eos\": {d}, \"per_position_kld\": [", .{
                s.kld_to_eos,
                s.top1_to_eos,
                s.positions_to_eos,
                s.nll_to_eos,
                s.cosine_similarity_to_eos,
                s.cosine_loss_to_eos,
                s.worst_cosine_loss_to_eos,
            });
            for (s.per_position_kld, 0..) |k, j| {
                if (j > 0) try w.writeAll(",");
                try w.print("{d}", .{k});
            }
            try w.writeAll("]}");
            if (i + 1 < scores.items.len) try w.writeAll(",");
            try w.writeAll("\n");
        }
        try w.writeAll("  ]\n}\n");
        try w.flush();
    }

    for (scores.items) |s| {
        if (!std.math.isFinite(s.kld) or !std.math.isFinite(s.nll) or
            !std.math.isFinite(s.cosine_similarity) or !std.math.isFinite(s.cosine_loss) or
            !std.math.isFinite(s.cosine_similarity_to_eos) or !std.math.isFinite(s.cosine_loss_to_eos) or
            !std.math.isFinite(s.worst_cosine_loss) or !std.math.isFinite(s.worst_cosine_loss_to_eos))
        {
            return error.NonFiniteKld;
        }
    }
    const elapsed_ns: u64 = @intCast(started.untilNow(io, .awake).nanoseconds);
    return .{
        .prompts = scores.items.len,
        .positions = total_positions,
        .mean_kld = mean_kld,
        .mean_top1 = mean_top1,
        .mean_nll = mean_nll,
        .mean_kld_eos = mean_kld_eos,
        .mean_top1_eos = mean_top1_eos,
        .mean_nll_eos = mean_nll_eos,
        .mean_cosine_similarity = mean_cosine_similarity,
        .elapsed_secs = @as(f64, @floatFromInt(elapsed_ns)) / 1e9,
    };
}

const SweepCaptureRow = struct {
    arm: loop_spec.SweepArm,
    think: bool,
    summary: CaptureSummary,
};

const SweepCompareRow = struct {
    arm: loop_spec.SweepArm,
    think: bool,
    summary: CompareSummary,
};

fn writeCaptureSweepJson(io: std.Io, out_dir: []const u8, opts: Options, rows: []const SweepCaptureRow) !void {
    try io_util.makeDirPath(io, out_dir);
    var dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dir.close(io);
    var f = try dir.createFile(io, "sweep.json.tmp", .{});
    var closed = false;
    defer if (!closed) f.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    const w = &fw.interface;
    try w.writeAll("{\n  \"schema\": \"mlx-serve-kld-loop-sweep-v1\",\n  \"command\": \"capture\",\n  \"model\": ");
    try fixture_mod.writeJsonString(w, opts.model_dir);
    try w.writeAll(",\n  \"prompts\": ");
    try fixture_mod.writeJsonString(w, opts.prompts);
    try w.print(",\n  \"tokens\": {d},\n  \"no_logits\": {s},\n  \"arms\": [\n", .{
        opts.tokens,
        if (opts.no_logits) "true" else "false",
    });
    for (rows, 0..) |r, i| {
        try w.writeAll("    {\"label\": ");
        try fixture_mod.writeJsonString(w, r.arm.label);
        try w.print(", \"depth\": {d}, \"cd_omega\": {d}, \"cd_ref\": ", .{ r.arm.depth, r.arm.cd_omega });
        try fixture_mod.writeJsonString(w, @tagName(r.arm.cd_ref));
        try w.print(", \"exit_cos\": {d}, \"think\": {s}, \"prompts\": {d}, \"positions\": {d}, \"self_ppl\": {d}, \"self_nll\": {d}, \"entropy_nats\": {d}, \"elapsed_secs\": {d}}}", .{
            r.arm.exit_cos,
            if (r.think) "true" else "false",
            r.summary.prompts,
            r.summary.positions,
            r.summary.self_ppl,
            r.summary.mean_nll,
            r.summary.mean_entropy,
            r.summary.elapsed_secs,
        });
        if (i + 1 < rows.len) try w.writeAll(",");
        try w.writeAll("\n");
    }
    try w.writeAll("  ]\n}\n");
    try w.flush();
    f.close(io);
    closed = true;
    try dir.rename("sweep.json.tmp", dir, "sweep.json", io);
}

fn writeCompareSweepJson(io: std.Io, path: []const u8, opts: Options, rows: []const SweepCompareRow) !void {
    if (std.fs.path.dirname(path)) |parent| if (parent.len > 0) try io_util.makeDirPath(io, parent);
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = std.fmt.bufPrint(&tmp_buf, "{s}.tmp", .{path}) catch return error.KldPathTooLong;
    var f = try std.Io.Dir.cwd().createFile(io, tmp_path, .{});
    var closed = false;
    defer if (!closed) f.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var fw = f.writer(io, &buf);
    const w = &fw.interface;
    try w.writeAll("{\n  \"schema\": \"mlx-serve-kld-loop-sweep-v1\",\n  \"command\": \"compare\",\n  \"model\": ");
    try fixture_mod.writeJsonString(w, opts.model_dir);
    try w.writeAll(",\n  \"fixture\": ");
    try fixture_mod.writeJsonString(w, opts.fixture);
    try w.writeAll(",\n  \"arms\": [\n");
    for (rows, 0..) |r, i| {
        try w.writeAll("    {\"label\": ");
        try fixture_mod.writeJsonString(w, r.arm.label);
        try w.print(", \"depth\": {d}, \"cd_omega\": {d}, \"cd_ref\": ", .{ r.arm.depth, r.arm.cd_omega });
        try fixture_mod.writeJsonString(w, @tagName(r.arm.cd_ref));
        try w.print(", \"exit_cos\": {d}, \"think\": {s}, \"prompts\": {d}, \"positions\": {d}, \"mean_kld\": {d}, \"mean_top1\": {d}, \"mean_nll\": {d}, \"mean_kld_to_eos\": {d}, \"mean_top1_to_eos\": {d}, \"mean_nll_to_eos\": {d}, \"mean_cosine_similarity\": {d}, \"elapsed_secs\": {d}}}", .{
            r.arm.exit_cos,
            if (r.think) "true" else "false",
            r.summary.prompts,
            r.summary.positions,
            r.summary.mean_kld,
            r.summary.mean_top1,
            r.summary.mean_nll,
            r.summary.mean_kld_eos,
            r.summary.mean_top1_eos,
            r.summary.mean_nll_eos,
            r.summary.mean_cosine_similarity,
            r.summary.elapsed_secs,
        });
        if (i + 1 < rows.len) try w.writeAll(",");
        try w.writeAll("\n");
    }
    try w.writeAll("  ]\n}\n");
    try w.flush();
    f.close(io);
    closed = true;
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

pub fn runLoopSweep(io: std.Io, allocator: std.mem.Allocator, loaded: *Loaded, opts: Options, sweep: *const loop_spec.SweepList, out: *Out) !void {
    switch (opts.command) {
        .capture => {
            var rows: std.ArrayList(SweepCaptureRow) = .empty;
            defer rows.deinit(allocator);
            for (sweep.items, 0..) |arm, idx| {
                try offline.setLoopArm(allocator, &loaded.xfm, &loaded.config, arm);
                var arm_opts = opts;
                arm_opts.label = arm.label;
                if (arm.think) |th| arm_opts.think = th;
                const arm_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.out_dir, arm.label });
                defer allocator.free(arm_dir);
                arm_opts.out_dir = arm_dir;
                var arm_hidden: ?[]u8 = null;
                defer if (arm_hidden) |p| allocator.free(p);
                if (opts.hidden_out.len > 0) {
                    arm_hidden = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ opts.hidden_out, arm.label });
                    arm_opts.hidden_out = arm_hidden.?;
                }
                out.print("\n[kld] sweep {d}/{d} {s} (d={d}, cd_omega={d:.2}, cd_ref={s}, think={s})\n", .{
                    idx + 1,
                    sweep.items.len,
                    arm.label,
                    arm.depth,
                    arm.cd_omega,
                    @tagName(arm.cd_ref),
                    if (kldThinking(arm_opts)) "on" else "off",
                });
                const summary = try runCaptureSummary(io, allocator, loaded, arm_opts, out);
                try rows.append(allocator, .{ .arm = arm, .think = kldThinking(arm_opts), .summary = summary });
                try writeCaptureSweepJson(io, opts.out_dir, opts, rows.items);
            }
            out.print("\n| {s:<22} | {s:>2} | {s:>8} | {s:<5} | {s:>10} | {s:>10} | {s:>14} | {s:>8} |\n", .{
                "Arm", "d", "cd_omega", "ref", "Self-PPL", "Self-NLL", "Entropy (nats)", "Time (s)",
            });
            out.print("| {s:-<22} | {s:->2} | {s:->8} | {s:-<5} | {s:->10} | {s:->10} | {s:->14} | {s:->8} |\n", .{
                "", "", "", "", "", "", "", "",
            });
            for (rows.items) |r| {
                out.print("| {s:<22} | {d:>2} | {d:>8.2} | {s:<5} | {d:>10.5} | {d:>10.5} | {d:>14.5} | {d:>8.1} |\n", .{
                    r.arm.label,
                    r.arm.depth,
                    r.arm.cd_omega,
                    if (r.arm.depth >= 2 and r.arm.cd_omega > 0) @tagName(r.arm.cd_ref) else "-",
                    r.summary.self_ppl,
                    r.summary.mean_nll,
                    r.summary.mean_entropy,
                    r.summary.elapsed_secs,
                });
            }
        },
        .compare => {
            var rows: std.ArrayList(SweepCompareRow) = .empty;
            defer rows.deinit(allocator);
            const sweep_json_path: ?[]u8 = if (opts.out_dir.len > 0)
                try std.fmt.allocPrint(allocator, "{s}/sweep.json", .{opts.out_dir})
            else if (opts.json_out.len > 0)
                try allocator.dupe(u8, opts.json_out)
            else
                null;
            defer if (sweep_json_path) |p| allocator.free(p);
            if (opts.out_dir.len > 0) try io_util.makeDirPath(io, opts.out_dir);
            for (sweep.items, 0..) |arm, idx| {
                try offline.setLoopArm(allocator, &loaded.xfm, &loaded.config, arm);
                var arm_opts = opts;
                arm_opts.label = arm.label;
                if (arm.think) |th| arm_opts.think = th;
                var arm_json_buf: ?[]u8 = null;
                defer if (arm_json_buf) |p| allocator.free(p);
                if (opts.out_dir.len > 0) {
                    arm_json_buf = try std.fmt.allocPrint(allocator, "{s}/{s}.json", .{ opts.out_dir, arm.label });
                    arm_opts.json_out = arm_json_buf.?;
                } else {
                    arm_opts.json_out = "";
                }
                out.print("\n[kld] sweep {d}/{d} {s} (d={d}, cd_omega={d:.2}, cd_ref={s}, think={s})\n", .{
                    idx + 1,
                    sweep.items.len,
                    arm.label,
                    arm.depth,
                    arm.cd_omega,
                    @tagName(arm.cd_ref),
                    if (kldThinking(arm_opts)) "on" else "off",
                });
                const summary = try runCompareSummary(io, allocator, loaded, arm_opts, out);
                try rows.append(allocator, .{ .arm = arm, .think = kldThinking(arm_opts), .summary = summary });
                if (sweep_json_path) |p| try writeCompareSweepJson(io, p, opts, rows.items);
            }
            out.print("\n| {s:<22} | {s:>2} | {s:>8} | {s:<5} | {s:>10} | {s:>8} | {s:>10} | {s:>10} | {s:>8} |\n", .{
                "Arm", "d", "cd_omega", "ref", "KLD", "top1", "NLL", "to-EOS KLD", "Time (s)",
            });
            out.print("| {s:-<22} | {s:->2} | {s:->8} | {s:-<5} | {s:->10} | {s:->8} | {s:->10} | {s:->10} | {s:->8} |\n", .{
                "", "", "", "", "", "", "", "", "",
            });
            for (rows.items) |r| {
                out.print("| {s:<22} | {d:>2} | {d:>8.2} | {s:<5} | {d:>10.6} | {d:>8.4} | {d:>10.6} | {d:>10.6} | {d:>8.1} |\n", .{
                    r.arm.label,
                    r.arm.depth,
                    r.arm.cd_omega,
                    if (r.arm.depth >= 2 and r.arm.cd_omega > 0) @tagName(r.arm.cd_ref) else "-",
                    r.summary.mean_kld,
                    r.summary.mean_top1,
                    r.summary.mean_nll,
                    r.summary.mean_kld_eos,
                    r.summary.elapsed_secs,
                });
            }
        },
    }
}

/// What a bad --fixture (compare) or --prompts (capture) says, found before the model loads; null when both read.
fn inputRefusal(allocator: std.mem.Allocator, io: std.Io, opts: Options, buf: []u8) ?[]const u8 {
    switch (opts.command) {
        .compare => {
            var base = fixture_mod.readBaseline(allocator, io, opts.fixture) catch |err|
                return std.fmt.bufPrint(buf, "--fixture {s}: {s}", .{ opts.fixture, cli_error.describe(err) }) catch "--fixture: unreadable";
            base.deinit();
        },
        .capture => {
            var prompts = fixture_mod.loadPrompts(allocator, io, opts.prompts, opts.limit) catch |err|
                return std.fmt.bufPrint(buf, "--prompts {s}: {s}", .{ opts.prompts, cli_error.describe(err) }) catch "--prompts: unreadable";
            prompts.deinit();
        },
    }
    return null;
}

pub fn cmdKld(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    var out: Out = .{};
    var opts = parseArgs(args) catch |err| {
        out.print("sushi kld: {s}\n\n{s}", .{ cli_error.describe(err), USAGE });
        std.process.exit(1);
    };
    if (opts.help) {
        out.print("{s}", .{USAGE});
        return;
    }
    if (opts.ssd_budget_bytes > 0) log.warnYellow("warning: --ssd-budget-gb is an alias for --weight-budget-gb; prefer --weight-budget-gb");
    if (opts.pick_tolerance > 0) log.warnYellow("warning: --expert-pick-tolerance is deprecated; prefer --expert-cache-bias <off|verylow|low|medium|high|max|auto|0..2>");
    if (@import("lora_spec.zig").comboRefusal(opts.lora, opts.loop)) |why| {
        log.err("sushi kld: {s}\n", .{why});
        std.process.exit(1);
    }
    if (loopComboRefusal(opts.loop)) |why| {
        log.err("sushi kld: {s}\n", .{why});
        std.process.exit(1);
    }
    if (loopSweepRefusal(opts)) |why| {
        log.err("sushi kld: {s}\n", .{why});
        std.process.exit(1);
    }
    var sweep_opt: ?loop_spec.SweepList = null;
    defer if (sweep_opt) |*sw| sw.deinit();
    if (opts.loop_sweep_len > 0) {
        sweep_opt = loop_spec.loadSweepSpecs(allocator, io, opts.loopSweepSpecs()) catch |err| {
            log.err("sushi kld: {s}\n", .{cli_error.describe(err)});
            std.process.exit(1);
        };
    }
    if (opts.command == .capture) if (hidden_capture.envPath()) |dir| {
        opts.hidden_out = dir;
        log.info("[kld] {s}: appending every prompt forward's block boundaries to {s}\n", .{ hidden_capture.ENV_VAR, dir });
    };
    if (opts.command == .capture) if (@import("imatrix.zig").envPath()) |path| {
        opts.imatrix_out = path;
    };
    if (opts.layer_major and opts.command == .capture) {
        if (opts.wired_mode) |mode| wired_pin.setMode(mode);
        if (try offline.tryRun(allocator, io, opts, &out)) return;
    }
    var refusal_buf: [1024]u8 = undefined;
    if (inputRefusal(allocator, io, opts, &refusal_buf)) |why| {
        log.err("sushi kld: {s}\n", .{why});
        std.process.exit(1);
    }
    if (opts.wired_mode) |m| wired_pin.setMode(m);
    if (try offline.tryRun(allocator, io, opts, &out)) return;
    if (opts.layer_major) return error.LayerMajorNeedsNativeGlmTeacher;
    expert_plan.shared().pick_tolerance = opts.pick_tolerance;
    if (opts.cache_bias) |b| @import("model_settings.zig").shared().expert_cache_bias_flag = b;
    if (opts.wired_margin_bytes) |b| server_state.shared().wired_margin_flag_bytes = b;
    var margin_buf: [512]u8 = undefined;
    const margin_refusal: ?[]const u8 = if (comptime split.call_model_load_billing_extern)
        mlb_kld_call.kldWiredMarginRefusal(&margin_buf)
    else blk: {
        var tmp: [kldMlbBackend().billing_machine.WIRED_MARGIN_REFUSAL_MAX]u8 = undefined;
        const why = kldMlbBackend().billing_machine.wiredMarginRefusal(&tmp, kldMlbBackend().billing_machine.ceilingNow()) orelse break :blk null;
        const n = @min(why.len, margin_buf.len);
        @memcpy(margin_buf[0..n], why[0..n]);
        break :blk margin_buf[0..n];
    };
    if (margin_refusal) |why| {
        log.err("sushi kld: {s}\n", .{why});
        std.process.exit(1);
    }
    const load_opts = if (sweep_opt) |*sw| sweepLoadOptions(opts, sw) else opts;
    const loaded = try loadModel(io, allocator, load_opts);
    defer loaded.deinit();
    if (sweep_opt) |*sw| {
        try runLoopSweep(io, allocator, loaded, opts, sw, &out);
        return;
    }
    switch (opts.command) {
        .capture => try runCapture(io, allocator, loaded, opts, &out),
        .compare => try runCompare(io, allocator, loaded, opts, &out),
    }
}

/// A teacher capture routes exactly: a lossy pick the model's settings carry is dropped, and the line says so.
fn exactTeacherLine(command: Command, config: *model_mod.ModelConfig) ?[]const u8 {
    if (command != .capture or !(config.overrides.expert_cache_bias orelse model_settings_mod.ExpertCacheBias.off).isActive()) return null;
    config.overrides.expert_cache_bias = null;
    return "[kld] capture routes exactly: model-settings expert_cache_bias is ignored";
}

test "kld: a capture ignores the lossy pick a model's settings carry and says so, a compare keeps it" {
    const saved = model_settings_mod.shared().expert_cache_bias_flag;
    defer model_settings_mod.shared().expert_cache_bias_flag = saved;
    model_settings_mod.shared().expert_cache_bias_flag = null;
    var config = model_mod.ModelConfig{ .overrides = .{ .expert_cache_bias = .{ .raw = 0.5 } } };
    try testing.expectEqualStrings("[kld] capture routes exactly: model-settings expert_cache_bias is ignored", exactTeacherLine(.capture, &config).?);
    try testing.expectEqual(@as(f32, 0), config.expertCacheBias());
    try testing.expect(exactTeacherLine(.capture, &config) == null);
    var student = model_mod.ModelConfig{ .overrides = .{ .expert_cache_bias = .{ .raw = 0.5 } } };
    try testing.expect(exactTeacherLine(.compare, &student) == null);
    try testing.expectEqual(@as(f32, 0.5), student.expertCacheBias());
}

test "kld: --help lists every flag the parser accepts" {
    for (value_flags) |row| try testing.expect(std.mem.indexOf(u8, USAGE, row[0]) != null);
    for ([_][]const u8{ "--no-template", "--mtp", "--no-mtp", "--layer-major", "--no-head-rows", "--loop", "--no-loop", "--loop-depth", "--loopcd-omega", "--loopcd-ref", "--loop-exit-cos", "--loop-sweep", "--no-logits", "--think", "--no-think" }) |name|
        try testing.expect(std.mem.indexOf(u8, USAGE, name) != null);
}

test "kld: --loop-sweep and --no-logits parsing, refusals, and single-load options" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const cap = try parseArgs(&.{
        "capture",      "--model",             "/m",           "--prompts",                              "standard4", "--out", "/o", "--no-logits", "--think",
        "--loop-sweep", "stock,loop2:d=2:w=0", "--loop-sweep", "loop3_cd015_first:d=3:w=0.15:ref=first",
    });
    try testing.expect(cap.no_logits);
    try testing.expectEqual(@as(usize, 2), cap.loop_sweep_len);
    try testing.expect(loopSweepRefusal(cap) == null);

    var sw = try loop_spec.loadSweepSpecs(a, io, cap.loopSweepSpecs());
    defer sw.deinit();
    const load_opts = sweepLoadOptions(cap, &sw);
    try testing.expect(load_opts.loop.enabled);
    try testing.expect(!load_opts.loop.no_loop);
    try testing.expectEqual(@as(?u32, 3), load_opts.loop.depth);
    try testing.expectEqual(@as(f32, 0), load_opts.loop.cd_omega);

    // --no-logits is refused on compare.
    try expectError(error.ConflictingFlags, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--no-logits" }));

    // Incompatible single-arm loop knobs with --loop-sweep are refused before loading.
    const bad_depth = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--loop-sweep", "stock,d=2", "--loop-depth", "2" });
    try testing.expect(loopSweepRefusal(bad_depth) != null);
    const bad_no_loop = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--loop-sweep", "stock,d=2", "--no-loop" });
    try testing.expect(loopSweepRefusal(bad_no_loop) != null);
    const bad_lm = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--layer-major", "--tokens", "1", "--loop-sweep", "stock" });
    try testing.expect(loopSweepRefusal(bad_lm) != null);

    // Stock-only sweep loads with no_loop=true so model-settings.json does not activate looping.
    const stock_only = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o", "--loop-sweep", "stock" });
    var sw_stock = try loop_spec.loadSweepSpecs(a, io, stock_only.loopSweepSpecs());
    defer sw_stock.deinit();
    const stock_load = sweepLoadOptions(stock_only, &sw_stock);
    try testing.expect(stock_load.loop.no_loop);
    try testing.expect(!stock_load.loop.enabled);
}

test "kld: --help states the wired margin range its parser takes" {
    const bills_machine = kldMlbBackend().billing_machine;
    const lo = model_settings_mod.wired_margin_gib_min;
    const hi = model_settings_mod.wired_margin_gib_max;
    try testing.expect(std.mem.indexOf(u8, USAGE, std.fmt.comptimePrint("integers {d}..{d})", .{ lo, hi })) != null);
    _ = try bills_machine.parseWiredMarginGib(std.fmt.comptimePrint("{d}", .{lo}));
    _ = try bills_machine.parseWiredMarginGib(std.fmt.comptimePrint("{d}", .{hi}));
    try expectError(error.InvalidWiredMargin, bills_machine.parseWiredMarginGib(std.fmt.comptimePrint("{d}", .{hi + 1})));
}

const sample_buckets: fixture_mod.MassBuckets = .{
    .confident = .{ .positions = 4, .top1 = 3, .kld_sum = 1.0, .nll_sum = 3.0, .worst_kld = 0.5 },
    .uncertain = .{ .positions = 2, .top1 = 1, .kld_sum = 3.0, .nll_sum = 5.0, .worst_kld = 2.5 },
};

test "kld: compare JSON adds the teacher-mass bucket fields without touching the existing ones" {
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeMassBucketFields(&w, sample_buckets);
    try testing.expectEqualStrings(
        "\"confident_positions\": 4, \"confident_mean_kld\": 0.25, \"confident_mean_top1\": 0.75, \"confident_mean_nll\": 0.75, \"confident_worst_kld\": 0.5, " ++
            "\"uncertain_positions\": 2, \"uncertain_mean_kld\": 1.5, \"uncertain_mean_top1\": 0.5, \"uncertain_mean_nll\": 2.5, \"uncertain_worst_kld\": 2.5, \"worst_kld\": 2.5",
        w.buffered(),
    );
}

test "kld: the teacher-mass summary line names both buckets and the worst row, apart from the mean KLD lines" {
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeMassBucketLine(&w, "arm", sample_buckets);
    try testing.expectEqualStrings(
        "[kld] arm: teacher top-256 mass >= 0.995 confident=4 KLD=0.250000000 top1=0.750000 NLL=0.750000000 " ++
            "uncertain=2 KLD=1.500000000 top1=0.500000 NLL=2.500000000 worst_kld=2.500000000\n",
        w.buffered(),
    );
}

test "kld: printing the teacher-mass summary takes any label length" {
    const label = try testing.allocator.alloc(u8, 5000);
    defer testing.allocator.free(label);
    @memset(label, 'x');
    var out: Out = .{ .silent = true };
    try printMassBuckets(testing.allocator, &out, label, sample_buckets);
}

test "kld: compare memory report serializes aggregate MLX byte counters" {
    const report = MemoryReport{
        .model_active_bytes = 11_000,
        .peak_active_bytes = 22_000,
        .final_active_bytes = 13_000,
        .final_cache_bytes = 4_000,
    };
    var buf: [256]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try writeMemoryReportFields(&w, report);
    try testing.expectEqualStrings(
        "\"model_active_bytes\":11000,\"peak_active_bytes\":22000,\"final_active_bytes\":13000,\"final_cache_bytes\":4000",
        w.buffered(),
    );
}

test "kld: the argument parser reads every flag and refuses an unknown one" {
    const capture = try parseArgs(&.{
        "capture",
        "--model",
        "/models/pack",
        "--prompts",
        "/fixtures/teacher",
        "--out",
        "/out/run",
        "--tokens",
        "32",
        "--top-k",
        "5",
        "--label",
        "run-a",
        "--limit",
        "3",
        "--no-template",
        "--ctx-size",
        "8192",
        "--kv-quant",
        "8",
        "--ssd-budget-gb",
        "94",
        "--no-mtp",
    });
    try testing.expectEqual(Command.capture, capture.command);
    try testing.expectEqualStrings("/models/pack", capture.model_dir);
    try testing.expectEqualStrings("/fixtures/teacher", capture.prompts);
    try testing.expectEqualStrings("/out/run", capture.out_dir);
    try testing.expectEqual(@as(u32, 32), capture.tokens);
    try testing.expectEqual(@as(u32, 5), capture.top_k);
    try testing.expectEqualStrings("run-a", capture.label);
    try testing.expectEqual(@as(u32, 3), capture.limit);
    try testing.expect(capture.no_template);
    try testing.expectEqual(@as(u32, 8192), capture.ctx_size);
    try testing.expectEqual(@as(u8, 8), capture.kv_quant_config.bits);
    try testing.expectEqual(@as(u64, 94) << 30, capture.ssd_budget_bytes);
    try testing.expect(capture.mtp == false);

    const compare = try parseArgs(&.{ "compare", "--model", "/models/pack", "--fixture", "/fixtures/teacher", "--json", "/tmp/out.json" });
    try testing.expectEqual(Command.compare, compare.command);
    try testing.expectEqualStrings("/fixtures/teacher", compare.fixture);
    try testing.expectEqualStrings("/tmp/out.json", compare.json_out);
    try testing.expect(compare.mtp == null);
    try testing.expectEqual(@as(u32, 64), compare.tokens);
    const with_mtp = try parseArgs(&.{ "compare", "--model", "/models/pack", "--fixture", "/fixtures/teacher", "--mtp" });
    try testing.expect(with_mtp.mtp == true);
    try expectError(error.ConflictingFlags, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--mtp", "--no-mtp" }));
    try expectError(error.ConflictingFlags, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--no-mtp", "--mtp" }));

    const routed = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-pick-tolerance", "0.3", "--wired-margin-gib", "5" });
    try testing.expectEqual(@as(f32, 0.3), routed.pick_tolerance);
    const biased = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "0.2" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .{ .raw = 0.2 }), biased.cache_bias);
    const preset_verylow = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "verylow" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .{ .preset = .verylow }), preset_verylow.cache_bias);
    const preset_biased = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "medium" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .{ .preset = .medium }), preset_biased.cache_bias);
    const omitted_bias = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, null), omitted_bias.cache_bias);
    const explicit_off = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "off" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .off), explicit_off.cache_bias);
    const explicit_zero = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "0" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .off), explicit_zero.cache_bias);
    // Explicit `--expert-cache-bias off` sets the launch flag and overrides a saved model-settings preset.
    {
        const saved = model_settings_mod.shared().expert_cache_bias_flag;
        defer model_settings_mod.shared().expert_cache_bias_flag = saved;
        model_settings_mod.shared().expert_cache_bias_flag = null;
        if (explicit_off.cache_bias) |b| model_settings_mod.shared().expert_cache_bias_flag = b;
        const cfg = model_mod.ModelConfig{ .model_type = "deepseek_v41", .expert_layout = .trellis_k4, .overrides = .{ .expert_cache_bias = .{ .preset = .medium } } };
        try testing.expectEqual(@as(f32, 0), cfg.effectiveExpertCacheBias());
    }
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "med" }));
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-cache-bias", "2.5" }));
    try expectError(error.TeacherMustBeLossless, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--expert-cache-bias", "0.2" }));
    try expectError(error.TeacherMustBeLossless, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--expert-cache-bias", "low" }));
    const off_capture = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--expert-cache-bias", "off" });
    try testing.expectEqual(@as(?model_settings_mod.ExpertCacheBias, .off), off_capture.cache_bias);
    try testing.expectEqual(@as(?u64, 5 << 30), routed.wired_margin_bytes);
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--expert-pick-tolerance", "0.7" }));
    try testing.expectEqual(@as(?u64, 0), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired-margin-gib", "0" })).wired_margin_bytes);
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired-margin-gib", "33" }));
    try testing.expectEqual(@as(?wired_pin.Mode, null), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" })).wired_mode);
    try testing.expectEqual(@as(?wired_pin.Mode, .auto), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired", "auto" })).wired_mode);
    try testing.expectEqual(@as(?wired_pin.Mode, .on), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired", "on" })).wired_mode);
    try testing.expectEqual(@as(?wired_pin.Mode, .off), (try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--wired", "off" })).wired_mode);
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired", "max" }));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--wired" }));

    try expectError(error.TeacherMustBeLossless, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--expert-pick-tolerance", "0.3" }));
    const exact_capture = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--expert-pick-tolerance", "0" });
    try testing.expectEqual(@as(f32, 0), exact_capture.pick_tolerance);

    try expectError(error.UnknownFlag, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--nope" }));
    try expectError(error.UnknownFlag, parseArgs(&.{ "capture", "--model=/m" }));
    try expectError(error.UnknownSubcommand, parseArgs(&.{"replay"}));
    try expectError(error.MissingSubcommand, parseArgs(&.{}));
    try expectError(error.MissingFlagValue, parseArgs(&.{ "compare", "--model" }));
    try expectError(error.BadFlagValue, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--tokens", "zero" }));
    try expectError(error.BadFlagValue, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--kv-quant", "3" }));
    try expectError(error.BadFlagValue, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--qwen-gdn", "fp32" }));
    try expectError(error.MissingModel, parseArgs(&.{ "capture", "--prompts", "/p", "--out", "/o" }));
    try expectError(error.MissingPrompts, parseArgs(&.{ "capture", "--model", "/m", "--out", "/o" }));
    try expectError(error.MissingOut, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p" }));
    try expectError(error.MissingFixture, parseArgs(&.{ "compare", "--model", "/m" }));
    try testing.expect((try parseArgs(&.{ "capture", "--help" })).help);
}

test "kld: an unflagged capture keeps a full-width teacher KV, never the serving kv8 default" {
    const capture = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o" });
    try testing.expectEqual(trunk.KVQuantConfig.dense, capture.kv_quant_config);
    try testing.expect(trunk.KVQuantConfig.engine_default.isQuant());
    try testing.expectEqualStrings("bf16", kvCacheFormat(capture.kv_quant_config));
    try testing.expect(capture.qwen_gdn_f32);
}

test "kld: --qwen-gdn 16 stores the GDN state in bf16, 32 is the default width" {
    const narrow = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--qwen-gdn", "16" });
    try testing.expect(!narrow.qwen_gdn_f32);
    const wide = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--qwen-gdn", "32" });
    try testing.expect(wide.qwen_gdn_f32);
}

test "kld: --ssd-prefetch is an integer 0..100" {
    try testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, null), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" })).ssd_prefetch);
    for ([_][]const u8{ "0", "65", "100" }) |ok| {
        const o = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--ssd-prefetch", ok });
        try testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, .{ .pct = try std.fmt.parseInt(u8, ok, 10) }), o.ssd_prefetch);
    }
    try testing.expectEqual(@as(?@import("model_settings.zig").SsdPrefetchMode, .auto), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--ssd-prefetch", "auto" })).ssd_prefetch);
    for ([_][]const u8{ "101", "-1", "abc", "auto65", "" }) |bad|
        try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--ssd-prefetch", bad }));
}

test "kld: --drop-expert is a student-side multiple of 8, and a capture refuses it because the teacher is exact" {
    const cmp = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--drop-expert", "16" });
    try testing.expectEqual(@as(u16, 16), cmp.drop_expert);
    try testing.expectEqual(@as(u16, 0), (try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" })).drop_expert);
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--drop-expert", "12" }));
    try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--drop-expert", "many" }));
    try expectError(error.TeacherMustBeLossless, parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--drop-expert", "8" }));
}

test "kld: kvCacheFormat names the effective KV width" {
    try testing.expectEqualStrings("bf16", kvCacheFormat(trunk.KVQuantConfig.dense));
    try testing.expectEqualStrings("affine4", kvCacheFormat(trunk.KVQuantConfig.affine(4)));
    try testing.expectEqualStrings("affine6", kvCacheFormat(trunk.KVQuantConfig.affine(6)));
    try testing.expectEqualStrings("affine8", kvCacheFormat(trunk.KVQuantConfig.affine(8)));
}

test "kld records the budget that shaped the load, never the raw flag" {
    const GiB: u64 = 1 << 30;
    var moe = model_mod.ModelConfig{ .model_type = "not_a_served_arch" };
    try testing.expectEqual(@as(u64, 0), capturedSsdBudgetGb(&moe, 60 * GiB));
    moe.expert_ssd_budget_bytes = 60 * GiB;
    try testing.expectEqual(@as(u64, 0), capturedSsdBudgetGb(&moe, 60 * GiB));

    var q4 = model_mod.ModelConfig{ .model_type = "not_a_served_arch", .expert_streaming = true };
    q4.expert_ssd_budget_bytes = 60 * GiB;
    try testing.expectEqual(@as(u64, 60), capturedSsdBudgetGb(&q4, 0));
    q4.expert_ssd_budget_bytes = 0;
    try testing.expectEqual(@as(u64, 48), capturedSsdBudgetGb(&q4, 48 * GiB));
}

test "kld: a streamed load with no flag and no setting takes serve's RAM default on every tier" {
    const mlb = kldMlbBackend();
    const streaming_budget = mlb.billing_budget;
    const bills_machine = mlb.billing_machine;
    const load_streaming = mlb.load_streaming;
    const fixture = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const io = testing.io;
    var cfg = try model_parse.parseConfig(io, testing.allocator, fixture);
    defer cfg.deinit(testing.allocator);
    try testing.expect(cfg.expertStreamingRequired());
    const none = streaming_budget.resolveSsdBudget(0, cfg.overrides.ssd_budget_gb, cfg.supportsExpertStreaming());
    for (std.enums.values(streaming_budget.RamTier)) |tier| {
        var serve_wait: bills_machine.SettleBudget = .{};
        var got_wait: bills_machine.SettleBudget = .{};
        const serve = load_streaming.ramDefaultFor(io, testing.allocator, &cfg, fixture, tier, false, 0, &serve_wait);
        const got = try load_streaming.withRamDefault(io, testing.allocator, &cfg, fixture, none, tier, false, 0, &got_wait);
        try testing.expectEqual(streaming_budget.SsdBudgetOrigin.ram_default, got.origin);
        try testing.expectEqual(serve.bytes, got.bytes);
        try testing.expectEqual(serve.wired_limit_mb, got.wired_limit_mb);
        // A big tier is resident unless this box's own limits stepped it down, which the default says.
        if (tier != .gb96 and tier != .gb128) try testing.expect(serve.resident or serve.bound_by.len > 0);
    }
    var none_wait: bills_machine.SettleBudget = .{};
    try expectError(error.ExpertStreamingRequired, load_streaming.withRamDefault(io, testing.allocator, &cfg, fixture, none, null, false, 0, &none_wait));
}

test {
    _ = offline;
}

test "kld: a missing fixture or prompt source is found before any model loads" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var buf: [1024]u8 = undefined;
    const compare = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/no/such/fixture" });
    const why = inputRefusal(testing.allocator, io, compare, &buf).?;
    try testing.expect(std.mem.indexOf(u8, why, "--fixture /no/such/fixture") != null);
    try testing.expect(std.mem.indexOf(u8, why, "baseline.json") != null);
    const capture = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/no/such/prompts", "--out", "/o" });
    const why_prompts = inputRefusal(testing.allocator, io, capture, &buf).?;
    try testing.expect(std.mem.indexOf(u8, why_prompts, "--prompts /no/such/prompts") != null);
    const bundled = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "standard4", "--out", "/o" });
    try testing.expect(inputRefusal(testing.allocator, io, bundled, &buf) == null);
}

test "kld: ropeOf names the RoPE a model runs under and what overrode it" {
    defer model_parse.setConfigOverrides(null);
    var yarn = model_mod.ModelConfig{ .max_position_embeddings = 524_288, .rope_yarn = true, .yarn_factor = 2, .yarn_orig_max_pos = 262_144, .overrides = .{ .yarn_factor = 2 } };
    const native = model_mod.ModelConfig{ .max_position_embeddings = 262_144 };

    const stamped = ropeOf(&yarn);
    try testing.expect(stamped.yarn);
    try testing.expectEqual(@as(f32, 2), stamped.factor);
    try testing.expectEqual(@as(u32, 262_144), stamped.original);
    try testing.expectEqual(@as(u32, 524_288), stamped.window);
    try testing.expectEqual(fixture_mod.Rope.Source.model_settings, stamped.source);

    const plain = ropeOf(&native);
    try testing.expect(!plain.yarn);
    try testing.expectEqual(@as(f32, 1), plain.factor);
    try testing.expectEqual(@as(u32, 262_144), plain.original);
    try testing.expectEqual(fixture_mod.Rope.Source.none, plain.source);

    const native_override_cfg = model_mod.ModelConfig{ .max_position_embeddings = 262_144, .overrides = .{ .yarn_factor = 1 } };
    const native_override = ropeOf(&native_override_cfg);
    try testing.expect(!native_override.yarn);
    try testing.expectEqual(@as(f32, 1), native_override.factor);
    try testing.expectEqual(@as(u32, 262_144), native_override.original);
    try testing.expectEqual(@as(u32, 262_144), native_override.window);
    try testing.expectEqual(fixture_mod.Rope.Source.model_settings, native_override.source);
    var rbuf: [160]u8 = undefined;
    try testing.expectEqualStrings("native, window 262144 [override: yarn_factor]", native_override.text(&rbuf));

    model_parse.setConfigOverrides("{}");
    try testing.expectEqual(fixture_mod.Rope.Source.both, ropeOf(&yarn).source);
    try testing.expectEqual(fixture_mod.Rope.Source.launch_flag, ropeOf(&native).source);
}

test "kld: a capture and a compare run on the cut Qwen pack, each pass bound at the rows it writes (QWEN4_TEST_MODEL)" {
    try mlx.requireGpu();
    const t = std.testing;
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    // Earlier tests in the shared `test-load` binary may already have latched the process-wide TF32 flag;
    // isolate this test's `SUSHI_ENABLE_TF32` / `MLX_ENABLE_TF32` and Cooler TF32 reading so capture runs with TF32 off and restores state.
    const matmul = @import("tensor/matmul.zig");
    const saved_canon = if (std.c.getenv("SUSHI_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_canon) |v| {
        _ = setenv("SUSHI_ENABLE_TF32", v, 1);
        t.allocator.free(v);
    } else {
        _ = unsetenv("SUSHI_ENABLE_TF32");
    };
    const saved_legacy = if (std.c.getenv("MLX_ENABLE_TF32")) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
    defer if (saved_legacy) |v| {
        _ = setenv("MLX_ENABLE_TF32", v, 1);
        t.allocator.free(v);
    } else {
        _ = unsetenv("MLX_ENABLE_TF32");
    };
    const saved_tf32 = matmul.testPtrs().tf32_known.*;
    const saved_test_tf32 = matmul.testPtrs().mlx_tf32_for_test.*;
    defer {
        matmul.testPtrs().mlx_tf32_for_test.* = saved_test_tf32;
        matmul.cacheTf32ForTest(saved_tf32);
    }
    _ = unsetenv("SUSHI_ENABLE_TF32");
    _ = unsetenv("MLX_ENABLE_TF32");
    matmul.testPtrs().mlx_tf32_for_test.* = false;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(t.io, &buf)];
    const base = try std.fmt.allocPrint(t.allocator, "{s}/base", .{root});
    defer t.allocator.free(base);
    const cmp = try std.fmt.allocPrint(t.allocator, "{s}/cmp", .{root});
    defer t.allocator.free(cmp);
    var out = Out{ .silent = true };
    {
        const opts = Options{ .model_dir = dir, .prompts = "standard4", .out_dir = base, .tokens = 4, .limit = 1 };
        const l = try loadModel(t.io, t.allocator, opts);
        defer l.deinit();
        try runCapture(t.io, t.allocator, l, opts, &out);
    }
    {
        const opts = Options{ .command = .compare, .model_dir = dir, .fixture = base, .out_dir = cmp, .limit = 1 };
        const l = try loadModel(t.io, t.allocator, opts);
        defer l.deinit();
        try runCompare(t.io, t.allocator, l, opts, &out);
    }
}

test "kld load: an --ctx-size above the model's window is refused by name before anything loads" {
    const t = std.testing;
    const reg = @import("module_root").arch_registry_test;
    const fx = if (comptime @hasDecl(reg, "Fixtures")) reg.Fixtures("qwen4") else struct {};
    if (!@hasDecl(fx, "shipped")) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fx.shipped });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const opts = Options{ .model_dir = root, .prompts = "standard4", .out_dir = "/nonexistent/out", .ctx_size = 100_000_000 };
    try expectError(error.ContextSizeAboveWindow, loadModel(io, t.allocator, opts));
}

// refused by name, ArchitectureUnsupported). A config-only folder shows which question the load asks first.
test "kld load: an unserved architecture is refused by name before anything loads" {
    const t = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const src = @embedFile("fixtures/model-configs/qwen4_exp.json");
    const body = try std.mem.replaceOwned(u8, t.allocator, src, "qwen4_exp", "llama");
    defer t.allocator.free(body);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const opts = Options{ .model_dir = root, .prompts = "standard4", .out_dir = "/nonexistent/out" };
    try expectError(error.ArchitectureUnsupported, loadModel(io, t.allocator, opts));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "kld load: an --ctx-size above a saved max_kv_tokens is refused by name before anything loads" {
    const t = std.testing;
    const reg = @import("module_root").arch_registry_test;
    const fx = if (comptime @hasDecl(reg, "Fixtures")) reg.Fixtures("qwen4") else struct {};
    if (!@hasDecl(fx, "shipped")) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fx.shipped });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    const home = try std.fmt.allocPrint(t.allocator, "{s}/home", .{root});
    defer t.allocator.free(home);
    const settings_dir = try std.fmt.allocPrint(t.allocator, "{s}/.sushi", .{home});
    defer t.allocator.free(settings_dir);
    try io_util.makeDirPath(io, settings_dir);
    const settings = try std.fmt.allocPrint(t.allocator, "{{\"{s}\":{{\"max_kv_tokens\":1024}}}}", .{root});
    defer t.allocator.free(settings);
    try tmp.dir.writeFile(io, .{ .sub_path = "home/.sushi/model-settings.json", .data = settings });

    var old_buf: [std.fs.max_path_bytes]u8 = undefined;
    const old = std.c.getenv("HOME");
    var had_home = false;
    if (old) |v| {
        const s = std.mem.span(v);
        @memcpy(old_buf[0..s.len], s);
        old_buf[s.len] = 0;
        had_home = true;
    }
    const home_z = try t.allocator.allocSentinel(u8, home.len, 0);
    defer t.allocator.free(home_z);
    @memcpy(home_z[0..home.len], home);
    _ = setenv("HOME", home_z.ptr, 1);
    defer if (had_home) {
        _ = setenv("HOME", @ptrCast(&old_buf), 1);
    } else {
        _ = unsetenv("HOME");
    };

    const opts = Options{ .model_dir = root, .prompts = "standard4", .out_dir = "/nonexistent/out", .ctx_size = 4096 };
    try expectError(error.ContextSizeAboveKvTokens, loadModel(io, t.allocator, opts));
}

test "kld: --memory-budget-gb and --weight-budget-gb compose, keep --ssd-budget-gb alias, and reject duplicates or W > M" {
    const GiB: u64 = 1 << 30;
    const o1 = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "46" });
    try testing.expectEqual(@as(u32, 460), o1.memory_budget_tenths);
    try testing.expectEqual(@as(u64, 46) * GiB, o1.memory_budget_bytes);
    const o2 = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "45.5" });
    try testing.expectEqual(@as(u32, 455), o2.memory_budget_tenths);
    try testing.expectEqual((@as(u64, 455) * GiB) / 10, o2.memory_budget_bytes);
    const o3 = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--memory-budget-gb", "0.5" });
    try testing.expectEqual(@as(u32, 5), o3.memory_budget_tenths);
    const o4 = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "512.0" });
    try testing.expectEqual(@as(u32, 5120), o4.memory_budget_tenths);

    for ([_][]const u8{ "0", "0.0", "45.25", "45.", ".5", "-1", "512.1", "abc" }) |bad| {
        try expectError(error.BadFlagValue, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", bad }));
    }
    const dual = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "46", "--weight-budget-gb", "41.5" });
    try testing.expectEqual(@as(u32, 460), dual.memory_budget_tenths);
    try testing.expectEqual(@as(u32, 415), dual.weight_budget_tenths);
    const dual_alias = try parseArgs(&.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--ssd-budget-gb", "41", "--memory-budget-gb", "46" });
    try testing.expectEqual(@as(u32, 460), dual_alias.memory_budget_tenths);
    try testing.expectEqual(@as(u64, 41) * GiB, dual_alias.ssd_budget_bytes);

    try expectError(error.ConflictingBudgetFlags, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--weight-budget-gb", "42", "--ssd-budget-gb", "42" }));
    try expectError(error.WeightBudgetExceedsMemoryBudget, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "40", "--weight-budget-gb", "42" }));
    try expectError(error.WeightBudgetExceedsMemoryBudget, parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--memory-budget-gb", "40", "--ssd-budget-gb", "42" }));
}

test "kld: stampBaselineTf32 records tf32 state in baseline.json and preserves readBaseline" {
    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    try fixture_mod.writeBaseline(a, io, root, .{
        .label = "teacher",
        .model = "/m",
        .run = "teacher",
        .kv_cache_format = "bf16",
        .inference_profile = "greedy",
        .prompt_set = "standard4",
        .ssd_budget_gb = 0,
        .tokens_per_prompt = 4,
        .top_k = 10,
        .elapsed_secs = 0.1,
    }, &.{});
    try stampBaselineTf32(a, io, root, false);
    {
        const raw = try tmp.dir.readFileAlloc(io, "baseline.json", a, .limited(1 << 20));
        defer a.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try testing.expectEqual(false, parsed.value.object.get("tf32").?.bool);
    }
    var base = try fixture_mod.readBaseline(a, io, root);
    defer base.deinit();
    try testing.expectEqualStrings("teacher", base.label);
    try testing.expectEqualStrings("bf16", base.kv_cache_format);

    try stampBaselineTf32(a, io, root, true);
    {
        const raw = try tmp.dir.readFileAlloc(io, "baseline.json", a, .limited(1 << 20));
        defer a.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();
        try testing.expectEqual(true, parsed.value.object.get("tf32").?.bool);
    }
}

// ---- looped reasoning (--loop/--no-loop/--loop-depth/--loopcd-*/--loop-exit-cos/--think) ----

test "kld parseArgs: every loop flag and --think/--no-think" {
    const o = try parseArgs(&.{
        "capture",
        "--model",
        "/m",
        "--prompts",
        "/p",
        "--out",
        "/o",
        "--loop",
        "/tmp/adapter",
        "--loop-depth",
        "3",
        "--loopcd-omega",
        "0.25",
        "--loopcd-ref",
        "first",
        "--loop-exit-cos",
        "0.999",
        "--think",
    });
    try testing.expect(o.loop.enabled);
    try testing.expectEqualStrings("/tmp/adapter", o.loop.dir.?);
    try testing.expectEqual(@as(u32, 3), o.loop.depth.?);
    try testing.expectEqual(@as(f32, 0.25), o.loop.cd_omega);
    try testing.expect(o.loop.cd_omega_given);
    try testing.expectEqual(loop_spec.CdRef.first, o.loop.cd_ref);
    try testing.expect(o.loop.cd_ref_given);
    try testing.expectEqual(@as(f32, 0.999), o.loop.exit_cos);
    try testing.expect(o.loop.exit_cos_given);
    try testing.expectEqual(@as(?bool, true), o.think);

    // Bare `--loop` asks for the baked `<model-dir>/loop/` adapter; `--loop off` / `--no-loop` force it off.
    const bare = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--loop" });
    try testing.expect(bare.loop.enabled and bare.loop.dir == null and !bare.loop.no_loop);
    const off = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--loop", "off" });
    try testing.expect(off.loop.no_loop and !off.loop.enabled and off.loop.dir == null);
    const nol = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--no-loop" });
    try testing.expect(nol.loop.no_loop);
    const nt = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--no-think" });
    try testing.expectEqual(@as(?bool, false), nt.think);
    // The last of `--think` / `--no-think` wins, as every other switch pair does.
    const both = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--think", "--no-think" });
    try testing.expectEqual(@as(?bool, false), both.think);
    // Defaults: nothing given, loop off, thinking off (every existing fixture's state).
    const def = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" });
    try testing.expect(!def.loop.anyFlagGiven());
    try testing.expectEqual(@as(?bool, null), def.think);
    try testing.expect(!kldThinking(def));
    try testing.expect(!kldThinking(both));
}

test "kld parseArgs: an out-of-range or malformed loop value refuses as BadLoopValue" {
    for ([_][]const []const u8{
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loop-depth", "0" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loop-depth", "9" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loop-depth", "abc" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loopcd-omega", "-0.1" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loopcd-omega", "4.5" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loopcd-ref", "last" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loop-exit-cos", "0.94" },
        &.{ "capture", "--model", "/m", "--prompts", "/p", "--out", "/o", "--loop-exit-cos", "0.9999" },
    }) |argv| try expectError(error.BadLoopValue, parseArgs(argv));
}

test "kld loopComboRefusal: the same incompatible combinations serve's load refuses, named the same way" {
    try testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", loopComboRefusal(.{ .no_loop = true, .depth = 2 }).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", loopComboRefusal(.{ .no_loop = true, .cd_omega = 0.1 }).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", loopComboRefusal(.{ .no_loop = true, .cd_ref_given = true }).?);
    try testing.expectEqualStrings("--loop-exit-cos cannot be combined with --no-loop", loopComboRefusal(.{ .no_loop = true, .exit_cos_given = true }).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", loopComboRefusal(.{ .cd_omega = 0.2, .cd_omega_given = true }).?);
    try testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", loopComboRefusal(.{ .enabled = true, .loop_flag_given = true, .depth = 1, .cd_omega = 0.2 }).?);
    try testing.expectEqualStrings("--loop-exit-cos needs --loop", loopComboRefusal(.{ .exit_cos = 0.99, .exit_cos_given = true }).?);
    // A coherent request, and a plain no-flag launch, are refused by nothing.
    try testing.expect(loopComboRefusal(.{ .enabled = true, .loop_flag_given = true, .depth = 3, .cd_omega = 0.25, .cd_ref = .first, .cd_ref_given = true, .exit_cos = 0.999, .exit_cos_given = true }) == null);
    try testing.expect(loopComboRefusal(.{}) == null);
    try testing.expect(loopComboRefusal(.{ .no_loop = true, .depth = 1 }) == null);
}

test "kld archFlagRefusal: --loop on a non-loop arch, and --loop-exit-cos where the arch has no early exit" {
    const m5 = model_mod.ModelConfig{ .model_type = "mistral5", .num_hidden_layers = 8 };
    try testing.expect(std.mem.indexOf(u8, arch_flags.archFlagRefusal(&m5, .{ .loop = .{ .enabled = true, .loop_flag_given = true } }) orelse "", "does not support looped decoding") != null);
    try testing.expect(arch_flags.archFlagRefusal(&m5, .{ .loop = .{} }) == null);
    const dsv = model_mod.ModelConfig{ .model_type = "deepseek_v41", .num_hidden_layers = 8 };
    try testing.expect(arch_flags.archFlagRefusal(&dsv, .{ .loop = .{ .enabled = true, .loop_flag_given = true, .exit_cos = 0.99, .exit_cos_given = true } }) == null);
}

test "kld loadModel: --loop on an arch without looped decoding is refused before any weight opens, and the global never leaks" {
    const t = std.testing;
    const reg = @import("module_root").arch_registry_test;
    const fx = if (comptime @hasDecl(reg, "Fixtures")) reg.Fixtures("mistral5") else struct {};
    if (!@hasDecl(fx, "config")) return error.SkipZigTest;
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = fx.config });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    // A loop flag an arch cannot act on fails cleanly, before `parseConfig`'s folder is opened for weights.
    const opts = Options{ .model_dir = root, .prompts = "standard4", .out_dir = "/nonexistent/out", .loop = .{ .enabled = true, .loop_flag_given = true } };
    const saved = server_state.shared().loop_flag;
    defer server_state.shared().loop_flag = saved;
    server_state.shared().loop_flag = .{};
    try expectError(error.LaunchFlagUnsupported, loadModel(io, t.allocator, opts));
    // The refusal left the process-global launch spec exactly as it found it.
    try t.expect(!server_state.shared().loop_flag.enabled);
    try t.expect(!server_state.shared().loop_flag.loop_flag_given);
}

test "kld scoringCtx: the forward's enable_thinking matches the rendered prompt's" {
    // `--think` on: `ctx.enable_thinking = true`, so `loop_spec.cdApplies` lets `--loopcd-omega > 0` fire;
    // `--no-think` and an unflagged run score `false`, the state every teacher fixture was captured in.
    const on = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--think" });
    try testing.expect(loop_spec.cdApplies(kldThinking(on), true));
    const off = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--no-think" });
    try testing.expect(!loop_spec.cdApplies(kldThinking(off), true));
    const def = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f" });
    try testing.expect(!loop_spec.cdApplies(kldThinking(def), true));
    // A forward no request carries (a `null` ctx) always takes LoopCD, so an un-stamped trunk default never
    // silently changes what a scored run extrapolates.
    try testing.expect(loop_spec.cdApplies(false, false));
}

test "kld: Engram flags share launch values" {
    for ([_][]const u8{ "on", "true", "1", "off", "false", "0" }, 0..) |v, i| {
        const o = try parseArgs(&.{ "compare", "--model", "/m", "--fixture", "/f", "--engram-cache-rows", "8M", "--engram-resident-scales", v });
        try testing.expect(o.engram.rows == .@"8M");
        try testing.expectEqual(i < 3, o.engram.scales.?.value().?);
    }
}

test "kld resolveKldBudget with ignore_model_settings_budget isolates layer-major capture from saved model-settings" {
    const streaming_budget = kldMlbBackend().billing_budget;
    if (arch_config.ofConfigType("deepseek_v41") == null) return error.SkipZigTest;
    const MiB: u64 = 1 << 20;
    const GiB: u64 = 1 << 30;
    var cfg = model_mod.ModelConfig{
        .model_type = "deepseek_v41",
        .num_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 2048,
    };
    cfg.overrides.memory_budget_tenths = 400;
    cfg.overrides.weight_budget_tenths = 300;
    cfg.overrides.ssd_budget_gb = 35;
    cfg.overrides.budget_settings_conflict = true;

    const floor: u64 = 2 * GiB + 256 * MiB;
    const res = try resolveKldBudget(&cfg, .{
        .ssd_budget_bytes = floor,
        .ignore_model_settings_budget = true,
    });
    try testing.expectEqual(streaming_budget.BudgetMode.weights_only, res.budget.mode);
    try testing.expectEqual(floor, res.budget.bytes);
    try testing.expect(res.streamed);
}
