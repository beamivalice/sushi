//! Flash-Next's launch face (the `flags` slot of `arch.zig`): the flags only it takes, with their help and boot lines.
const std = @import("std");
const model = @import("../model.zig");
const arch_config = @import("../arch/config.zig");
const flags = @import("../arch/flags.zig");
const cooler_side = @import("../cooler_side.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const trunk = @import("../trunk.zig");
const qwen4_loop = @import("qwen4_loop.zig");

pub const cacheGeometry = @import("qwen4_exp.zig").cacheGeometry;

pub fn engramKind(config: *const model.ModelConfig) flags.EngramKind {
    return if (config.ple_layer_idx >= 0 and config.ngram_size >= 2) .rows else .none;
}

/// Flash-Next (`qwen4_exp`) accepts `--loop*` launch flags via the arch-flags capability seam.
pub const supports_loop = true;
pub const default_loop_depth: u32 = qwen4_loop.default_depth;
pub const default_loop_cd_omega: f32 = qwen4_loop.default_cd_omega;

pub const options = [_]flags.Option{
    .{ .name = "--mtp-head-kv-quant", .takes_value = false, .apply = setMtpHeadKvQuant, .boot_line = mtpHeadKvLine },
    .{ .name = "--qwen-gdn", .takes_value = true, .apply = setQwenGdn, .expected = "expected 32 or 16", .boot_line = qwenGdnLine },
};

pub const help = [_]flags.HelpChunk{
    .{ .before = "  --mtp-min-depth", .text =
    \\  --mtp-head-kv-quant Quantize the qwen4 MTP head's own KV with
    \\                        --kv-quant (default OFF: the head keeps
    \\                        dense bf16 KV). No effect on MiMo, whose
    \\                        heads keep a dense sliding window.
    \\
    },
    .{ .before = "  --kv-quant", .text =
    \\  --qwen-gdn <32|16>  Qwen only: bits of the GatedDeltaNet recurrent state
    \\                      between tokens (default 32 = f32; the decay gate
    \\                      is f32 either way). 16 (bf16) halves the state in
    \\                      every cache checkpoint (about 54 MB each on
    \\                      Flash-Next) to save memory on smaller machines.
    \\                      No effect on GLM or MiMo, which have no GDN arm.
    \\
    },
    .{ .before = "  --kv-quant", .text =
    \\  --qwen-mlx-engine   Qwen3.8 only: decode on MLX instead of Sushi Cooler,
    \\                      the engine of our own, on an STQ/EXL3 or BF16 pack. An
    \\                      opt-out if Sushi Cooler misbehaves; report it at
    \\                      https://github.com/beamivalice/sushi/issues/new.
    \\                      Outranks the model's qwen_cooler setting.
    \\
    },
};

pub const think_rank = 2;
pub const think_help = "Qwen off|low|medium|xhigh; ";

/// Vision encodes on static-bill Cooler run in the pre-sized arena (`qwen4_encode_plan`), requiring no pool cap.
pub const serve = struct {};

/// Maximum MTP draft depth supported on Qwen4's checkpoint MTP head.
pub fn mtpDepthCap(_: *const model.ModelConfig) ?flags.MtpDepthCap {
    return .{ .max_depth = depth_bounds.default_max_depth, .label = "qwen4_exp's MTP head" };
}

fn setMtpHeadKvQuant(_: []const u8) bool {
    trunk.Trunk.mtp_head_kv_quant_flag = true;
    return true;
}

fn setQwenGdn(value: []const u8) bool {
    model.qwen_gdn_f32 = model.parseQwenGdn(value) orelse return false;
    return true;
}

/// What `--mtp-head-kv-quant` does on this arch, for the boot log; null when unset.
fn mtpHeadKvLine(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (!use.mtp_head_kv_quant) return null;
    if (arch_config.isOf(config, "mimo2")) return "MTP head KV: --mtp-head-kv-quant has no effect on mimo_v2 (its heads keep a dense sliding window)";
    return "MTP head KV: following --kv-quant (--mtp-head-kv-quant)";
}

/// What `--qwen-gdn 16` does on this arch, for the boot log; null at the f32 default.
/// GLM and MiMo have no GatedDeltaNet arm, so the flag has no effect there.
fn qwenGdnLine(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (!use.qwen_gdn_16) return null;
    if (arch_config.isOf(config, "glm5")) return "GDN state: --qwen-gdn 16 has no effect on GLM (its KDA state is f32 already)";
    if (arch_config.isOf(config, "mimo2")) return "GDN state: --qwen-gdn 16 has no effect on mimo_v2 (no GatedDeltaNet layers)";
    return "GDN state: bf16 between tokens (--qwen-gdn 16; f32 is the default; the decay gate is f32 either way)";
}

/// Formats the `[qwen4] loop:` boot log line for a Flash-Next load; returns null for any non-Qwen4 config
/// or whenever looping is off.
pub fn loopBootLine(config: *const model.ModelConfig, use: flags.LaunchFlagUse, meta_opt: ?qwen4_loop.Meta, buf: []u8) ?[]const u8 {
    if (!arch_config.isOf(config, "qwen4") or !use.loop.isRequested()) return null;
    const mt = meta_opt orelse return null;
    const eff_depth = mt.effectiveDepth(use.loop);
    const eff_omega = mt.effectiveCdOmega(use.loop, eff_depth);
    const eff_ref = mt.effectiveCdRef(use.loop);
    return std.fmt.bufPrint(
        buf,
        "[qwen4] loop: layers {d}..{d} run {d} pass(es) ({d} trained, mixers={d} {s}, s_hat={s}{s}, cd={d:.3}/{s}/{s})",
        .{
            mt.core_start,
            mt.core_end - 1,
            eff_depth,
            mt.num_passes,
            mt.mixer_layers_len,
            @tagName(mt.mixer_source),
            @tagName(mt.s_hat_mode),
            if (mt.delta_rms_match) ", delta_rms_match" else "",
            eff_omega,
            @tagName(eff_ref),
            @tagName(mt.loop_cd_rms_mode),
        },
    ) catch null;
}

/// Probes planned Qwen4 loop adapter geometry, header-only resident weight bytes, and manifest identity
/// before streaming budget solving, Stage-1 eviction, preflight, and pipeline scope computation.
pub fn probeLoop(io: std.Io, config: *model.ModelConfig, model_dir: []const u8, enabled: bool) void {
    if (config.loop.active or !enabled or !config.loop.spec.isRequested()) return;
    const gpa = std.heap.c_allocator;
    const dir_opt = qwen4_loop.resolveDirForSpec(gpa, io, model_dir, config.loop.spec) catch return;
    const dir = dir_opt orelse return;
    defer gpa.free(dir);
    const mt = qwen4_loop.readMetaFromDir(gpa, io, dir) catch return;
    if (qwen4_loop.refusal(config.loop.spec, mt, config.num_hidden_layers) != null) return;
    const eff_depth: u32 = mt.effectiveDepth(config.loop.spec);
    const planned = eff_depth >= 2;
    var folded_rate_n: u32 = 0;
    var folded_digest: ?u64 = null;
    const resident = if (planned) blk_res: {
        // Folded trunk (when present + verified header-only) bills entry/mixers + folded
        // banks instead of every live LoRA; live estimate otherwise. Header-only probe
        // uses config-derived reps (STQ trunk vs affine8 trunk for qwen4_exp/qwen4_moe parity)
        // and never hashes the base pack.
        const geom: qwen4_loop.Geometry = .{
            .layers = config.num_hidden_layers,
            .hidden_size = config.hidden_size,
            .hc_count = config.hc_count,
            .full_attention_interval = config.full_attention_interval,
            .num_attention_heads = config.num_attention_heads,
            .num_key_value_heads = config.num_key_value_heads,
            .head_dim = config.head_dim,
            .attn_output_gate = config.attn_output_gate,
            .linear_num_key_heads = config.linear_num_key_heads,
            .linear_key_head_dim = config.linear_key_head_dim,
            .linear_num_value_heads = config.linear_num_value_heads,
            .linear_value_head_dim = config.linear_value_head_dim,
            .num_experts = config.num_experts,
            .shared_expert_intermediate_size = config.shared_expert_intermediate_size,
        };
        const RepAll = struct {
            has_stq: bool,
            fn rep(ctx: *anyopaque, lid: u32, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
                _ = lid;
                const self: *const @This() = @ptrCast(@alignCast(ctx));
                if (tgt == .moe_gate) return .bf16;
                if (tgt == .gdn_a or tgt == .gdn_b) return .affine8;
                return if (self.has_stq) .stq else .affine8;
            }
        };
        var rep_ctx: RepAll = .{ .has_stq = config.trunk_quant != null };
        if (qwen4_loop.foldedProjList(gpa, mt, geom, RepAll.rep, @ptrCast(&rep_ctx))) |projs| {
            defer gpa.free(projs);
            if (qwen4_loop.probeFoldedTrunk(gpa, io, dir, mt, geom, projs)) |fp| {
                folded_rate_n = fp.rate_n;
                folded_digest = fp.digest;
                // entry+mixers estimate: live total minus live LoRA bytes is not header-derivable
                // cheaply, so bill folded banks + 16 MiB entry/mixer allowance (loadForConfig
                // stamps the exact resident after upload; probe only gates the budget).
                break :blk_res fp.resident_bytes +| (16 << 20);
            }
        } else |_| {}
        break :blk_res (qwen4_loop.estimateResidentBytesFromDir(gpa, io, dir) catch 0);
    } else 0;
    config.loop.planned_active = planned;
    config.loop.probed = true;
    config.loop.depth = eff_depth;
    config.loop.trained_passes = mt.num_passes;
    config.loop.core_start = mt.core_start;
    config.loop.core_end = mt.core_end;
    config.loop.resident_bytes = resident;
    config.loop.digest = mt.runtimeDigestWithFolded(config.loop.spec, folded_digest);
    config.loop.delta_rms_match = mt.delta_rms_match;
    config.loop.cd_omega = mt.effectiveCdOmega(config.loop.spec, eff_depth);
    config.loop.cd_ref = mt.effectiveCdRef(config.loop.spec);
    config.loop.folded_rate_n = folded_rate_n;
    config.loop.w_dtype_tag = switch (mt.dtype) {
        .bfloat16 => 1,
        .float16 => 2,
    };
}

/// Launch-flag refusals specific to Flash-Next (invalid `--loop*` combos, `--loop` off Sushi Cooler or with DFlash2).
pub fn refusal(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (qwen4_loop.refusal(use.loop, null, config.num_hidden_layers)) |why| return why;
    if (use.loop.isRequested()) {
        if (use.drafter) return "--loop cannot be combined with --drafter on qwen4_exp (DFlash2 runs on MLX only)";
        if ((config.tp.size orelse 1) > 1) return "--loop is not supported with tensor parallelism (--tp) on qwen4_exp yet; drop --loop or --tp";
        switch (cooler_side.sideOf(config)) {
            .mlx_by_flag => return "--loop requires Sushi Cooler on qwen4_exp: drop --qwen-mlx-engine or drop --loop",
            .mlx_by_setting => return "--loop requires Sushi Cooler on qwen4_exp: enable qwen_cooler in model-settings.json or drop --loop",
            .mlx_gap => return "--loop requires Sushi Cooler on qwen4_exp (STQ/EXL3 packs and the BF16 checkpoint only); drop --loop",
            .engine, .mlx_in_test, .mlx_no_engine => {},
        }
    }
    return null;
}

test "qwen4 flags: a Cooler load refuses DFlash2 by name; a load on MLX takes it" {
    var c: model.ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .exl3_k4, .expert_quant_codebook = .spec1, .cooler = .{ .for_test = true } };
    try std.testing.expect(flags.archFlagRefusal(&c, .{}) == null);
    try std.testing.expectEqualStrings("--drafter is not served on Sushi Cooler: DFlash2 runs on MLX only; drop the flag, or pass --qwen-mlx-engine", flags.archFlagRefusal(&c, .{ .drafter = true }).?);
    c.cooler.ask = .flag;
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .drafter = true }) == null);
}

test "qwen4 flags: loop flags accepted on Cooler, refused on MLX engine/gap and on invalid combinations" {
    var c: model.ModelConfig = .{ .model_type = "qwen4_exp", .num_hidden_layers = 48, .expert_layout = .exl3_k4, .expert_quant_codebook = .spec1, .cooler = .{ .for_test = true } };
    try std.testing.expect(flags.supportsLoop(&c));
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{} }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true, .dir = "/tmp/loop", .depth = 3, .cd_omega = 0.25, .cd_ref = .first, .cd_ref_given = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true } }) == null);
    // Invalid combos refused by name.
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", flags.archFlagRefusal(&c, .{ .loop = .{ .cd_omega = 0.25 } }).?);
    try std.testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true, .depth = 3 } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true, .depth = 1, .cd_omega = 0.25 } }).?);
    // MLX opt-out and non-Cooler gap refuse --loop and report supportsLoop == false, while --no-loop / --loop off stay accepted.
    c.cooler.ask = .flag;
    try std.testing.expect(!flags.supportsLoop(&c));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }).?, "--qwen-mlx-engine") != null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .loop_flag_given = true, .no_loop = true } }) == null);
    c.cooler.ask = .setting;
    try std.testing.expect(!flags.supportsLoop(&c));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }).?, "qwen_cooler") != null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true } }) == null);
    c.cooler.ask = .none;
    // EXL3 packs (.mcg and .mul1 with affine trunk) also run on Cooler and support --loop.
    c.quant_bits = 8;
    c.expert_quant_codebook = .mcg;
    try std.testing.expect(flags.supportsLoop(&c));
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) == null);
    c.expert_quant_codebook = .mul1;
    try std.testing.expect(flags.supportsLoop(&c));
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) == null);
    // Pure affine and MXFP4 packs stay on MLX gap, refuse --loop, and still accept --no-loop / --loop off.
    c.expert_layout = .quantized_split;
    try std.testing.expect(!flags.supportsLoop(&c));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }).?, "Sushi Cooler") != null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .loop_flag_given = true, .no_loop = true } }) == null);
    c.expert_layout = .mxfp4_split;
    try std.testing.expect(!flags.supportsLoop(&c));
    try std.testing.expect(std.mem.indexOf(u8, flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }).?, "Sushi Cooler") != null);
}

test "qwen4 flags: qwen4_moe Cooler pack supportsLoop and loopBootLine tags delta_rms_match iff active" {
    const c: model.ModelConfig = .{
        .model_type = "qwen4_moe",
        .num_hidden_layers = 40,
        .expert_layout = .exl3_k4,
        .expert_quant_codebook = .pair1,
        .cooler = .{ .for_test = true },
    };
    try std.testing.expect(flags.supportsLoop(&c));
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true, .depth = 3 } }) == null);

    var mt: qwen4_loop.Meta = .{
        .sha256 = @splat(0),
        .num_passes = 3,
        .core_start = 12,
        .core_end = 28,
        .hc_count = 4,
        .hidden_size = 2048,
        .mixer_layers_len = 4,
        .mixer_source = .core_exit,
        .s_hat_mode = .rms_match,
        .coda_lora_layers = 0,
        .loop_cd_ref = .first,
        .loop_cd_rms_mode = .per_stream,
        .delta_rms_match = false,
        .dtype = .bfloat16,
        .tensor_count = 36,
    };
    var buf: [256]u8 = undefined;
    const v3_line = loopBootLine(&c, .{ .loop = .{ .enabled = true, .depth = 3 } }, mt, &buf).?;
    try std.testing.expect(std.mem.indexOf(u8, v3_line, "delta_rms_match") == null);

    mt.delta_rms_match = true;
    const v4_line = loopBootLine(&c, .{ .loop = .{ .enabled = true, .depth = 3 } }, mt, &buf).?;
    try std.testing.expect(std.mem.indexOf(u8, v4_line, ", delta_rms_match,") != null);

    // Bare --loop defaults to depth=2, cd_omega=0.25 on qwen4.
    try std.testing.expectEqual(@as(u32, 2), flags.defaultLoopDepth(&c));
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), flags.defaultLoopCdOmega(&c), 1e-6);
    const bare_line = loopBootLine(&c, .{ .loop = .{ .enabled = true } }, mt, &buf).?;
    try std.testing.expect(std.mem.indexOf(u8, bare_line, "run 2 pass(es) (3 trained") != null);
    try std.testing.expect(std.mem.indexOf(u8, bare_line, "cd=0.250/") != null);
}

test "qwen4 probeLoop refuses a core beyond the model before planning" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(t.io, "loop");
    try tmp.dir.writeFile(t.io, .{
        .sub_path = "loop/" ++ qwen4_loop.manifest_filename,
        .data =
        \\{"format":"mlx_serve_looped_qwen4_exp_v1","sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"num_passes":2,"core_start":47,"core_end":49,"hc_count":4,"hidden_size":128,"mixer_layers":[],
        \\"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"dtype":"bfloat16","tensor_count":8}
        ,
    });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = buf[0..try tmp.dir.realPath(t.io, &buf)];
    var cfg: model.ModelConfig = .{ .model_type = "qwen4_exp", .num_hidden_layers = 48 };
    cfg.loop.spec.enabled = true;
    probeLoop(t.io, &cfg, dir, true);
    try t.expect(!cfg.loop.planned_active);
    try t.expect(!cfg.loop.probed);

    cfg.num_hidden_layers = 49;
    probeLoop(t.io, &cfg, dir, true);
    try t.expect(cfg.loop.probed and cfg.loop.planned_active);
}
