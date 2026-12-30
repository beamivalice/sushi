//! Flash-Next's launch face (the `flags` slot of `arch.zig`): the flags only it takes, with their help and boot lines.
const std = @import("std");
const model = @import("../model.zig");
const arch_config = @import("../arch/config.zig");
const flags = @import("../arch/flags.zig");
const cooler_side = @import("../cooler_side.zig");
const depth_bounds = @import("../mtp_depth_bounds.zig");
const trunk = @import("../trunk.zig");
const lora_spec = @import("../lora_spec.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_attn = @import("qwen4_attn_call.zig");

pub const cacheGeometry = @import("qwen4_exp.zig").cacheGeometry;

pub fn engramKind(config: *const model.ModelConfig) flags.EngramKind {
    return if (config.ple_layer_idx >= 0 and config.ngram_size >= 2) .rows else .none;
}

/// Flash-Next (`qwen4_exp`) accepts `--loop*` launch flags via the arch-flags capability seam.
pub const supports_loop = true;
pub const supports_lora = true;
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
    \\                        dense bf16 KV).
    \\
    },
    .{ .before = "  --kv-quant", .text =
    \\  --qwen-gdn <32|16>  Qwen only: bits of the GatedDeltaNet recurrent state
    \\                      between tokens (default 32 = f32; the decay gate
    \\                      is f32 either way). 16 (bf16) halves the state in
    \\                      every cache checkpoint (about 54 MB each on
    \\                      Flash-Next) to save memory on smaller machines.
    \\
    },
};

pub const think_rank = 2;
pub const think_help = "Qwen off|low|medium|xhigh.";

/// Vision encodes on static-bill Cooler run in the pre-sized arena (`qwen4_encode_plan`), requiring no pool cap.
pub const serve = struct {};

/// Maximum MTP draft depth supported on Qwen4's checkpoint MTP head.
pub fn mtpDepthCap(_: *const model.ModelConfig) ?flags.MtpDepthCap {
    return .{ .max_depth = depth_bounds.default_max_depth, .label = "qwen4_exp's MTP head" };
}

fn setMtpHeadKvQuant(_: []const u8) bool {
    trunk.Trunk.mtpHeadKvQuantFlag().* = true;
    return true;
}

fn setQwenGdn(value: []const u8) bool {
    model.shared().qwen_gdn_f32 = model.parseQwenGdn(value) orelse return false;
    return true;
}

/// What `--mtp-head-kv-quant` does on this arch, for the boot log; null when unset.
fn mtpHeadKvLine(_: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (!use.mtp_head_kv_quant) return null;
    return "MTP head KV: following --kv-quant (--mtp-head-kv-quant)";
}

/// What `--qwen-gdn 16` does on this arch, for the boot log; null at the f32 default.
fn qwenGdnLine(_: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if (!use.qwen_gdn_16) return null;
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

/// Header-only folded-trunk representation selector derived from `ModelConfig`, shared by
/// `probeLoop` and `qwen4_load.residentLoadBytes` so BF16, affine8, and STQ trunks stay in parity
/// with runtime `qwen4_loop_rt.repOfLinear` across both `qwen4_exp` and `qwen4_moe`.
pub const FoldedRepCtx = struct {
    has_stq: bool,
    is_bf16: bool,

    pub fn forConfig(config: *const model.ModelConfig) FoldedRepCtx {
        return .{
            .has_stq = config.trunk_quant != null,
            .is_bf16 = config.quant_bits == 0,
        };
    }

    pub fn rep(ctx: *anyopaque, lid: u32, tgt: qwen4_loop.Target) ?qwen4_loop.FoldedRep {
        _ = lid;
        const self: *const @This() = @ptrCast(@alignCast(ctx));
        if (tgt == .moe_gate) return .bf16;
        if (self.is_bf16 and !self.has_stq) return .bf16;
        if (tgt == .gdn_a or tgt == .gdn_b) return if (self.is_bf16) .bf16 else .affine8;
        return if (self.has_stq) .stq else .affine8;
    }
};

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
        // uses config-derived reps (STQ, affine8, or BF16 trunk for qwen4_exp/qwen4_moe parity)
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
        var rep_ctx = FoldedRepCtx.forConfig(config);
        if (qwen4_loop.foldedProjList(gpa, mt, geom, FoldedRepCtx.rep, @ptrCast(&rep_ctx))) |projs| {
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

/// Formats the `[qwen4] lora:` boot log line when `--lora <dir>` is active on Qwen4.
pub fn loraBootLine(config: *const model.ModelConfig, active_layers: u32, active_pairs: u32, buf: []u8) ?[]const u8 {
    if (!arch_config.isOf(config, "qwen4") or !config.lora.billedActive()) return null;
    const w_name: []const u8 = switch (config.lora.w_dtype_tag) {
        1 => "bf16",
        2 => "f16",
        3 => "f32",
        else => "f32",
    };
    const r_name: []const u8 = if (config.lora.round_tag == 1) "trainer" else "sushi";
    return std.fmt.bufPrint(
        buf,
        "[qwen4] lora: rank={d} scale={d:.3} dtype={s} round={s} layers={d} pairs={d} ({d} KiB)",
        .{
            config.lora.rank,
            config.lora.scale,
            w_name,
            r_name,
            active_layers,
            active_pairs,
            (config.lora.resident_bytes + 1023) / 1024,
        },
    ) catch null;
}

/// Probes planned Qwen4 regular LoRA (`--lora <dir>`) geometry, header-only resident weight bytes,
/// and content digest before streaming budget solving, Stage-1 eviction, preflight, and pipeline scope computation.
pub fn probeLora(io: std.Io, config: *model.ModelConfig, model_dir: []const u8, enabled: bool) void {
    _ = model_dir;
    if (config.lora.active or !enabled or !config.lora.spec.isRequested()) return;
    const dir = config.lora.spec.dir orelse return;
    const gpa = std.heap.c_allocator;
    const pr = qwen4_attn.probeLoraHeader(gpa, io, config, dir) catch |err| {
        config.lora.probe_err = @errorName(err);
        return;
    };
    config.lora.probe_err = null;
    config.lora.planned_active = true;
    config.lora.probed = true;
    config.lora.rank = pr.rank;
    config.lora.scale = pr.scale;
    config.lora.resident_bytes = pr.resident_bytes;
    config.lora.digest = pr.digest;
    config.lora.w_dtype_tag = pr.w_dtype_tag;
    config.lora.round_tag = pr.round_tag;
}

/// Launch-flag refusals specific to Flash-Next (invalid `--loop*` / `--lora` combos, `--loop` / `--lora` off Sushi Cooler,
/// failed `--lora` header probe, and `--kv-offload on` with unsupported `sym_i8` KV8).
pub fn refusal(config: *const model.ModelConfig, use: flags.LaunchFlagUse) ?[]const u8 {
    if ((config.kv_offload_active or use.kv_offload) and use.kv_quant_config.scheme == .sym_i8)
        return "--kv-offload does not yet support sym_i8 KV8 on qwen4; pass --kv-quant 4|6|off or drop --kv-offload";
    if (lora_spec.comboRefusal(use.lora, use.loop)) |why| return why;
    if (use.lora.isRequested() and use.loop.isRequested()) return "--lora cannot be combined with --loop";
    if (use.lora.isRequested()) {
        const tp_rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch null;
        const tp_active = (config.tp.size orelse 1) > 1 or config.tp.coord != null or config.tp.ibv_devices != null or
            (if (tp_rs) |rs| rs.size > 1 else true);
        if (tp_active) {
            return "--lora is single-rank only (incompatible with --tp)";
        }
        if (cooler_side.formatGap(config) != null) {
            return "--lora requires Sushi Cooler on qwen4 (STQ/EXL3 packs and the BF16 checkpoint only); drop --lora";
        }
        if (config.lora.probe_err) |ename| {
            return std.fmt.bufPrint(
                &flags.refusal_bufs_tls.get().lora,
                "cannot load --lora '{s}': {s}",
                .{ use.lora.dir orelse "", ename },
            ) catch "cannot load --lora adapter: header validation failed";
        }
    }
    if (qwen4_loop.refusal(use.loop, null, config.num_hidden_layers)) |why| return why;
    if (use.loop.isRequested()) {
        const tp_active = blk_tp: {
            const rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch
                break :blk_tp (config.tp.size orelse 1) > 1 or config.tp.ibv_devices != null;
            break :blk_tp rs.size > 1 or config.tp.ibv_devices != null;
        };
        if (tp_active) return "--loop is not supported with tensor parallelism (--tp) on qwen4_exp yet; drop --loop or --tp";
        if (cooler_side.formatGap(config) != null) {
            return "--loop requires Sushi Cooler on qwen4_exp (STQ/EXL3 packs and the BF16 checkpoint only); drop --loop";
        }
    }
    return null;
}

test "qwen4 flags: loop flags accepted on Cooler, refused on MLX engine/gap and on invalid combinations" {
    var c: model.ModelConfig = .{ .model_type = "qwen4_exp", .num_hidden_layers = 48, .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
    try std.testing.expect(flags.supportsLoop(&c));
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{} }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true, .dir = "/tmp/loop", .depth = 3, .cd_omega = 0.25, .cd_ref = .first, .cd_ref_given = true } }) == null);
    try std.testing.expect(flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true } }) == null);
    // Invalid combos refused by name.
    try std.testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", flags.archFlagRefusal(&c, .{ .loop = .{ .cd_omega = 0.25 } }).?);
    try std.testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", flags.archFlagRefusal(&c, .{ .loop = .{ .no_loop = true, .depth = 3 } }).?);
    try std.testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true, .depth = 1, .cd_omega = 0.25 } }).?);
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
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .pair1,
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

test "qwen4 flags: --kv-offload on refuses sym_i8 KV8 and accepts affine 4/6 and dense BF16" {
    const kv_mod = @import("../kv_quant_config.zig");
    var cfg: model.ModelConfig = .{ .model_type = "qwen4_exp", .num_hidden_layers = 48 };
    const why = flags.archFlagRefusal(&cfg, .{ .kv_offload = true, .kv_quant_config = .engine_default }) orelse return error.TestExpectedRefusal;
    try std.testing.expect(std.mem.indexOf(u8, why, "--kv-quant 4|6|off") != null);
    cfg.kv_offload_active = true;
    try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .kv_quant_config = kv_mod.KVQuantConfig.symI8() }) != null);
    for ([_]kv_mod.KVQuantConfig{ .dense, kv_mod.KVQuantConfig.affine(6), kv_mod.KVQuantConfig.affine(4) }) |ok| {
        try std.testing.expect(flags.archFlagRefusal(&cfg, .{ .kv_offload = true, .kv_quant_config = ok }) == null);
    }
}

test "qwen4 flags: --loop refuses MLX_WORLD_SIZE=2" {
    const env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const name: [*:0]const u8 = "MLX_WORLD_SIZE";
    const prev_raw = std.c.getenv(name);
    var prev_buf: [64]u8 = undefined;
    const prev_copy: ?[:0]const u8 = if (prev_raw) |p| blk: {
        const s = std.mem.span(p);
        if (s.len >= prev_buf.len) break :blk null;
        @memcpy(prev_buf[0..s.len], s);
        prev_buf[s.len] = 0;
        break :blk prev_buf[0..s.len :0];
    } else null;
    defer _ = if (prev_copy) |p| env.setenv(name, p.ptr, 1) else env.unsetenv(name);

    try std.testing.expectEqual(@as(c_int, 0), env.setenv(name, "2", 1));
    const c: model.ModelConfig = .{
        .model_type = "qwen4_exp",
        .num_hidden_layers = 48,
        .expert_layout = .trellis_k4,
        .expert_quant_codebook = .spec1,
    };
    const why = flags.archFlagRefusal(&c, .{ .loop = .{ .enabled = true } }) orelse return error.TestExpectedRefusal;
    try std.testing.expect(std.mem.indexOf(u8, why, "--tp") != null);
}
