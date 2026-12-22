//! Flash-Next (`qwen4_exp`) Cooler-native looped reasoning export (`--loop [<dir|off>]`, `--no-loop`,
//! `--loop-depth T`, `--loopcd-omega`, `--loopcd-ref`): a span of hybrid GDN+QSA layers (the core,
//! `[core_start, core_end)`) runs `T` passes, each pass `p >= 1` entered through a four-stream gated
//! workspace entry (`FourStreamWorkspaceEntry`) from the anchor and previous core output, with optional
//! per-layer cross-pass residual mixers (`GroupedCrossPassMixer`, `.core_exit` or `.layer_tap`),
//! 13 pre-folded BF16/F16 LoRA targets across core passes `1..num_passes-1` and coda layers
//! `[core_end, core_end + coda_lora_layers)` (including `mlp.gate.lora_proj` router LoRA), and optional
//! LoopCD-Hidden extrapolation (`.global` or `.per_stream` RMS) before the coda.
//!
//! Directory layout (`format == "mlx_serve_looped_qwen4_exp_v1"`):
//!   - `loop_adapter_mlx.json` (manifest + SHA-256 of the weights file)
//!   - `loop_adapter_mlx.safetensors` (F32 norms/gates/mix coeffs + BF16/F16 entry/mixer/LoRA matrices)
//!
//! Pure MLX-free leaf module with zero global mutable state so `zig build test-host` validates it directly.
const std = @import("std");
const loop_spec = @import("../loop_spec.zig");
const bundle = @import("../loop_bundle.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const format = "mlx_serve_looped_qwen4_exp_v1";
pub const manifest_filename = "loop_adapter_mlx.json";
pub const weights_filename = "loop_adapter_mlx.safetensors";
/// Calibrated folded trunk written by `bento fold loop` (offline LDA/BF16
/// `W_base + (a_t @ b_eff_t)^T` fold, re-encoded to the base representation per
/// projection) and consumed at load, mirroring DeepSeek-V4.1's `folded_trunk.safetensors`.
pub const folded_filename = "folded_trunk.safetensors";
pub const folded_format = "sushi-qwen4-loop-folded-trunk-v1";
/// STQ trunk banks folded at this packed rate (`n = 96` = 6.0 bpw matches the pack trunk).
pub const folded_default_rate_n: u32 = 96;
pub const folded_codec = "spec1-w15";
pub const folded_quantizer = "ldlq";
/// Short base-representation tag written per folded tensor by the encoder (`stq` / `affine8` / `bf16`).
pub const folded_rep_stq = "stq";
pub const folded_rep_affine8 = "affine8";
pub const folded_rep_bf16 = "bf16";

pub const max_depth = loop_spec.max_depth;
pub const max_cd_omega = loop_spec.max_cd_omega;
/// Default recurrent pass count for Qwen4 (`qwen4_exp` / `qwen4_moe`) when `--loop` is enabled
/// without an explicit `--loop-depth` or `model-settings.json` `loop_depth`.
pub const default_depth: u32 = 2;
/// Default LoopCD-Hidden extrapolation weight for Qwen4 when `--loop` is enabled without an
/// explicit `--loopcd-omega` / `loop_cd_omega` and the adapter manifest leaves `loop_cd_omega == 0`.
pub const default_cd_omega: f32 = 0.25;
pub const baked_subdir = loop_spec.baked_subdir;
pub const CdRef = loop_spec.CdRef;
pub const LoopSpec = loop_spec.LoopSpec;
pub const cdRefPass = loop_spec.cdRefPass;
pub const cdApplies = loop_spec.cdApplies;
pub const cdReference = loop_spec.cdReference;

const qwen4_moe_loop_files = [_]loop_spec.CatalogFile{
    .{ .remote_path = "loop/loop_adapter_mlx.json", .local_path = "loop_adapter_mlx.json" },
    .{ .remote_path = "loop/loop_adapter_mlx.safetensors", .local_path = "loop_adapter_mlx.safetensors" },
    .{ .remote_path = "loop/folded_trunk.safetensors", .local_path = folded_filename, .optional = true },
};

const qwen4_exp_loop_files = [_]loop_spec.CatalogFile{
    .{ .remote_path = "mlx/default_t3/loop_adapter_mlx.json", .local_path = "loop_adapter_mlx.json" },
    .{ .remote_path = "mlx/default_t3/loop_adapter_mlx.safetensors", .local_path = "loop_adapter_mlx.safetensors" },
    .{ .remote_path = "mlx/default_t3/folded_trunk.safetensors", .local_path = folded_filename, .optional = true },
};

/// Official `sliderforthewin` Hugging Face loop adapters for Qwen4 architectures.
pub const catalog_entries = [_]loop_spec.CatalogEntry{
    .{
        .model_types = &.{ "qwen4_moe", "qwen4_moe_text" },
        .num_hidden_layers = 40,
        .hidden_size = 2048,
        .repo = "sliderforthewin/Looped-Qwen4-35B-A3B",
        .approx_bytes = 23_924_759,
        .format = .single_bundle,
        .manifest_format = format,
        .manifest_remote_path = "loop/loop_adapter_mlx.json",
        .version = "v1.0-t3",
        .fingerprint = "c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc".*,
        .files = &qwen4_moe_loop_files,
    },
    .{
        .model_types = &.{ "qwen4_exp", "qwen4_exp_text" },
        .num_hidden_layers = 48,
        .hidden_size = 2560,
        .repo = "sliderforthewin/Looped-Qwen3.8-Flash-Next",
        .approx_bytes = 157_095_622,
        .format = .single_bundle,
        .manifest_format = format,
        .manifest_remote_path = "mlx/default_t3/loop_adapter_mlx.json",
        .version = "v3-t3",
        .fingerprint = "532f0c43fb2f36fd46c438f1177ed5375b68ac37bd04c2e826973ebc03b5f445".*,
        .files = &qwen4_exp_loop_files,
    },
};

pub const max_mixer_layers: usize = 128;
const max_json_bytes: usize = 1 << 20;
const max_weights_bytes: usize = 2 * 1024 * 1024 * 1024; // 2 GiB safety ceiling

pub const MixerSource = enum {
    core_exit,
    layer_tap,
};

pub const SHatMode = enum {
    mul_ref_rms,
    rms_match,
};

pub const CdRmsMode = enum {
    global,
    per_stream,
};

pub const WeightDtype = enum {
    bfloat16,
    float16,

    pub fn safetensorsTag(self: WeightDtype) []const u8 {
        return switch (self) {
            .bfloat16 => "BF16",
            .float16 => "F16",
        };
    }

    pub fn isFiniteWord(self: WeightDtype, bits: u16) bool {
        return switch (self) {
            .bfloat16 => (bits & 0x7F80) != 0x7F80,
            .float16 => (bits & 0x7C00) != 0x7C00,
        };
    }
};

/// All 13 pre-folded LoRA targets supported by `Looped-Qwen3.8-Flash-Next` (`scale = 1.0`, `.sushi` rounding).
pub const Target = enum(u8) {
    // GDN linear attention (5)
    gdn_qkv,
    gdn_z,
    gdn_a,
    gdn_b,
    gdn_out,
    // QSA full attention (4)
    attn_q,
    attn_k,
    attn_v,
    attn_o,
    // MoE router + shared expert (4)
    moe_gate,
    shared_gate,
    shared_up,
    shared_down,

    pub const count = std.enums.values(Target).len;

    pub fn parseSuffix(s: []const u8) ?Target {
        if (std.mem.eql(u8, s, "linear_attn.in_proj_qkv")) return .gdn_qkv;
        if (std.mem.eql(u8, s, "linear_attn.in_proj_z")) return .gdn_z;
        if (std.mem.eql(u8, s, "linear_attn.in_proj_a")) return .gdn_a;
        if (std.mem.eql(u8, s, "linear_attn.in_proj_b")) return .gdn_b;
        if (std.mem.eql(u8, s, "linear_attn.out_proj")) return .gdn_out;
        if (std.mem.eql(u8, s, "self_attn.q_proj")) return .attn_q;
        if (std.mem.eql(u8, s, "self_attn.k_proj")) return .attn_k;
        if (std.mem.eql(u8, s, "self_attn.v_proj")) return .attn_v;
        if (std.mem.eql(u8, s, "self_attn.o_proj")) return .attn_o;
        if (std.mem.eql(u8, s, "mlp.gate.lora_proj")) return .moe_gate;
        if (std.mem.eql(u8, s, "mlp.shared_expert.gate_proj")) return .shared_gate;
        if (std.mem.eql(u8, s, "mlp.shared_expert.up_proj")) return .shared_up;
        if (std.mem.eql(u8, s, "mlp.shared_expert.down_proj")) return .shared_down;
        return null;
    }

    pub fn suffix(self: Target) []const u8 {
        return switch (self) {
            .gdn_qkv => "linear_attn.in_proj_qkv",
            .gdn_z => "linear_attn.in_proj_z",
            .gdn_a => "linear_attn.in_proj_a",
            .gdn_b => "linear_attn.in_proj_b",
            .gdn_out => "linear_attn.out_proj",
            .attn_q => "self_attn.q_proj",
            .attn_k => "self_attn.k_proj",
            .attn_v => "self_attn.v_proj",
            .attn_o => "self_attn.o_proj",
            .moe_gate => "mlp.gate.lora_proj",
            .shared_gate => "mlp.shared_expert.gate_proj",
            .shared_up => "mlp.shared_expert.up_proj",
            .shared_down => "mlp.shared_expert.down_proj",
        };
    }

    /// Base trunk projection suffix (what `folded_trunk.safetensors` names per layer).
    /// The router LoRA `mlp.gate.lora_proj` folds into the dense `mlp.gate.weight`.
    pub fn baseSuffix(self: Target) []const u8 {
        return switch (self) {
            .gdn_qkv => "linear_attn.in_proj_qkv",
            .gdn_z => "linear_attn.in_proj_z",
            .gdn_a => "linear_attn.in_proj_a",
            .gdn_b => "linear_attn.in_proj_b",
            .gdn_out => "linear_attn.out_proj",
            .attn_q => "self_attn.q_proj",
            .attn_k => "self_attn.k_proj",
            .attn_v => "self_attn.v_proj",
            .attn_o => "self_attn.o_proj",
            .moe_gate => "mlp.gate",
            .shared_gate => "mlp.shared_expert.gate_proj",
            .shared_up => "mlp.shared_expert.up_proj",
            .shared_down => "mlp.shared_expert.down_proj",
        };
    }

    pub fn isGdn(self: Target) bool {
        return switch (self) {
            .gdn_qkv, .gdn_z, .gdn_a, .gdn_b, .gdn_out => true,
            else => false,
        };
    }

    pub fn isFullAttn(self: Target) bool {
        return switch (self) {
            .attn_q, .attn_k, .attn_v, .attn_o => true,
            else => false,
        };
    }
};

/// Model geometry used to validate manifest bounds and every tensor shape in `loop_adapter_mlx.safetensors`.
pub const Geometry = struct {
    layers: u32,
    hidden_size: u32,
    hc_count: u32,
    full_attention_interval: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    attn_output_gate: bool = true,
    linear_num_key_heads: u32,
    linear_key_head_dim: u32,
    linear_num_value_heads: u32,
    linear_value_head_dim: u32,
    num_experts: u32,
    shared_expert_intermediate_size: u32,

    /// Matches `ModelConfig.isFullAttnLayer`: 1-based multiple of `full_attention_interval`.
    pub fn isFullAttn(self: Geometry, layer: u32) bool {
        if (self.full_attention_interval == 0) return true;
        return (layer + 1) % self.full_attention_interval == 0;
    }

    pub fn dimsForTarget(self: Geometry, t: Target) Error![2]usize {
        const d: usize = self.hidden_size;
        const hk_dk = std.math.mul(usize, self.linear_num_key_heads, self.linear_key_head_dim) catch return error.LoopShape;
        const two_hk_dk = std.math.mul(usize, 2, hk_dk) catch return error.LoopShape;
        const v_dim = std.math.mul(usize, self.linear_num_value_heads, self.linear_value_head_dim) catch return error.LoopShape;
        const qkv_dim = std.math.add(usize, two_hk_dk, v_dim) catch return error.LoopShape;
        const q_dim = std.math.mul(usize, self.num_attention_heads, self.head_dim) catch return error.LoopShape;
        const q_proj_out = if (self.attn_output_gate) (std.math.mul(usize, 2, q_dim) catch return error.LoopShape) else q_dim;
        const kv_dim = std.math.mul(usize, self.num_key_value_heads, self.head_dim) catch return error.LoopShape;
        const hv: usize = self.linear_num_value_heads;
        const ne: usize = self.num_experts;
        const sh: usize = self.shared_expert_intermediate_size;
        const dims: [2]usize = switch (t) {
            .gdn_qkv => .{ d, qkv_dim },
            .gdn_z => .{ d, v_dim },
            .gdn_a => .{ d, hv },
            .gdn_b => .{ d, hv },
            .gdn_out => .{ v_dim, d },
            .attn_q => .{ d, q_proj_out },
            .attn_k => .{ d, kv_dim },
            .attn_v => .{ d, kv_dim },
            .attn_o => .{ q_dim, d },
            .moe_gate => .{ d, ne },
            .shared_gate => .{ d, sh },
            .shared_up => .{ d, sh },
            .shared_down => .{ sh, d },
        };
        if (dims[0] == 0 or dims[1] == 0) return error.LoopShape;
        return dims;
    }
};

/// Checked manifest of `loop_adapter_mlx.json` (stack-copyable value type, zero heap ownership).
pub const Meta = struct {
    sha256: [32]u8,
    num_passes: u32,
    core_start: u32,
    core_end: u32,
    hc_count: u32,
    hidden_size: u32,
    mixer_layers_buf: [max_mixer_layers]u32 = @splat(0),
    mixer_layers_len: usize = 0,
    mixer_source: MixerSource,
    s_hat_mode: SHatMode,
    coda_lora_layers: u32,
    loop_cd_omega: f32 = 0.0,
    loop_cd_ref: CdRef = .prev,
    loop_cd_rms_mode: CdRmsMode = .global,
    has_dflash_bridges: bool = false,
    delta_rms_match: bool = false,
    sushi_compat: bool = false,
    dtype: WeightDtype,
    tensor_count: u32,

    pub fn coreLen(self: Meta) u32 {
        return self.core_end - self.core_start;
    }

    pub fn codaEnd(self: Meta) u32 {
        return self.core_end +| self.coda_lora_layers;
    }

    pub fn mixerLayers(self: *const Meta) []const u32 {
        return self.mixer_layers_buf[0..self.mixer_layers_len];
    }

    pub fn mixerIndexOf(self: *const Meta, lid: u32) ?usize {
        for (self.mixerLayers(), 0..) |m, idx| {
            if (m == lid) return idx;
        }
        return null;
    }

    /// Pass slot (`1..num_passes-1`) for runtime pass `pass >= 1`, clamped to `num_passes - 1` when `depth > num_passes`.
    pub fn passSlot(self: Meta, pass: usize) usize {
        std.debug.assert(pass >= 1);
        return @min(pass, self.num_passes - 1) - 1;
    }

    /// Effective pass count for a Qwen4 loop export: explicit `--loop-depth` / `loop_depth`,
    /// otherwise `min(num_passes, default_depth)` (`2`).
    pub fn effectiveDepth(self: Meta, spec: LoopSpec) u32 {
        if (spec.depth) |d| return d;
        return @min(self.num_passes, default_depth);
    }

    /// Effective LoopCD-Hidden omega from launch/settings spec, falling back to a nonzero manifest
    /// `loop_cd_omega`, and otherwise to `default_cd_omega` (`0.25`). Explicit `--loopcd-omega 0`
    /// (`spec.cd_omega_given`) disables LoopCD.
    pub fn effectiveCdOmega(self: Meta, spec: LoopSpec, depth_t: usize) f32 {
        if (depth_t < 2) return 0.0;
        if (spec.cd_omega_given or spec.cd_omega != 0) return spec.cd_omega;
        if (self.loop_cd_omega != 0.0) return self.loop_cd_omega;
        return default_cd_omega;
    }

    /// Effective LoopCD-Hidden reference pass from launch/settings spec, defaulting to manifest's `loop_cd_ref` when unset.
    pub fn effectiveCdRef(self: Meta, spec: LoopSpec) CdRef {
        return if (spec.cd_ref_given) spec.cd_ref else self.loop_cd_ref;
    }

    /// Combined content digest covering `sha256`, geometry, mixer config, dtype, and LoRA/LoopCD settings. Never 0.
    pub fn digest(self: *const Meta) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(format ++ "\x00");
        h.update(&self.sha256);
        h.update(std.mem.asBytes(&self.core_start));
        h.update(std.mem.asBytes(&self.core_end));
        h.update(std.mem.asBytes(&self.num_passes));
        h.update(std.mem.asBytes(&self.coda_lora_layers));
        h.update(@tagName(self.mixer_source));
        h.update(@tagName(self.s_hat_mode));
        h.update(@tagName(self.dtype));
        const omega: f32 = if (self.loop_cd_omega == 0.0) 0.0 else self.loop_cd_omega;
        h.update(std.mem.asBytes(&@as(u32, @bitCast(omega))));
        h.update(@tagName(self.loop_cd_ref));
        h.update(@tagName(self.loop_cd_rms_mode));
        const drm: u8 = @intFromBool(self.delta_rms_match);
        const sc: u8 = @intFromBool(self.delta_rms_match and self.sushi_compat);
        h.update(&.{ drm, sc });
        for (self.mixerLayers()) |lid| h.update(std.mem.asBytes(&lid));
        return bundle.finishDigestU64(&h);
    }

    /// Content digest combined with an explicit pass count `depth_t`. Never 0.
    pub fn digestAt(self: *const Meta, depth_t: usize) u64 {
        return bundle.digestAt(self.digest(), depth_t);
    }

    /// Runtime digest combined with an optional verified folded-trunk digest (bit-identical
    /// to `runtimeDigest(spec)` when `folded_digest == null`).
    pub fn runtimeDigestWithFolded(self: *const Meta, spec: LoopSpec, folded_digest: ?u64) u64 {
        const base = self.runtimeDigest(spec);
        const fd = folded_digest orelse return base;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_format ++ "\x00");
        h.update(std.mem.asBytes(&base));
        h.update(std.mem.asBytes(&fd));
        return bundle.finishDigestU64(&h);
    }

    /// Runtime digest combining `digestAt(eff_depth)` with effective LoopCD settings (`eff_omega`, `eff_ref`, `loop_cd_rms_mode`).
    /// Shared by pre-load `probeLoop` and post-load `LoopRuntime` so `coolerPipelineScope` stays identical before and after load.
    pub fn runtimeDigest(self: *const Meta, spec: LoopSpec) u64 {
        const eff_depth = self.effectiveDepth(spec);
        const eff_omega = self.effectiveCdOmega(spec, eff_depth);
        const eff_ref = self.effectiveCdRef(spec);
        const canon_omega: f32 = if (eff_omega == 0.0) 0.0 else eff_omega;
        var h = std.hash.Wyhash.init(self.digestAt(eff_depth));
        h.update(std.mem.asBytes(&@as(u32, @bitCast(canon_omega))));
        const rb: u8 = @backingInt(eff_ref);
        const rms_b: u8 = @backingInt(self.loop_cd_rms_mode);
        h.update(&.{ rb, rms_b });
        return h.final() | 1;
    }
};

/// Computes the exact live-LoRA delta of one Qwen4 adapter pair in public layout:
/// `delta[i, j] = sum_k a_t[i, k] * b_eff_t[k, j]`, so that
/// `x @ W_folded == x @ W_base + (x @ a_t) @ b_eff_t` for `W_folded = W_base + delta`.
/// `a_t` is `[in_dim, rank]`, `b_eff_t` is `[rank, out_dim]` (both BF16/F16 words decoded
/// to f32 by the caller), and `w` is the public `[in_dim, out_dim]` base matrix.
/// This is `((a_t @ b_eff_t)^T)^T` spelled out: the runtime's `loraDown`/`loraUp` pair
/// computes `x·a_t` then `·b`, never transposing either matrix on device.
pub fn addLoraDelta(w: []f32, a_f32: []const f32, b_f32: []const f32, in_dim: usize, rank: usize, out_dim: usize) void {
    std.debug.assert(w.len == in_dim * out_dim);
    std.debug.assert(a_f32.len == in_dim * rank);
    std.debug.assert(b_f32.len == rank * out_dim);
    for (0..in_dim) |i| {
        const a_row = a_f32[i * rank ..][0..rank];
        const w_row = w[i * out_dim ..][0..out_dim];
        for (0..out_dim) |j| {
            var acc: f64 = 0;
            for (0..rank) |k| acc += @as(f64, a_row[k]) * @as(f64, b_f32[k * out_dim + j]);
            w_row[j] = @floatCast(@as(f64, w_row[j]) + acc);
        }
    }
}

/// Decodes one BF16 word to f32 (exact exponent/mantissa shift, round-to-nearest-even-free).
pub fn bf16ToF32(bits: u16) f32 {
    const out: u32 = @as(u32, bits) << 16;
    return @bitCast(out);
}

/// Decodes one F16 word to f32 (IEEE half precision, exact).
pub fn f16ToF32(bits: u16) f32 {
    const sign: u32 = @as(u32, bits & 0x8000) << 16;
    const exp: u32 = (bits >> 10) & 0x1F;
    const frac: u32 = bits & 0x3FF;
    var out: u32 = sign;
    if (exp == 0) {
        if (frac == 0) return @bitCast(out);
        var e: i32 = -14;
        var f: u32 = frac;
        while ((f & 0x400) == 0) : (f <<= 1) e -= 1;
        f &= 0x3FF;
        out |= @as(u32, @intCast(e + 127)) << 23;
        out |= f << 13;
    } else if (exp == 31) {
        out |= 0x7F80_0000 | (frac << 13);
    } else {
        out |= ((exp + 112) << 23) | (frac << 13);
    }
    return @bitCast(out);
}

/// Decodes one adapter word in its manifest dtype to f32.
pub fn wordToF32(wdt: WeightDtype, bits: u16) f32 {
    return switch (wdt) {
        .bfloat16 => bf16ToF32(bits),
        .float16 => f16ToF32(bits),
    };
}

/// Extra core layer slots held past the backbone's `layers` slots at pass count `depth_t`:
/// `0` when `depth_t <= 1`, else `(depth_t - 1) * coreLen()`.
pub fn extraLayers(mt: Meta, depth_t: usize) usize {
    return bundle.extraLayers(mt.core_start, mt.core_end, depth_t);
}

/// Total layer visits of one forward at `depth_t` passes over a backbone of `layers`.
pub fn visits(mt: Meta, layers: usize, depth_t: usize) usize {
    return bundle.visits(mt.core_start, mt.core_end, layers, depth_t);
}

/// Physical layer index run at visit `v`.
pub fn visitLayer(mt: Meta, depth_t: usize, v: usize) usize {
    return bundle.visitLayer(mt.core_start, mt.core_end, depth_t, v);
}

/// Visit index of physical layer `li` in pass `q` (`q` counts only inside the core).
pub fn visitOf(mt: Meta, depth_t: usize, q: usize, li: usize) usize {
    return bundle.visitOf(mt.core_start, mt.core_end, depth_t, q, li);
}

/// True iff `<model_dir>/loop/loop_adapter_mlx.json` exists as a non-empty regular file holding a valid JSON object.
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    return loop_spec.hasBakedManifest(io, model_dir, manifest_filename);
}

/// Reads and validates `loop_adapter_mlx.json` from `dir_path`.
pub fn readMetaFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!Meta {
    const raw = bundle.readDirFile(gpa, io, dir_path, manifest_filename, max_json_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.LoopMissing,
    };
    defer gpa.free(raw);
    return parseMeta(gpa, raw);
}

fn validateDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!void {
    _ = try readMetaFromDir(allocator, io, dir_path);
}

/// Resolves and validates the Qwen4 loop adapter directory:
/// - If `explicit_dir` is set: validates `<explicit_dir>/loop_adapter_mlx.json` and returns an owned copy.
/// - Else: probes `<model_dir>/loop/loop_adapter_mlx.json`; returns `null` if absent, or validated owned path if present.
pub fn resolveDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    explicit_dir: ?[]const u8,
) Error!?[]u8 {
    return bundle.resolveDir(Error, allocator, io, model_dir, explicit_dir, manifest_filename, validateDir);
}

/// Resolves the loop directory for `spec`, honoring the default-off invariant: returns `null` immediately
/// with zero allocations and zero filesystem probes when `!spec.isRequested()`.
pub fn resolveDirForSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    spec: LoopSpec,
) Error!?[]u8 {
    return bundle.resolveDirForSpec(Error, allocator, io, model_dir, spec, manifest_filename, validateDir);
}

/// Validates a `LoopSpec` against an optional loaded `Meta` and backbone `layers`. Returns null when valid,
/// or a launch refusal message naming the offending flag combination.
pub fn refusal(spec: LoopSpec, meta_opt: ?Meta, layers: usize) ?[]const u8 {
    switch (bundle.checkCommonRefusal(spec, false)) {
        .stop => |msg| return msg,
        .active => {},
    }
    const mt = meta_opt orelse return null;
    if (layers > 0 and (mt.core_end > layers or mt.codaEnd() > layers)) {
        return "--loop: the export's core or coda runs past this model's layers";
    }
    const eff_depth = mt.effectiveDepth(spec);
    if (spec.cd_omega != 0 and eff_depth < 2) {
        return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    }
    return null;
}

pub const Error = error{
    LoopMissing,
    LoopFormat,
    LoopMalformed,
    LoopCore,
    LoopPasses,
    LoopMixer,
    LoopSHatMode,
    LoopCdConfig,
    LoopDtype,
    LoopWeightsMissing,
    LoopChecksum,
    LoopHeaderMalformed,
    LoopTensorCount,
    LoopKeyUnexpected,
    LoopKeyMissing,
    LoopShape,
    LoopNonFinite,
    LoopAdapterLayers,
    OutOfMemory,
};

pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoopMissing => "no readable " ++ manifest_filename ++ " in the loop directory",
        error.LoopFormat => manifest_filename ++ " format is not " ++ format,
        error.LoopMalformed => manifest_filename ++ " is not a valid JSON object with the required fields",
        error.LoopCore => manifest_filename ++ " core_start/core_end/coda_lora_layers are out of range for this model",
        error.LoopPasses => manifest_filename ++ " num_passes is not in 2.." ++ std.fmt.comptimePrint("{d}", .{max_depth}),
        error.LoopMixer => manifest_filename ++ " mixer_layers or mixer_source is invalid",
        error.LoopSHatMode => manifest_filename ++ " s_hat_mode is neither mul_ref_rms nor rms_match",
        error.LoopCdConfig => manifest_filename ++ " loop_cd_omega, loop_cd_ref, or loop_cd_rms_mode is invalid",
        error.LoopDtype => manifest_filename ++ " dtype is neither bfloat16 nor float16",
        error.LoopWeightsMissing => "no readable " ++ weights_filename ++ " in the loop directory",
        error.LoopChecksum => weights_filename ++ " SHA-256 does not match " ++ manifest_filename,
        error.LoopHeaderMalformed => weights_filename ++ " has a malformed safetensors header or out-of-bounds offsets",
        error.LoopTensorCount => weights_filename ++ " tensor count does not match " ++ manifest_filename ++ " tensor_count",
        error.LoopKeyUnexpected => weights_filename ++ " contains an unexpected or mismatched tensor key",
        error.LoopKeyMissing => weights_filename ++ " is missing a required entry, mixer, or paired LoRA tensor",
        error.LoopShape => "a tensor in " ++ weights_filename ++ " has a mismatched dtype, zero/overflowing dimension, or wrong shape",
        error.LoopNonFinite => "a tensor in " ++ weights_filename ++ " holds a NaN or infinity",
        error.LoopAdapterLayers => "a LoRA tensor targets a layer outside core/coda or an incompatible attention layer type",
        error.LoopRefused => "incompatible --loop / --loop-depth / --loopcd-* flag combination",
        error.OutOfMemory => "out of memory reading the Qwen4 loop adapter",
        else => @errorName(err),
    };
}

const jsonU32 = bundle.jsonU32;
const jsonF64 = bundle.jsonF64;

pub fn parseMeta(gpa: std.mem.Allocator, raw: []const u8) Error!Meta {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoopMalformed;
    const o = p.value.object;

    const fmt_v = o.get("format") orelse return error.LoopFormat;
    if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, format)) return error.LoopFormat;

    const sha = bundle.jsonHex32(o, "sha256") orelse return error.LoopMalformed;

    const num_passes = jsonU32(o.get("num_passes")) orelse return error.LoopPasses;
    if (num_passes < 2 or num_passes > max_depth) return error.LoopPasses;

    const core_start = jsonU32(o.get("core_start")) orelse return error.LoopCore;
    const core_end = jsonU32(o.get("core_end")) orelse return error.LoopCore;
    if (core_start >= core_end) return error.LoopCore;

    const hc_count = jsonU32(o.get("hc_count")) orelse return error.LoopMalformed;
    const hidden_size = jsonU32(o.get("hidden_size")) orelse return error.LoopMalformed;
    if (hc_count == 0 or hidden_size == 0) return error.LoopMalformed;

    var mixer_buf: [max_mixer_layers]u32 = @splat(0);
    var mixer_len: usize = 0;
    const ml_v = o.get("mixer_layers") orelse return error.LoopMixer;
    if (ml_v != .array or ml_v.array.items.len > max_mixer_layers) return error.LoopMixer;
    for (ml_v.array.items) |item| {
        const lid = jsonU32(item) orelse return error.LoopMixer;
        if (lid < core_start or lid >= core_end) return error.LoopMixer;
        if (mixer_len > 0 and lid <= mixer_buf[mixer_len - 1]) return error.LoopMixer;
        mixer_buf[mixer_len] = lid;
        mixer_len += 1;
    }

    const ms_v = o.get("mixer_source") orelse return error.LoopMixer;
    if (ms_v != .string) return error.LoopMixer;
    const mixer_source = std.meta.stringToEnum(MixerSource, ms_v.string) orelse return error.LoopMixer;

    const sh_v = o.get("s_hat_mode") orelse return error.LoopSHatMode;
    if (sh_v != .string) return error.LoopSHatMode;
    const s_hat_mode = std.meta.stringToEnum(SHatMode, sh_v.string) orelse return error.LoopSHatMode;

    const coda_lora_layers = jsonU32(o.get("coda_lora_layers")) orelse return error.LoopCore;
    _ = std.math.add(u32, core_end, coda_lora_layers) catch return error.LoopCore;

    var cd_omega: f32 = 0.0;
    if (o.get("loop_cd_omega")) |ov| {
        const f = jsonF64(ov) orelse return error.LoopCdConfig;
        if (!std.math.isFinite(f) or f < 0 or f > max_cd_omega) return error.LoopCdConfig;
        cd_omega = @floatCast(f);
    }

    var cd_ref: CdRef = .prev;
    if (o.get("loop_cd_ref")) |rv| {
        if (rv != .string) return error.LoopCdConfig;
        cd_ref = std.meta.stringToEnum(CdRef, rv.string) orelse return error.LoopCdConfig;
    }

    var cd_rms_mode: CdRmsMode = .global;
    if (o.get("loop_cd_rms_mode")) |mv| {
        if (mv != .string) return error.LoopCdConfig;
        cd_rms_mode = std.meta.stringToEnum(CdRmsMode, mv.string) orelse return error.LoopCdConfig;
    }

    const has_dflash_bridges = bundle.jsonBoolOpt(o, "has_dflash_bridges") catch return error.LoopMalformed;
    const delta_rms_match = bundle.jsonBoolOpt(o, "delta_rms_match") catch return error.LoopMalformed;
    const sushi_compat = bundle.jsonBoolOpt(o, "sushi_compat") catch return error.LoopMalformed;

    inline for (.{ "strip_zero_loras", "loop_cd_rms_match" }) |opt_bool_key| {
        if (o.get(opt_bool_key)) |bv| {
            if (bv != .bool) return error.LoopMalformed;
        }
    }
    inline for (.{ "max_trained_passes", "gate_lora_rank", "coda_gate_lora_rank" }) |opt_u32_key| {
        if (o.get(opt_u32_key)) |uv| {
            if (jsonU32(uv) == null) return error.LoopMalformed;
        }
    }

    const dt_v = o.get("dtype") orelse return error.LoopDtype;
    if (dt_v != .string) return error.LoopDtype;
    const dtype = std.meta.stringToEnum(WeightDtype, dt_v.string) orelse return error.LoopDtype;

    const tensor_count = jsonU32(o.get("tensor_count")) orelse return error.LoopMalformed;
    if (tensor_count == 0) return error.LoopMalformed;

    return .{
        .sha256 = sha,
        .num_passes = num_passes,
        .core_start = core_start,
        .core_end = core_end,
        .hc_count = hc_count,
        .hidden_size = hidden_size,
        .mixer_layers_buf = mixer_buf,
        .mixer_layers_len = mixer_len,
        .mixer_source = mixer_source,
        .s_hat_mode = s_hat_mode,
        .coda_lora_layers = coda_lora_layers,
        .loop_cd_omega = cd_omega,
        .loop_cd_ref = cd_ref,
        .loop_cd_rms_mode = cd_rms_mode,
        .has_dflash_bridges = has_dflash_bridges,
        .delta_rms_match = delta_rms_match,
        .sushi_compat = sushi_compat,
        .dtype = dtype,
        .tensor_count = tensor_count,
    };
}

/// One pre-folded LoRA matrix pair stored as raw BF16/F16 words (`a_t: [in_dim, rank]`, `b_eff_t: [rank, out_dim]`).
pub const LoraPair = struct {
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    rank: u32 = 0,
    a_t: []u16 = &.{},
    b_eff_t: []u16 = &.{},

    pub fn present(self: LoraPair) bool {
        return self.rank > 0;
    }

    pub fn residentBytes(self: LoraPair) u64 {
        return (@as(u64, self.a_t.len) + self.b_eff_t.len) * @sizeOf(u16);
    }

    pub fn deinit(self: *LoraPair, gpa: std.mem.Allocator) void {
        if (self.a_t.len > 0) gpa.free(self.a_t);
        if (self.b_eff_t.len > 0) gpa.free(self.b_eff_t);
        self.* = .{};
    }
};

/// All optional LoRA pairs for a single layer (at one core pass or in the coda).
pub const LayerLoras = struct {
    targets: [Target.count]LoraPair = @splat(.{}),

    pub fn get(self: *const LayerLoras, t: Target) ?*const LoraPair {
        const p = &self.targets[@backingInt(t)];
        return if (p.present()) p else null;
    }

    pub fn residentBytes(self: *const LayerLoras) u64 {
        var total: u64 = 0;
        for (self.targets) |p| total += p.residentBytes();
        return total;
    }

    pub fn deinit(self: *LayerLoras, gpa: std.mem.Allocator) void {
        for (&self.targets) |*p| p.deinit(gpa);
    }
};

/// Shared `FourStreamWorkspaceEntry` projection + per-pass gates (`passes - 1` entries).
pub const WorkspaceEntry = struct {
    norm_s: []f32 = &.{}, // [hc, D]
    norm_a: []f32 = &.{}, // [hc, D]
    entry_a_t: []u16 = &.{}, // [2 * hc * D, r_entry]
    entry_b_t: []u16 = &.{}, // [r_entry, hc * D]
    rank: u32 = 0,
    /// Per-pass (`p = 1..num_passes-1`) F32 `[hc, D]` gates.
    gs_tanh: [][]f32 = &.{},
    gm: [][]f32 = &.{},

    pub fn residentBytes(self: *const WorkspaceEntry) u64 {
        var total: u64 = (@as(u64, self.norm_s.len) + self.norm_a.len) * @sizeOf(f32);
        total += (@as(u64, self.entry_a_t.len) + self.entry_b_t.len) * @sizeOf(u16);
        for (self.gs_tanh) |g| total += @as(u64, g.len) * @sizeOf(f32);
        for (self.gm) |g| total += @as(u64, g.len) * @sizeOf(f32);
        return total;
    }

    pub fn deinit(self: *WorkspaceEntry, gpa: std.mem.Allocator) void {
        if (self.norm_s.len > 0) gpa.free(self.norm_s);
        if (self.norm_a.len > 0) gpa.free(self.norm_a);
        if (self.entry_a_t.len > 0) gpa.free(self.entry_a_t);
        if (self.entry_b_t.len > 0) gpa.free(self.entry_b_t);
        for (self.gs_tanh) |g| if (g.len > 0) gpa.free(g);
        if (self.gs_tanh.len > 0) gpa.free(self.gs_tanh);
        for (self.gm) |g| if (g.len > 0) gpa.free(g);
        if (self.gm.len > 0) gpa.free(self.gm);
        self.* = .{};
    }
};

/// One `GroupedCrossPassMixer` at layer `layer_id` + per-pass `(one_plus_dkappa, gamma)` coeffs.
pub const CrossMixer = struct {
    layer_id: u32 = 0,
    norm: []f32 = &.{}, // [hc, D]
    mix_a_t: []u16 = &.{}, // [hc * D, r_mix]
    mix_b_t: []u16 = &.{}, // [r_mix, hc * D]
    rank: u32 = 0,
    /// Per-pass (`p = 1..num_passes-1`) F32 `[hc, D]` residual coeffs.
    one_plus_dkappa: [][]f32 = &.{},
    gamma: [][]f32 = &.{},

    pub fn residentBytes(self: *const CrossMixer) u64 {
        var total: u64 = @as(u64, self.norm.len) * @sizeOf(f32);
        total += (@as(u64, self.mix_a_t.len) + self.mix_b_t.len) * @sizeOf(u16);
        for (self.one_plus_dkappa) |g| total += @as(u64, g.len) * @sizeOf(f32);
        for (self.gamma) |g| total += @as(u64, g.len) * @sizeOf(f32);
        return total;
    }

    pub fn deinit(self: *CrossMixer, gpa: std.mem.Allocator) void {
        if (self.norm.len > 0) gpa.free(self.norm);
        if (self.mix_a_t.len > 0) gpa.free(self.mix_a_t);
        if (self.mix_b_t.len > 0) gpa.free(self.mix_b_t);
        for (self.one_plus_dkappa) |g| if (g.len > 0) gpa.free(g);
        if (self.one_plus_dkappa.len > 0) gpa.free(self.one_plus_dkappa);
        for (self.gamma) |g| if (g.len > 0) gpa.free(g);
        if (self.gamma.len > 0) gpa.free(self.gamma);
        self.* = .{};
    }
};

/// A whole checked `Looped-Qwen3.8-Flash-Next` adapter in host memory, ready to upload to Cooler GPU tensors.
pub const Loaded = struct {
    gpa: std.mem.Allocator,
    meta: Meta,
    entry: WorkspaceEntry = .{},
    /// One entry per `meta.mixerLayers()`.
    mixers: []CrossMixer = &.{},
    /// Flat `[pass_slots * core_len]` core LoRAs indexed as `[slot * core_len + (lid - core_start)]`.
    core_loras: []LayerLoras = &.{},
    /// Flat `[coda_lora_layers]` coda LoRAs indexed as `[lid - core_end]`.
    coda_loras: []LayerLoras = &.{},

    pub fn deinit(self: *Loaded) void {
        self.entry.deinit(self.gpa);
        for (self.mixers) |*m| m.deinit(self.gpa);
        if (self.mixers.len > 0) self.gpa.free(self.mixers);
        for (self.core_loras) |*l| l.deinit(self.gpa);
        if (self.core_loras.len > 0) self.gpa.free(self.core_loras);
        for (self.coda_loras) |*l| l.deinit(self.gpa);
        if (self.coda_loras.len > 0) self.gpa.free(self.coda_loras);
        self.* = undefined;
    }

    pub fn coreLayer(self: *const Loaded, pass_slot: usize, lid: u32) *const LayerLoras {
        const cl: usize = self.meta.coreLen();
        return &self.core_loras[pass_slot * cl + (lid - self.meta.core_start)];
    }

    pub fn codaLayer(self: *const Loaded, lid: u32) ?*const LayerLoras {
        if (lid < self.meta.core_end) return null;
        const off: usize = lid - self.meta.core_end;
        if (off >= self.coda_loras.len) return null;
        return &self.coda_loras[off];
    }

    /// Combined content digest covering `sha256`, geometry, mixer config, and LoRA/LoopCD settings. Never 0.
    pub fn digest(self: *const Loaded) u64 {
        return self.meta.digest();
    }

    /// Content digest combined with an explicit pass count `depth_t`. Never 0.
    pub fn digestAt(self: *const Loaded, depth_t: usize) u64 {
        return self.meta.digestAt(depth_t);
    }

    /// Content digest combined with `depth_t` and an optional verified folded-trunk digest.
    /// Bit-identical to `digestAt(depth_t)` when `folded_digest == null` (live LoRA), and strictly
    /// distinct whenever a folded trunk is active so prefix-cache entries and sealed plans never collide.
    pub fn digestWithFolded(self: *const Loaded, depth_t: usize, folded_digest: ?u64) u64 {
        const base = self.digestAt(depth_t);
        const fd = folded_digest orelse return base;
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_format ++ "\x00");
        h.update(std.mem.asBytes(&base));
        h.update(std.mem.asBytes(&fd));
        return bundle.finishDigestU64(&h);
    }

    /// Resident device weight bytes across entry, mixers, and all core + coda LoRA pairs (excludes ignored `dflash_bridges.*`).
    pub fn residentBytes(self: *const Loaded) u64 {
        var total = self.entry.residentBytes();
        for (self.mixers) |*m| total += m.residentBytes();
        for (self.core_loras) |*l| total += l.residentBytes();
        for (self.coda_loras) |*l| total += l.residentBytes();
        return total;
    }
};

/// Fast header-only estimate of resident GPU weight bytes for cold-load billing (`< 1 ms`, skips reading the weight body
/// and skips any optional `dflash_bridges.*` tensors).
pub fn estimateResidentBytesFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!u64 {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    var hdr = bundle.readSafetensorsHeaderFile(gpa, io, d, weights_filename, max_json_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.LoopWeightsMissing,
        error.Malformed => error.LoopHeaderMalformed,
    };
    defer hdr.deinit();
    const obj = hdr.object();
    var total: u64 = 0;
    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (std.mem.startsWith(u8, key, "dflash_bridges.")) continue;
        // When an `mlx/` v4 bundle ships both raw (`gm`, `gamma`, `one_plus_dkappa`) and
        // `*_tanh` bounded gates, only the `*_tanh` tensor stays resident on device.
        if (hasTanhSibling(obj, key)) continue;
        const entry = parseTensorHeader(kv.value_ptr.*, hdr.data_len) catch return error.LoopHeaderMalformed;
        total +|= entry.end - entry.start;
    }
    return total;
}

// ── folded trunk (`folded_trunk.safetensors`) verification ────────────────

const max_folded_hdr_bytes: u64 = 16 << 20;

/// True when `SUSHI_LOOP_LIVE` requests live LoRA (bypassing any `folded_trunk.safetensors`).
pub fn liveOverrideOn() bool {
    return bundle.envFlagOn("SUSHI_LOOP_LIVE");
}

/// Verified header metadata of `<loop_dir>/folded_trunk.safetensors`.
pub const FoldedMeta = struct {
    adapter_sha256: [32]u8,
    base_trunk_sha256: [32]u8,
    rate_n: u32,
    core_start: u32,
    core_end: u32,
    coda_layers: u32,
    calib_rows: u64,
    header_sha256: [32]u8,
    resident_bytes: u64,

    pub fn digest(self: *const FoldedMeta) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(folded_format ++ "\x00");
        h.update(&self.header_sha256);
        h.update(std.mem.asBytes(&self.rate_n));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

/// Result of verifying `<loop_dir>/folded_trunk.safetensors`; callers fall back to live LoRA
/// on `.absent`, `.skipped_live_env`, or `.mismatch` (never fail catastrophically).
pub const FoldedCheck = union(enum) {
    absent,
    skipped_live_env,
    verified: FoldedMeta,
    mismatch: []const u8,
};

/// Per-projection base representation recorded in the folded file's per-tensor `__metadata__` companion.
/// The encoder writes `<base>.rep` (`stq` | `affine8` | `bf16`) next to each folded bank; the verifier
/// requires it so a folded STQ bank is never silently bound onto an affine layer (or vice versa).
pub const FoldedRep = enum {
    stq,
    affine8,
    bf16,

    pub fn tag(self: FoldedRep) []const u8 {
        return switch (self) {
            .stq => folded_rep_stq,
            .affine8 => folded_rep_affine8,
            .bf16 => folded_rep_bf16,
        };
    }

    pub fn fromTag(s: []const u8) ?FoldedRep {
        if (std.mem.eql(u8, s, folded_rep_stq)) return .stq;
        if (std.mem.eql(u8, s, folded_rep_affine8)) return .affine8;
        if (std.mem.eql(u8, s, folded_rep_bf16)) return .bf16;
        return null;
    }
};

fn checkFoldedEntry(root: std.json.ObjectMap, name: []const u8, want_dtype: []const u8, want_shape: []const usize, data_len: u64, bytes_out: *u64) bool {
    const tv = root.get(name) orelse return false;
    if (tv != .object) return false;
    const t = tv.object;
    const dt = t.get("dtype") orelse return false;
    if (dt != .string or !std.mem.eql(u8, dt.string, want_dtype)) return false;
    const sh = t.get("shape") orelse return false;
    if (sh != .array or sh.array.items.len != want_shape.len) return false;
    var elems: u64 = 1;
    for (sh.array.items, want_shape) |got_d, want_d| {
        if (got_d != .integer or got_d.integer < 0) return false;
        const d_u: u64 = @intCast(got_d.integer);
        if (d_u != want_d) return false;
        elems = std.math.mul(u64, elems, d_u) catch return false;
    }
    const item_bytes: u64 = bundle.safetensorsElemBytes(want_dtype) orelse return false;
    const want_bytes = std.math.mul(u64, elems, item_bytes) catch return false;
    const off = t.get("data_offsets") orelse return false;
    if (off != .array or off.array.items.len != 2) return false;
    if (off.array.items[0] != .integer or off.array.items[1] != .integer) return false;
    if (off.array.items[0].integer < 0 or off.array.items[1].integer < 0) return false;
    const lo: u64 = @intCast(off.array.items[0].integer);
    const hi: u64 = @intCast(off.array.items[1].integer);
    if (lo > hi or hi > data_len or hi - lo != want_bytes) return false;
    bytes_out.* +|= want_bytes;
    return true;
}

/// One adapted projection the folded file must carry: pass slot (`0` = coda, `1..num_passes-1` =
/// core pass, each trained pass folding to its own bank), base suffix, public `[in, out]` dims,
/// and the base representation it was re-encoded in.
pub const FoldedProj = struct {
    pass: u32,
    layer: u32,
    target: Target,
    in_dim: usize,
    out_dim: usize,
    rep: FoldedRep,
};

/// Fast (`< 2 ms`) deterministic SHA-256 over the pack's base trunk for `adapted_layers`.
/// Prefers invariant unquantized, untuned checkpoint anchors (`attn_hyper_connection.block_inject_weight.weight`
/// and `mlp_hyper_connection.block_inject_weight.weight`, hashing `(canon_name, dtype, shape, first 4 KB)`)
/// across all Qwen4 key prefixes (`language_model.model.`, `model.language_model.`, `model.`, bare `layers.`)
/// so the digest is identical across safetensors `__metadata__` stamps (e.g. `pack_revision`),
/// BF16 source checkpoints, and STQ bitwidths of the same checkpoint, while changing on any checkpoint
/// or anchor weight change. Falls back to `v1` shard-header hashing only for synthetic header-only
/// fixtures lacking anchors; malformed, truncated, partial, or unsafe-path anchor shards fail closed.
pub fn computeBaseTrunkSha256Qwen4(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    adapted_layers: []const u32,
    geom_layers: u32,
) ![32]u8 {
    if (pack_dir.len == 0 or adapted_layers.len == 0) return error.BaseTrunkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseTrunkMissing;
    defer dir.close(io);

    const sorted_layers = try gpa.dupe(u32, adapted_layers);
    defer gpa.free(sorted_layers);
    std.mem.sortUnstable(u32, sorted_layers, {}, std.sort.asc(u32));

    // Try invariant anchor fingerprint (v2) first; fail closed on malformed/corrupt shards.
    if (computeInvariantAnchorSha256Qwen4(gpa, io, dir, sorted_layers) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseTrunkMissing,
    }) |digest| {
        return digest;
    }

    return computeBaseTrunkSha256Qwen4V1(gpa, io, dir, sorted_layers, geom_layers);
}

/// Verifies `want` against `pack_dir`'s `v2` invariant Qwen4 anchor digest first, falling back to
/// legacy `v1` shard-header verification for already-shipped folded trunks on their exact pack.
/// Malformed/corrupt anchor shards fail closed without consulting `v1`.
fn matchesBaseTrunkSha256Qwen4(
    gpa: std.mem.Allocator,
    io: std.Io,
    pack_dir: []const u8,
    adapted_layers: []const u32,
    geom_layers: u32,
    want: *const [32]u8,
) error{ BaseTrunkMissing, OutOfMemory }!bool {
    if (pack_dir.len == 0 or adapted_layers.len == 0) return error.BaseTrunkMissing;
    var dir = std.Io.Dir.cwd().openDir(io, pack_dir, .{ .iterate = true }) catch return error.BaseTrunkMissing;
    defer dir.close(io);

    const sorted_layers = try gpa.dupe(u32, adapted_layers);
    defer gpa.free(sorted_layers);
    std.mem.sortUnstable(u32, sorted_layers, {}, std.sort.asc(u32));

    const v2_opt = computeInvariantAnchorSha256Qwen4(gpa, io, dir, sorted_layers) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.BaseTrunkMissing,
    };
    if (v2_opt) |v2| {
        if (std.mem.eql(u8, &v2, want)) return true;
        // Legacy v1 compatibility for already-shipped folded_trunk.safetensors on their exact pack.
        const v1 = computeBaseTrunkSha256Qwen4V1(gpa, io, dir, sorted_layers, geom_layers) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => false,
        };
        return std.mem.eql(u8, &v1, want);
    }
    const v1 = try computeBaseTrunkSha256Qwen4V1(gpa, io, dir, sorted_layers, geom_layers);
    return std.mem.eql(u8, &v1, want);
}

/// Legacy `v1` shard-header + file-size SHA-256 over the pack's base trunk shards for `sorted_layers`.
fn computeBaseTrunkSha256Qwen4V1(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sorted_layers: []const u32,
    geom_layers: u32,
) error{ BaseTrunkMissing, OutOfMemory }![32]u8 {
    var shards: std.ArrayList([]u8) = .empty;
    defer {
        for (shards.items) |s| gpa.free(s);
        shards.deinit(gpa);
    }
    var seen = std.StringHashMap(void).init(gpa);
    defer seen.deinit();

    // Prefer the pack index (the Sushi STQ pack resolves every adapted bank through it);
    // fall back to per-layer `trunk-stq-L<i>` / `trunk-L<i>` shards, then every model shard.
    var resolved_all = true;
    if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(64 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.BaseTrunkMissing,
        };
        defer parsed.deinit();
        if (parsed.value == .object) {
            if (parsed.value.object.get("weight_map")) |wm_v| {
                if (wm_v == .object) {
                    wm: for (sorted_layers) |li| {
                        var kb: [192]u8 = undefined;
                        // Probe the bank/weight keys of every adapted target for this layer.
                        inline for (std.enums.values(Target)) |tgt| {
                            const k = std.fmt.bufPrint(&kb, "language_model.model.layers.{d}.{s}", .{ li, tgt.baseSuffix() }) catch "";
                            for ([_][]const u8{ ".trellis", ".suh", ".weight" }) |leaf| {
                                var kk: [224]u8 = undefined;
                                const full = std.fmt.bufPrint(&kk, "{s}{s}", .{ k, leaf }) catch continue;
                                if (wm_v.object.get(full)) |fv| if (fv == .string) {
                                    bundle.addUniqueShard(gpa, &shards, &seen, fv.string) catch {
                                        resolved_all = false;
                                        break :wm;
                                    };
                                };
                            }
                        }
                    }
                } else resolved_all = false;
            } else resolved_all = false;
        } else resolved_all = false;
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => resolved_all = false,
    }
    if (!resolved_all or shards.items.len == 0) {
        // Per-layer fallback: every adapted layer's trunk shards must exist.
        var all_per_layer = shards.items.len == 0;
        if (all_per_layer) {
            for (sorted_layers) |li| {
                if (li >= geom_layers) {
                    all_per_layer = false;
                    break;
                }
                var nb: [48]u8 = undefined;
                const stq_name = std.fmt.bufPrint(&nb, "trunk-stq-L{d:0>2}.safetensors", .{li}) catch "";
                var nb2: [48]u8 = undefined;
                const aff_name = std.fmt.bufPrint(&nb2, "trunk-L{d:0>2}.safetensors", .{li}) catch "";
                if (!bundle.isRegularFile(io, dir, stq_name) and !bundle.isRegularFile(io, dir, aff_name)) {
                    all_per_layer = false;
                    break;
                }
            }
        }
        if (all_per_layer and shards.items.len == 0) {
            for (sorted_layers) |li| {
                var nb: [48]u8 = undefined;
                const stq_name = std.fmt.bufPrint(&nb, "trunk-stq-L{d:0>2}.safetensors", .{li}) catch return error.BaseTrunkMissing;
                if (bundle.isRegularFile(io, dir, stq_name)) {
                    bundle.addUniqueShard(gpa, &shards, &seen, stq_name) catch return error.OutOfMemory;
                }
                var nb2: [48]u8 = undefined;
                const aff_name = std.fmt.bufPrint(&nb2, "trunk-L{d:0>2}.safetensors", .{li}) catch return error.BaseTrunkMissing;
                if (bundle.isRegularFile(io, dir, aff_name)) {
                    bundle.addUniqueShard(gpa, &shards, &seen, aff_name) catch return error.OutOfMemory;
                }
            }
        }
        if (shards.items.len == 0) {
            bundle.collectModelShards(gpa, io, dir, &shards, &seen) catch |ce| return switch (ce) {
                error.OutOfMemory => error.OutOfMemory,
                else => error.BaseTrunkMissing,
            };
        }
    }
    if (shards.items.len == 0) return error.BaseTrunkMissing;

    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("sushi-qwen4-base-trunk-v1\n");
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, sorted_layers.len, .little);
    h.update(&len_buf);
    for (sorted_layers) |li| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, li, .little);
        h.update(&lb);
    }
    bundle.hashSafetensorsShardHeaders(gpa, io, dir, shards.items, max_folded_hdr_bytes, &h) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.BaseTrunkMissing,
    };
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Computes the `v2` checkpoint-invariant SHA-256 over Qwen4's unquantized hyper-connection
/// `block_inject_weight.weight` anchors for every layer in `sorted_layers`.
/// Returns `null` ONLY when anchors are cleanly absent (synthetic header-only fixtures); returns
/// `error.Malformed` on corrupted headers, truncated payloads, unsafe paths, or partial anchors.
fn computeInvariantAnchorSha256Qwen4(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sorted_layers: []const u32,
) error{ OutOfMemory, Malformed }!?[32]u8 {
    const anchor_tails = [_][]const u8{
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
    };

    var base_h = std.crypto.hash.sha2.Sha256.init(.{});
    base_h.update("sushi-qwen4-base-trunk-v2\n");
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, sorted_layers.len, .little);
    base_h.update(&len_buf);
    for (sorted_layers) |li| {
        var lb: [4]u8 = undefined;
        std.mem.writeInt(u32, &lb, li, .little);
        base_h.update(&lb);
    }

    // 1. Indexed pack path (`model.safetensors.index.json`, cached single-open shards).
    if (dir.readFileAlloc(io, "model.safetensors.index.json", gpa, .limited(64 << 20))) |idx_raw| {
        defer gpa.free(idx_raw);
        const parsed = std.json.parseFromSlice(std.json.Value, gpa, idx_raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.Malformed,
        };
        defer parsed.deinit();
        if (parsed.value != .object) return error.Malformed;
        const wm_v = parsed.value.object.get("weight_map") orelse return error.Malformed;
        if (wm_v != .object) return error.Malformed;
        const wm = wm_v.object;

        var h = base_h;
        var cache = bundle.ShardHeaderCache.init(gpa, io, dir, max_folded_hdr_bytes);
        defer cache.deinit();
        var any_found = false;
        var any_missing = false;
        for (sorted_layers) |li| {
            for (anchor_tails) |tail| {
                var cb: [160]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k1b: [192]u8 = undefined;
                const k1 = std.fmt.bufPrint(&k1b, "language_model.model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k2b: [192]u8 = undefined;
                const k2 = std.fmt.bufPrint(&k2b, "model.language_model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k3b: [176]u8 = undefined;
                const k3 = std.fmt.bufPrint(&k3b, "model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                const match: ?struct { []const u8, []const u8 } = blk: {
                    for ([_][]const u8{ k1, k2, k3, canon }) |cand| {
                        if (wm.get(cand)) |fv| {
                            if (fv != .string) return error.Malformed;
                            break :blk .{ cand, fv.string };
                        }
                    }
                    break :blk null;
                };
                if (match) |kv| {
                    any_found = true;
                    if (any_missing) return error.Malformed;
                    const key, const fname = kv;
                    if (!bundle.isSafeSubPath(fname)) return error.Malformed;
                    const opened = cache.get(fname) catch |e| return switch (e) {
                        error.OutOfMemory => error.OutOfMemory,
                        error.Missing, error.Malformed => error.Malformed,
                    };
                    const hit = bundle.hashSafetensorsTensorHeadNamed(io, opened.file, &opened.hdr, key, canon, &h) catch return error.Malformed;
                    if (!hit) return error.Malformed;
                } else {
                    any_missing = true;
                    if (any_found) return error.Malformed;
                }
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
        return null;
    } else |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FileNotFound => {},
        else => return error.Malformed,
    }

    // 2. Un-indexed per-layer `trunk-L{li:02d}.safetensors` fallback.
    var per_layer_partial = false;
    var all_per_layer = true;
    for (sorted_layers) |li| {
        var nb: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "trunk-L{d:0>2}.safetensors", .{li}) catch {
            all_per_layer = false;
            break;
        };
        if (!bundle.isRegularFile(io, dir, name)) {
            all_per_layer = false;
            break;
        }
    }
    if (all_per_layer) {
        var h = base_h;
        var any_found = false;
        var any_missing = false;
        for (sorted_layers) |li| {
            var nb: [48]u8 = undefined;
            const fname = std.fmt.bufPrint(&nb, "trunk-L{d:0>2}.safetensors", .{li}) catch return error.Malformed;
            var opened = bundle.openSafetensorsHeaderFile(gpa, io, dir, fname, max_folded_hdr_bytes) catch |e| return switch (e) {
                error.OutOfMemory => error.OutOfMemory,
                error.Missing, error.Malformed => error.Malformed,
            };
            defer opened.deinit(io);
            for (anchor_tails) |tail| {
                var cb: [160]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k1b: [192]u8 = undefined;
                const k1 = std.fmt.bufPrint(&k1b, "language_model.model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k2b: [192]u8 = undefined;
                const k2 = std.fmt.bufPrint(&k2b, "model.language_model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k3b: [176]u8 = undefined;
                const k3 = std.fmt.bufPrint(&k3b, "model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                const hit = bundle.hashFirstMatchingTensorHead(io, &opened, &.{ k1, k2, k3, canon }, canon, &h) catch return error.Malformed;
                if (hit) any_found = true else any_missing = true;
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
        if (any_found) per_layer_partial = true;
    }

    // 3. Un-indexed single-shard (`model-trunk.safetensors` / `model.safetensors`) fallback.
    for ([_][]const u8{ "model-trunk.safetensors", "model.safetensors" }) |single_name| {
        if (!bundle.isRegularFile(io, dir, single_name)) continue;
        var opened = bundle.openSafetensorsHeaderFile(gpa, io, dir, single_name, max_folded_hdr_bytes) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Missing, error.Malformed => error.Malformed,
        };
        defer opened.deinit(io);
        var h = base_h;
        var any_found = false;
        var any_missing = false;
        for (sorted_layers) |li| {
            for (anchor_tails) |tail| {
                var cb: [160]u8 = undefined;
                const canon = std.fmt.bufPrint(&cb, "layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k1b: [192]u8 = undefined;
                const k1 = std.fmt.bufPrint(&k1b, "language_model.model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k2b: [192]u8 = undefined;
                const k2 = std.fmt.bufPrint(&k2b, "model.language_model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                var k3b: [176]u8 = undefined;
                const k3 = std.fmt.bufPrint(&k3b, "model.layers.{d}.{s}", .{ li, tail }) catch return error.Malformed;
                const hit = bundle.hashFirstMatchingTensorHead(io, &opened, &.{ k1, k2, k3, canon }, canon, &h) catch return error.Malformed;
                if (hit) any_found = true else any_missing = true;
            }
        }
        if (!any_missing) {
            var out: [32]u8 = undefined;
            h.final(&out);
            return out;
        }
        if (any_found) return error.Malformed;
    }

    if (per_layer_partial) return error.Malformed;
    return null;
}

fn foldedTensorBase(buf: *[256]u8, p: FoldedProj) ?[]const u8 {
    return if (p.pass == 0)
        std.fmt.bufPrint(buf, "coda.language_model.model.layers.{d}.{s}", .{ p.layer, p.target.baseSuffix() }) catch null
    else
        std.fmt.bufPrint(buf, "pass.{d}.language_model.model.layers.{d}.{s}", .{ p.pass, p.layer, p.target.baseSuffix() }) catch null;
}

fn verifyFoldedProj(root: std.json.ObjectMap, md: std.json.ObjectMap, p: FoldedProj, rate_n: u32, data_len: u64, bytes_out: *u64) bool {
    if (p.in_dim == 0 or p.out_dim == 0) return false;
    var bb: [256]u8 = undefined;
    const base = foldedTensorBase(&bb, p) orelse return false;
    // Required representation tag: `<base>.rep` in the global `__metadata__` (encoder-written).
    var rk: [320]u8 = undefined;
    const rep_name = std.fmt.bufPrint(&rk, "{s}.rep", .{base}) catch return false;
    const rep_s = bundle.metaStr(md, rep_name) orelse return false;
    const rep = FoldedRep.fromTag(rep_s) orelse return false;
    if (rep != p.rep) return false;
    switch (p.rep) {
        .stq => {
            if (p.in_dim % 16 != 0 or p.out_dim % 16 != 0) return false;
            const rn: usize = rate_n;
            var tb: [320]u8 = undefined;
            const t_name = std.fmt.bufPrint(&tb, "{s}.trellis", .{base}) catch return false;
            var ub: [320]u8 = undefined;
            const u_name = std.fmt.bufPrint(&ub, "{s}.suh", .{base}) catch return false;
            var vb: [320]u8 = undefined;
            const v_name = std.fmt.bufPrint(&vb, "{s}.svh", .{base}) catch return false;
            const t_sh = [3]usize{ p.in_dim / 16, p.out_dim / 16, rn };
            const u_sh = [1]usize{p.in_dim};
            const v_sh = [1]usize{p.out_dim};
            return checkFoldedEntry(root, t_name, "U16", &t_sh, data_len, bytes_out) and
                checkFoldedEntry(root, u_name, "F16", &u_sh, data_len, bytes_out) and
                checkFoldedEntry(root, v_name, "F16", &v_sh, data_len, bytes_out);
        },
        .affine8 => {
            const gs: usize = 128;
            if (p.in_dim % gs != 0) return false;
            var wb: [320]u8 = undefined;
            const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return false;
            var sb: [320]u8 = undefined;
            const s_name = std.fmt.bufPrint(&sb, "{s}.scales", .{base}) catch return false;
            var ib: [320]u8 = undefined;
            const i_name = std.fmt.bufPrint(&ib, "{s}.biases", .{base}) catch return false;
            const w_sh = [2]usize{ p.out_dim, p.in_dim / 4 };
            const s_sh = [2]usize{ p.out_dim, p.in_dim / gs };
            return checkFoldedEntry(root, w_name, "U32", &w_sh, data_len, bytes_out) and
                checkFoldedEntry(root, s_name, "BF16", &s_sh, data_len, bytes_out) and
                checkFoldedEntry(root, i_name, "BF16", &s_sh, data_len, bytes_out);
        },
        .bf16 => {
            var wb: [320]u8 = undefined;
            const w_name = std.fmt.bufPrint(&wb, "{s}.weight", .{base}) catch return false;
            const w_sh = [2]usize{ p.out_dim, p.in_dim };
            return checkFoldedEntry(root, w_name, "BF16", &w_sh, data_len, bytes_out);
        },
    }
}

/// Verifies `<loop_dir>/folded_trunk.safetensors` against the loaded adapter `mt`, geometry `geom`,
/// and base pack `pack_dir`. `projs` is the exact adapted-projection list (core passes + coda, in
/// `LayerLoraGpu` target order per layer) the runtime will swap in; every entry's dtype/shape/
/// byte-bounds and the `__metadata__` bindings (`format`, `codec`, `quantizer`, `rate_n`,
/// `adapter_sha256`, `base_trunk_sha256`, `core_start`/`core_end`/`coda_layers`, `calib_rows`,
/// per-bank `*.rep`) must match. Never fails catastrophically: returns `.absent`,
/// `.skipped_live_env`, `.verified`, or `.mismatch` so callers cleanly fall back to live LoRA.
pub fn inspectFoldedTrunk(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    pack_dir: []const u8,
    mt: Meta,
    geom: Geometry,
    projs: []const FoldedProj,
) FoldedCheck {
    if (liveOverrideOn()) return .skipped_live_env;
    if (projs.len == 0) return .{ .mismatch = "no adapted projections to bind from folded_trunk.safetensors" };
    var ldir = std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return .absent;
    defer ldir.close(io);
    const f = ldir.openFile(io, folded_filename, .{}) catch |e| {
        return if (e == error.FileNotFound) .absent else .{ .mismatch = "cannot open folded_trunk.safetensors" };
    };
    defer f.close(io);
    const st = f.stat(io) catch return .{ .mismatch = "cannot stat folded_trunk.safetensors" };
    if (st.kind != .file or st.size < 8) return .{ .mismatch = "folded_trunk.safetensors is truncated" };
    var hlen_b: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hlen_b, 0) catch return .{ .mismatch = "failed reading folded_trunk.safetensors header length" }) != 8)
        return .{ .mismatch = "folded_trunk.safetensors header length truncated" };
    const hlen = std.mem.readInt(u64, &hlen_b, .little);
    if (hlen == 0 or hlen > max_folded_hdr_bytes or hlen > st.size - 8)
        return .{ .mismatch = "folded_trunk.safetensors header length out of bounds" };
    const hdr = gpa.alloc(u8, @intCast(hlen)) catch return .{ .mismatch = "out of memory reading folded_trunk.safetensors header" };
    defer gpa.free(hdr);
    if ((f.readPositionalAll(io, hdr, 8) catch return .{ .mismatch = "failed reading folded_trunk.safetensors header" }) != hdr.len)
        return .{ .mismatch = "folded_trunk.safetensors header truncated" };
    const data_len: u64 = st.size - 8 - hlen;

    var hdr_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(hdr, &hdr_sha, .{});

    const parsed = std.json.parseFromSlice(std.json.Value, gpa, hdr, .{ .duplicate_field_behavior = .@"error" }) catch
        return .{ .mismatch = "folded_trunk.safetensors header is not valid JSON" };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .mismatch = "folded_trunk.safetensors header is not a JSON object" };
    const root = parsed.value.object;
    const meta_v = root.get("__metadata__") orelse return .{ .mismatch = "folded_trunk.safetensors missing __metadata__" };
    if (meta_v != .object) return .{ .mismatch = "folded_trunk.safetensors __metadata__ is not an object" };
    const md = meta_v.object;

    const fmt_s = bundle.metaStr(md, "format") orelse return .{ .mismatch = "folded_trunk.safetensors missing format" };
    if (!std.mem.eql(u8, fmt_s, folded_format)) return .{ .mismatch = "folded_trunk.safetensors format version mismatch" };
    const codec_s = bundle.metaStr(md, "codec") orelse return .{ .mismatch = "folded_trunk.safetensors missing codec" };
    if (!std.mem.eql(u8, codec_s, folded_codec)) return .{ .mismatch = "folded_trunk.safetensors codec is not spec1-w15" };
    const quant_s = bundle.metaStr(md, "quantizer") orelse return .{ .mismatch = "folded_trunk.safetensors missing quantizer" };
    if (!std.mem.eql(u8, quant_s, folded_quantizer)) return .{ .mismatch = "folded_trunk.safetensors quantizer is not ldlq" };
    const rate_n = bundle.metaU32(md, "rate_n") orelse return .{ .mismatch = "folded_trunk.safetensors invalid rate_n" };
    if (rate_n < 24 or rate_n > 128 or (rate_n % 2) != 0) return .{ .mismatch = "folded_trunk.safetensors unsupported rate_n" };
    const core_start = bundle.metaU32(md, "core_start") orelse return .{ .mismatch = "folded_trunk.safetensors invalid core_start" };
    const core_end = bundle.metaU32(md, "core_end") orelse return .{ .mismatch = "folded_trunk.safetensors invalid core_end" };
    const coda_layers = bundle.metaU32(md, "coda_layers") orelse return .{ .mismatch = "folded_trunk.safetensors invalid coda_layers" };
    const calib_rows = bundle.metaU64(md, "calib_rows") orelse return .{ .mismatch = "folded_trunk.safetensors invalid calib_rows" };
    if (core_start != mt.core_start or core_end != mt.core_end)
        return .{ .mismatch = "folded_trunk.safetensors core span does not match loop_adapter_mlx.json" };
    if (coda_layers != mt.coda_lora_layers)
        return .{ .mismatch = "folded_trunk.safetensors coda_layers does not match loop_adapter_mlx.json" };
    const want_adapter = bundle.jsonHex32(md, "adapter_sha256") orelse return .{ .mismatch = "folded_trunk.safetensors missing adapter_sha256" };
    if (!std.mem.eql(u8, &want_adapter, &mt.sha256))
        return .{ .mismatch = "folded_trunk.safetensors adapter_sha256 does not match loop_adapter_mlx.safetensors" };
    const want_base_sha = bundle.jsonHex32(md, "base_trunk_sha256") orelse return .{ .mismatch = "folded_trunk.safetensors missing base_trunk_sha256" };

    var adapted: std.ArrayList(u32) = .empty;
    defer adapted.deinit(gpa);
    var seen_layer: std.AutoHashMap(u32, void) = .init(gpa);
    defer seen_layer.deinit();
    for (projs) |p| {
        if (p.layer >= geom.layers) return .{ .mismatch = "folded_trunk.safetensors adapted layer out of range" };
        if (!seen_layer.contains(p.layer)) {
            seen_layer.put(p.layer, {}) catch return .{ .mismatch = "out of memory verifying folded_trunk.safetensors" };
            adapted.append(gpa, p.layer) catch return .{ .mismatch = "out of memory verifying folded_trunk.safetensors" };
        }
    }
    if (pack_dir.len == 0) return .{ .mismatch = "missing base pack directory to verify folded_trunk.safetensors base_trunk_sha256" };
    const base_ok = matchesBaseTrunkSha256Qwen4(gpa, io, pack_dir, adapted.items, geom.layers, &want_base_sha) catch
        return .{ .mismatch = "could not hash base pack trunk shards for folded_trunk.safetensors" };
    if (!base_ok)
        return .{ .mismatch = "folded_trunk.safetensors base_trunk_sha256 does not match this pack" };

    var total_bytes: u64 = 0;
    for (projs) |p| {
        if (!verifyFoldedProj(root, md, p, rate_n, data_len, &total_bytes))
            return .{ .mismatch = "folded_trunk.safetensors missing or mismatched trunk tensor shape" };
    }
    return .{ .verified = .{
        .adapter_sha256 = want_adapter,
        .base_trunk_sha256 = want_base_sha,
        .rate_n = rate_n,
        .core_start = core_start,
        .core_end = core_end,
        .coda_layers = coda_layers,
        .calib_rows = calib_rows,
        .header_sha256 = hdr_sha,
        .resident_bytes = total_bytes,
    } };
}

/// Fast header-only probe of `<loop_dir>/folded_trunk.safetensors` for pre-load billing
/// (`stampLoopAvailability` / `probeLoop`): verifies every `__metadata__` binding and every
/// adapted projection's shape/bounds without hashing the base pack. Returns `null` when absent,
/// disabled by `SUSHI_LOOP_LIVE=1`, or on any mismatch so callers bill live LoRA.
pub fn probeFoldedTrunk(
    gpa: std.mem.Allocator,
    io: std.Io,
    loop_dir: []const u8,
    mt: Meta,
    geom: Geometry,
    projs: []const FoldedProj,
) ?struct { resident_bytes: u64, rate_n: u32, digest: u64 } {
    if (liveOverrideOn()) return null;
    if (projs.len == 0) return null;
    var d = std.Io.Dir.cwd().openDir(io, loop_dir, .{}) catch return null;
    defer d.close(io);
    var st_hdr = bundle.readSafetensorsHeaderFile(gpa, io, d, folded_filename, max_folded_hdr_bytes) catch return null;
    defer st_hdr.deinit();
    const root = st_hdr.object();
    const md_v = root.get("__metadata__") orelse return null;
    if (md_v != .object) return null;
    const md = md_v.object;
    const fmt_s = bundle.metaStr(md, "format") orelse return null;
    if (!std.mem.eql(u8, fmt_s, folded_format)) return null;
    const codec_s = bundle.metaStr(md, "codec") orelse return null;
    if (!std.mem.eql(u8, codec_s, folded_codec)) return null;
    const quant_s = bundle.metaStr(md, "quantizer") orelse return null;
    if (!std.mem.eql(u8, quant_s, folded_quantizer)) return null;
    const rate_n = bundle.metaU32(md, "rate_n") orelse return null;
    if (rate_n < 24 or rate_n > 128 or (rate_n % 2) != 0) return null;
    if ((bundle.metaU32(md, "core_start") orelse return null) != mt.core_start) return null;
    if ((bundle.metaU32(md, "core_end") orelse return null) != mt.core_end) return null;
    if ((bundle.metaU32(md, "coda_layers") orelse return null) != mt.coda_lora_layers) return null;
    _ = bundle.metaU64(md, "calib_rows") orelse return null;
    const want_adapter = bundle.jsonHex32(md, "adapter_sha256") orelse return null;
    if (!std.mem.eql(u8, &want_adapter, &mt.sha256)) return null;
    const want_base = bundle.jsonHex32(md, "base_trunk_sha256") orelse return null;
    var total_bytes: u64 = 0;
    for (projs) |p| {
        if (!verifyFoldedProj(root, md, p, rate_n, st_hdr.data_len, &total_bytes)) return null;
    }
    var hdr_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st_hdr.headerBytes(), &hdr_sha, .{});
    const fm: FoldedMeta = .{
        .adapter_sha256 = want_adapter,
        .base_trunk_sha256 = want_base,
        .rate_n = rate_n,
        .core_start = mt.core_start,
        .core_end = mt.core_end,
        .coda_layers = mt.coda_lora_layers,
        .calib_rows = 0,
        .header_sha256 = hdr_sha,
        .resident_bytes = total_bytes,
    };
    _ = geom;
    return .{ .resident_bytes = total_bytes, .rate_n = rate_n, .digest = fm.digest() };
}

/// Builds the exact adapted-projection list for `geom`/`mt`, deriving each projection's base
/// representation from the live `Linear` kinds bound on the trunk layers when `linears` is
/// supplied (runtime) or from the pack's stored tensors when it is not (encoder/probe).
/// `repHint` maps a projection to its base representation for the header-only probe path.
pub fn foldedProjList(
    gpa: std.mem.Allocator,
    mt: Meta,
    geom: Geometry,
    rep_of: *const fn (ctx: *anyopaque, layer: u32, target: Target) ?FoldedRep,
    ctx: *anyopaque,
) ![]FoldedProj {
    var out: std.ArrayList(FoldedProj) = .empty;
    errdefer out.deinit(gpa);
    var pass: u32 = 1;
    while (pass < mt.num_passes) : (pass += 1) {
        var lid = mt.core_start;
        while (lid < mt.core_end) : (lid += 1) {
            const full = geom.isFullAttn(lid);
            for (std.enums.values(Target)) |tgt| {
                if (tgt.isGdn() and full) continue;
                if (tgt.isFullAttn() and !full) continue;
                const dims = geom.dimsForTarget(tgt) catch continue;
                const rep = rep_of(ctx, lid, tgt) orelse continue;
                try out.append(gpa, .{ .pass = pass, .layer = lid, .target = tgt, .in_dim = dims[0], .out_dim = dims[1], .rep = rep });
            }
        }
    }
    var lid = mt.core_end;
    while (lid < mt.codaEnd()) : (lid += 1) {
        const full = geom.isFullAttn(lid);
        for (std.enums.values(Target)) |tgt| {
            if (tgt.isGdn() and full) continue;
            if (tgt.isFullAttn() and !full) continue;
            const dims = geom.dimsForTarget(tgt) catch continue;
            const rep = rep_of(ctx, lid, tgt) orelse continue;
            try out.append(gpa, .{ .pass = 0, .layer = lid, .target = tgt, .in_dim = dims[0], .out_dim = dims[1], .rep = rep });
        }
    }
    return out.toOwnedSlice(gpa);
}

fn hasTanhSibling(hdr_obj: std.json.ObjectMap, key: []const u8) bool {
    if (!std.mem.endsWith(u8, key, ".gm") and
        !std.mem.endsWith(u8, key, ".gamma") and
        !std.mem.endsWith(u8, key, ".one_plus_dkappa"))
    {
        return false;
    }
    var buf: [160]u8 = undefined;
    const tanh_key = std.fmt.bufPrint(&buf, "{s}_tanh", .{key}) catch return false;
    return hdr_obj.contains(tanh_key);
}

const TensorHeader = bundle.TensorHeader;

fn parseTensorHeader(val: std.json.Value, data_len: u64) Error!TensorHeader {
    return bundle.parseTensorHeader(val, data_len) catch |e| switch (e) {
        error.HeaderMalformed => error.LoopHeaderMalformed,
        error.Shape => error.LoopShape,
    };
}

fn readF32Tensor(gpa: std.mem.Allocator, hdr: TensorHeader, data: []const u8, exp0: usize, exp1: usize) Error![]f32 {
    return bundle.readF32Tensor2D(gpa, hdr, data, exp0, exp1) catch |e| switch (e) {
        error.Shape => error.LoopShape,
        error.NonFinite => error.LoopNonFinite,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn readWordTensor(gpa: std.mem.Allocator, hdr: TensorHeader, data: []const u8, wdt: WeightDtype, exp0: usize, exp1: usize) Error![]u16 {
    const res = switch (wdt) {
        .bfloat16 => bundle.readWordTensor2D(gpa, hdr, data, "BF16", isFiniteBf16, exp0, exp1),
        .float16 => bundle.readWordTensor2D(gpa, hdr, data, "F16", isFiniteF16, exp0, exp1),
    };
    return res catch |e| switch (e) {
        error.Shape => error.LoopShape,
        error.NonFinite => error.LoopNonFinite,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn isFiniteBf16(bits: u16) bool {
    return WeightDtype.bfloat16.isFiniteWord(bits);
}

fn isFiniteF16(bits: u16) bool {
    return WeightDtype.float16.isFiniteWord(bits);
}

fn readRank2WordTensor(gpa: std.mem.Allocator, hdr: TensorHeader, data: []const u8, wdt: WeightDtype) Error!struct { d0: usize, d1: usize, words: []u16 } {
    if (!std.mem.eql(u8, hdr.dtype, wdt.safetensorsTag())) return error.LoopShape;
    if (hdr.ndim != 2 or hdr.shape[0] == 0 or hdr.shape[1] == 0) return error.LoopShape;
    const words = try readWordTensor(gpa, hdr, data, wdt, hdr.shape[0], hdr.shape[1]);
    return .{ .d0 = hdr.shape[0], .d1 = hdr.shape[1], .words = words };
}

const parseUintDec = bundle.parseUintDec;

const LoraMatrixKind = enum { a_t, b_eff_t };

const ParsedLoraKey = struct {
    is_coda: bool,
    pass: u32,
    layer: u32,
    target: Target,
    kind: LoraMatrixKind,
};

fn parseLoraKey(key: []const u8) ?ParsedLoraKey {
    var rest: []const u8 = key;
    var is_coda = false;
    var pass: u32 = 0;
    if (std.mem.startsWith(u8, rest, "pass.")) {
        rest = rest["pass.".len..];
        const dot1 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
        pass = parseUintDec(rest[0..dot1]) orelse return null;
        rest = rest[dot1 + 1 ..];
    } else if (std.mem.startsWith(u8, rest, "coda.")) {
        is_coda = true;
        rest = rest["coda.".len..];
    } else return null;

    if (!std.mem.startsWith(u8, rest, "layers.")) return null;
    rest = rest["layers.".len..];
    const dot2 = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = parseUintDec(rest[0..dot2]) orelse return null;
    rest = rest[dot2 + 1 ..];

    var kind: LoraMatrixKind = undefined;
    var target_str: []const u8 = undefined;
    if (std.mem.endsWith(u8, rest, ".a_t")) {
        kind = .a_t;
        target_str = rest[0 .. rest.len - ".a_t".len];
    } else if (std.mem.endsWith(u8, rest, ".b_eff_t")) {
        kind = .b_eff_t;
        target_str = rest[0 .. rest.len - ".b_eff_t".len];
    } else return null;

    const target = Target.parseSuffix(target_str) orelse return null;
    return .{ .is_coda = is_coda, .pass = pass, .layer = layer, .target = target, .kind = kind };
}

/// Reads and strictly validates `loop_adapter_mlx.json` + `loop_adapter_mlx.safetensors` in `dir_path`
/// against `geom` (SHA-256, tensor count, exact shapes, dtypes, finite values, core/coda layer ranges).
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: Geometry) Error!Loaded {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    const raw_json = d.readFileAlloc(io, manifest_filename, gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMissing,
    };
    defer gpa.free(raw_json);
    const mt = try parseMeta(gpa, raw_json);

    const payload = d.readFileAlloc(io, weights_filename, gpa, .limited(max_weights_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopWeightsMissing,
    };
    defer gpa.free(payload);

    return parseLoaded(gpa, mt, payload, geom);
}

/// Validates a manifest and raw `loop_adapter_mlx.safetensors` bytes in memory against `geom`.
pub fn parseLoaded(gpa: std.mem.Allocator, mt: Meta, payload: []const u8, geom: Geometry) Error!Loaded {
    if (mt.core_end > geom.layers or mt.codaEnd() > geom.layers) return error.LoopCore;
    if (mt.hc_count != geom.hc_count or mt.hidden_size != geom.hidden_size) return error.LoopShape;

    // 1. SHA-256 over the full safetensors payload.
    if (!bundle.verifySha256(payload, &mt.sha256)) return error.LoopChecksum;

    // 2. Parse safetensors header & verify tensor_count.
    var st_hdr = bundle.parseSafetensorsHeaderMemory(gpa, payload, max_json_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Malformed => error.LoopHeaderMalformed,
    };
    defer st_hdr.deinit();
    const hdr_obj = st_hdr.object();
    if (st_hdr.tensorCount() != mt.tensor_count) return error.LoopTensorCount;

    const data = payload[st_hdr.data_start..];
    const pass_slots: usize = mt.num_passes - 1;
    const hc: usize = mt.hc_count;
    const dim: usize = mt.hidden_size;
    const hc_d = std.math.mul(usize, hc, dim) catch return error.LoopShape;
    const two_hc_d = std.math.mul(usize, 2, hc_d) catch return error.LoopShape;
    const core_len: usize = mt.coreLen();

    var out: Loaded = .{ .gpa = gpa, .meta = mt };
    errdefer out.deinit();

    out.entry.gs_tanh = try gpa.alloc([]f32, pass_slots);
    @memset(out.entry.gs_tanh, &.{});
    out.entry.gm = try gpa.alloc([]f32, pass_slots);
    @memset(out.entry.gm, &.{});

    const entry_gm_tanh = try gpa.alloc([]f32, pass_slots);
    @memset(entry_gm_tanh, &.{});
    defer {
        for (entry_gm_tanh) |g| if (g.len > 0) gpa.free(g);
        gpa.free(entry_gm_tanh);
    }

    var mix_dk_tanh: [][]f32 = &.{};
    var mix_gamma_tanh: [][]f32 = &.{};
    defer {
        for (mix_dk_tanh) |g| if (g.len > 0) gpa.free(g);
        if (mix_dk_tanh.len > 0) gpa.free(mix_dk_tanh);
        for (mix_gamma_tanh) |g| if (g.len > 0) gpa.free(g);
        if (mix_gamma_tanh.len > 0) gpa.free(mix_gamma_tanh);
    }

    if (mt.mixer_layers_len > 0) {
        const mix_slots = std.math.mul(usize, mt.mixer_layers_len, pass_slots) catch return error.LoopShape;
        mix_dk_tanh = try gpa.alloc([]f32, mix_slots);
        @memset(mix_dk_tanh, &.{});
        mix_gamma_tanh = try gpa.alloc([]f32, mix_slots);
        @memset(mix_gamma_tanh, &.{});
        out.mixers = try gpa.alloc(CrossMixer, mt.mixer_layers_len);
        @memset(out.mixers, .{});
        for (out.mixers, mt.mixerLayers()) |*m, lid| {
            m.* = .{ .layer_id = lid };
            m.one_plus_dkappa = try gpa.alloc([]f32, pass_slots);
            @memset(m.one_plus_dkappa, &.{});
            m.gamma = try gpa.alloc([]f32, pass_slots);
            @memset(m.gamma, &.{});
        }
    }

    const core_total = std.math.mul(usize, pass_slots, core_len) catch return error.LoopShape;
    if (core_total > 0) {
        out.core_loras = try gpa.alloc(LayerLoras, core_total);
        @memset(out.core_loras, .{});
    }
    if (mt.coda_lora_layers > 0) {
        out.coda_loras = try gpa.alloc(LayerLoras, mt.coda_lora_layers);
        @memset(out.coda_loras, .{});
    }

    // 3. Walk every tensor key once and populate + validate shape/dtype/finiteness.
    var it = hdr_obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        const hdr = try parseTensorHeader(kv.value_ptr.*, data.len);

        // Optional DFlash bridges (gracefully accepted & ignored when has_dflash_bridges == true).
        if (std.mem.startsWith(u8, key, "dflash_bridges.")) {
            if (!mt.has_dflash_bridges) return error.LoopKeyUnexpected;
            continue;
        }

        // Workspace entry shared weights.
        if (std.mem.eql(u8, key, "workspace_entry.norm_s.weight")) {
            if (out.entry.norm_s.len > 0) return error.LoopKeyUnexpected;
            out.entry.norm_s = try readF32Tensor(gpa, hdr, data, hc, dim);
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.norm_a.weight")) {
            if (out.entry.norm_a.len > 0) return error.LoopKeyUnexpected;
            out.entry.norm_a = try readF32Tensor(gpa, hdr, data, hc, dim);
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.entry_a_t")) {
            if (out.entry.entry_a_t.len > 0) return error.LoopKeyUnexpected;
            const t = try readRank2WordTensor(gpa, hdr, data, mt.dtype);
            errdefer gpa.free(t.words);
            if (t.d0 != two_hc_d or t.d1 == 0 or t.d1 > std.math.maxInt(u32)) return error.LoopShape;
            if (out.entry.rank != 0 and out.entry.rank != t.d1) return error.LoopShape;
            out.entry.rank = @intCast(t.d1);
            out.entry.entry_a_t = t.words;
            continue;
        }
        if (std.mem.eql(u8, key, "workspace_entry.entry_b_t")) {
            if (out.entry.entry_b_t.len > 0) return error.LoopKeyUnexpected;
            const t = try readRank2WordTensor(gpa, hdr, data, mt.dtype);
            errdefer gpa.free(t.words);
            if (t.d1 != hc_d or t.d0 == 0 or t.d0 > std.math.maxInt(u32)) return error.LoopShape;
            if (out.entry.rank != 0 and out.entry.rank != t.d0) return error.LoopShape;
            out.entry.rank = @intCast(t.d0);
            out.entry.entry_b_t = t.words;
            continue;
        }

        // Cross-pass mixer shared weights: `mixer.{lid}.{norm.weight|mix_a_t|mix_b_t}`.
        if (std.mem.startsWith(u8, key, "mixer.")) {
            const rest = key["mixer.".len..];
            const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.LoopKeyUnexpected;
            const lid = parseUintDec(rest[0..dot]) orelse return error.LoopKeyUnexpected;
            const midx = mt.mixerIndexOf(lid) orelse return error.LoopKeyUnexpected;
            const m = &out.mixers[midx];
            const field = rest[dot + 1 ..];
            if (std.mem.eql(u8, field, "norm.weight")) {
                if (m.norm.len > 0) return error.LoopKeyUnexpected;
                m.norm = try readF32Tensor(gpa, hdr, data, hc, dim);
            } else if (std.mem.eql(u8, field, "mix_a_t")) {
                if (m.mix_a_t.len > 0) return error.LoopKeyUnexpected;
                const t = try readRank2WordTensor(gpa, hdr, data, mt.dtype);
                errdefer gpa.free(t.words);
                if (t.d0 != hc_d or t.d1 == 0 or t.d1 > std.math.maxInt(u32)) return error.LoopShape;
                if (m.rank != 0 and m.rank != t.d1) return error.LoopShape;
                m.rank = @intCast(t.d1);
                m.mix_a_t = t.words;
            } else if (std.mem.eql(u8, field, "mix_b_t")) {
                if (m.mix_b_t.len > 0) return error.LoopKeyUnexpected;
                const t = try readRank2WordTensor(gpa, hdr, data, mt.dtype);
                errdefer gpa.free(t.words);
                if (t.d1 != hc_d or t.d0 == 0 or t.d0 > std.math.maxInt(u32)) return error.LoopShape;
                if (m.rank != 0 and m.rank != t.d0) return error.LoopShape;
                m.rank = @intCast(t.d0);
                m.mix_b_t = t.words;
            } else return error.LoopKeyUnexpected;
            continue;
        }

        // Per-pass workspace entry / mixer scalars: `pass.{p}.workspace_entry.*` or `pass.{p}.mixer.{lid}.*`.
        if (std.mem.startsWith(u8, key, "pass.")) {
            const after_pass = key["pass.".len..];
            const dot1 = std.mem.indexOfScalar(u8, after_pass, '.') orelse return error.LoopKeyUnexpected;
            const p_num = parseUintDec(after_pass[0..dot1]) orelse return error.LoopKeyUnexpected;
            if (p_num < 1 or p_num >= mt.num_passes) return error.LoopKeyUnexpected;
            const p_slot: usize = p_num - 1;
            const rest = after_pass[dot1 + 1 ..];

            if (std.mem.eql(u8, rest, "workspace_entry.gs_tanh")) {
                if (out.entry.gs_tanh[p_slot].len > 0) return error.LoopKeyUnexpected;
                out.entry.gs_tanh[p_slot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.eql(u8, rest, "workspace_entry.gm")) {
                if (out.entry.gm[p_slot].len > 0) return error.LoopKeyUnexpected;
                out.entry.gm[p_slot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.eql(u8, rest, "workspace_entry.gm_tanh")) {
                if (!mt.delta_rms_match or entry_gm_tanh[p_slot].len > 0) return error.LoopKeyUnexpected;
                entry_gm_tanh[p_slot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                continue;
            }
            if (std.mem.startsWith(u8, rest, "mixer.")) {
                const mrest = rest["mixer.".len..];
                const mdot = std.mem.indexOfScalar(u8, mrest, '.') orelse return error.LoopKeyUnexpected;
                const lid = parseUintDec(mrest[0..mdot]) orelse return error.LoopKeyUnexpected;
                const midx = mt.mixerIndexOf(lid) orelse return error.LoopKeyUnexpected;
                const m = &out.mixers[midx];
                const mslot = midx * pass_slots + p_slot;
                const field = mrest[mdot + 1 ..];
                if (std.mem.eql(u8, field, "one_plus_dkappa")) {
                    if (m.one_plus_dkappa[p_slot].len > 0) return error.LoopKeyUnexpected;
                    m.one_plus_dkappa[p_slot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "one_plus_dkappa_tanh")) {
                    if (!mt.delta_rms_match or mix_dk_tanh[mslot].len > 0) return error.LoopKeyUnexpected;
                    mix_dk_tanh[mslot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "gamma")) {
                    if (m.gamma[p_slot].len > 0) return error.LoopKeyUnexpected;
                    m.gamma[p_slot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                } else if (std.mem.eql(u8, field, "gamma_tanh")) {
                    if (!mt.delta_rms_match or mix_gamma_tanh[mslot].len > 0) return error.LoopKeyUnexpected;
                    mix_gamma_tanh[mslot] = try readF32Tensor(gpa, hdr, data, hc, dim);
                } else return error.LoopKeyUnexpected;
                continue;
            }
        }

        // Core or Coda LoRA matrix pair: `{pass.{p}|coda}.layers.{lid}.{target}.{a_t|b_eff_t}`.
        const lk = parseLoraKey(key) orelse return error.LoopKeyUnexpected;
        if (lk.is_coda) {
            if (lk.layer < mt.core_end or lk.layer >= mt.codaEnd()) return error.LoopAdapterLayers;
        } else {
            if (lk.pass < 1 or lk.pass >= mt.num_passes) return error.LoopKeyUnexpected;
            if (lk.layer < mt.core_start or lk.layer >= mt.core_end) return error.LoopAdapterLayers;
        }
        const is_full = geom.isFullAttn(lk.layer);
        if (lk.target.isGdn() and is_full) return error.LoopAdapterLayers;
        if (lk.target.isFullAttn() and !is_full) return error.LoopAdapterLayers;

        const exp = try geom.dimsForTarget(lk.target);
        const layer_loras: *LayerLoras = if (lk.is_coda)
            &out.coda_loras[lk.layer - mt.core_end]
        else
            &out.core_loras[(lk.pass - 1) * core_len + (lk.layer - mt.core_start)];
        const pair = &layer_loras.targets[@backingInt(lk.target)];
        const t = try readRank2WordTensor(gpa, hdr, data, mt.dtype);
        errdefer gpa.free(t.words);
        switch (lk.kind) {
            .a_t => {
                if (pair.a_t.len > 0) return error.LoopKeyUnexpected;
                if (t.d0 != exp[0] or t.d1 == 0 or t.d1 > std.math.maxInt(u32)) return error.LoopShape;
                if (pair.rank != 0 and pair.rank != t.d1) return error.LoopShape;
                pair.in_dim = @intCast(exp[0]);
                pair.out_dim = @intCast(exp[1]);
                pair.rank = @intCast(t.d1);
                pair.a_t = t.words;
            },
            .b_eff_t => {
                if (pair.b_eff_t.len > 0) return error.LoopKeyUnexpected;
                if (t.d1 != exp[1] or t.d0 == 0 or t.d0 > std.math.maxInt(u32)) return error.LoopShape;
                if (pair.rank != 0 and pair.rank != t.d0) return error.LoopShape;
                pair.in_dim = @intCast(exp[0]);
                pair.out_dim = @intCast(exp[1]);
                pair.rank = @intCast(t.d0);
                pair.b_eff_t = t.words;
            },
        }
    }

    // 4. Resolve v4 bounded gates (`*_tanh` preferred when present; else fold on load unless `sushi_compat`)
    //    and verify completeness across workspace entry, every mixer, and every LoRA pair.
    if (out.entry.norm_s.len == 0 or out.entry.norm_a.len == 0 or out.entry.entry_a_t.len == 0 or out.entry.entry_b_t.len == 0 or out.entry.rank == 0) {
        return error.LoopKeyMissing;
    }
    for (0..pass_slots) |ps| {
        if (out.entry.gs_tanh[ps].len == 0) return error.LoopKeyMissing;
        if (mt.delta_rms_match) {
            if (entry_gm_tanh[ps].len > 0) {
                if (out.entry.gm[ps].len > 0) gpa.free(out.entry.gm[ps]);
                out.entry.gm[ps] = entry_gm_tanh[ps];
                entry_gm_tanh[ps] = &.{};
            } else if (out.entry.gm[ps].len > 0) {
                if (!mt.sushi_compat) {
                    for (out.entry.gm[ps]) |*v| v.* = std.math.tanh(v.*);
                }
            } else return error.LoopKeyMissing;
        } else if (out.entry.gm[ps].len == 0) {
            return error.LoopKeyMissing;
        }
    }
    for (out.mixers, 0..) |*m, midx| {
        if (m.norm.len == 0 or m.mix_a_t.len == 0 or m.mix_b_t.len == 0 or m.rank == 0) return error.LoopKeyMissing;
        for (0..pass_slots) |ps| {
            const mslot = midx * pass_slots + ps;
            if (mt.delta_rms_match) {
                if (mix_dk_tanh[mslot].len > 0) {
                    if (m.one_plus_dkappa[ps].len > 0) gpa.free(m.one_plus_dkappa[ps]);
                    m.one_plus_dkappa[ps] = mix_dk_tanh[mslot];
                    mix_dk_tanh[mslot] = &.{};
                } else if (m.one_plus_dkappa[ps].len > 0) {
                    if (!mt.sushi_compat) {
                        for (m.one_plus_dkappa[ps]) |*v| v.* = 1.0 + std.math.tanh(v.* - 1.0);
                    }
                } else return error.LoopKeyMissing;

                if (mix_gamma_tanh[mslot].len > 0) {
                    if (m.gamma[ps].len > 0) gpa.free(m.gamma[ps]);
                    m.gamma[ps] = mix_gamma_tanh[mslot];
                    mix_gamma_tanh[mslot] = &.{};
                } else if (m.gamma[ps].len > 0) {
                    if (!mt.sushi_compat) {
                        for (m.gamma[ps]) |*v| v.* = std.math.tanh(v.*);
                    }
                } else return error.LoopKeyMissing;
            } else {
                if (m.one_plus_dkappa[ps].len == 0 or m.gamma[ps].len == 0) return error.LoopKeyMissing;
            }
        }
    }
    for (out.core_loras) |l| {
        for (l.targets) |pair| {
            if ((pair.a_t.len == 0) != (pair.b_eff_t.len == 0)) return error.LoopKeyMissing;
        }
    }
    for (out.coda_loras) |l| {
        for (l.targets) |pair| {
            if ((pair.a_t.len == 0) != (pair.b_eff_t.len == 0)) return error.LoopKeyMissing;
        }
    }

    return out;
}

// ── Test Fixture Builders & Unit Tests (pure MLX-free host tier) ──

const testing = std.testing;

pub const TestTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
};

/// Builds a valid safetensors byte buffer from `tensors` (for host & GPU unit tests, zero checked-in binary blobs).
pub fn buildSafetensors(gpa: std.mem.Allocator, tensors: []const TestTensor) ![]u8 {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(gpa);
    try hdr.append(gpa, '{');
    var offset: usize = 0;
    for (tensors, 0..) |t, i| {
        if (i > 0) try hdr.append(gpa, ',');
        try hdr.print(gpa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ t.name, t.dtype });
        for (t.shape, 0..) |d, j| {
            if (j > 0) try hdr.append(gpa, ',');
            try hdr.print(gpa, "{d}", .{d});
        }
        try hdr.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + t.bytes.len });
        offset += t.bytes.len;
    }
    try hdr.append(gpa, '}');

    const total = 8 + hdr.items.len + offset;
    const out = try gpa.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
    @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
    var pos: usize = 8 + hdr.items.len;
    for (tensors) |t| {
        @memcpy(out[pos .. pos + t.bytes.len], t.bytes);
        pos += t.bytes.len;
    }
    return out;
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate(bits >> 16);
}

fn f32Bytes(gpa: std.mem.Allocator, n: usize, val: f32) ![]u8 {
    const out = try gpa.alloc(u8, n * 4);
    const bits: u32 = @bitCast(val);
    for (0..n) |i| std.mem.writeInt(u32, out[i * 4 ..][0..4], bits, .little);
    return out;
}

fn wordBytes(gpa: std.mem.Allocator, n: usize, w: u16) ![]u8 {
    const out = try gpa.alloc(u8, n * 2);
    for (0..n) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], w, .little);
    return out;
}

fn testGeom() Geometry {
    return .{
        .layers = 8,
        .hidden_size = 16,
        .hc_count = 4,
        .full_attention_interval = 4, // layers 3 and 7 are QSA; 0,1,2,4,5,6 are GDN
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 8,
        .attn_output_gate = true,
        .linear_num_key_heads = 2,
        .linear_key_head_dim = 4,
        .linear_num_value_heads = 2,
        .linear_value_head_dim = 4,
        .num_experts = 4,
        .shared_expert_intermediate_size = 12,
    };
}

fn makeSyntheticBundle(
    gpa: std.mem.Allocator,
    geom: Geometry,
    num_passes: u32,
    core_start: u32,
    core_end: u32,
    mixer_layers: []const u32,
    mixer_source: MixerSource,
    s_hat_mode: SHatMode,
    coda_lora_layers: u32,
    coda_has_gate_lora: bool,
    cd_omega: f32,
    cd_ref: CdRef,
    cd_rms_mode: CdRmsMode,
    has_dflash_bridges: bool,
    wdt: WeightDtype,
) !struct { json: []u8, st: []u8 } {
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| gpa.free(s);
        owned_names.deinit(gpa);
    }
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| gpa.free(b);
        owned_bufs.deinit(gpa);
    }
    var owned_shapes = std.ArrayList([2]usize).empty;
    defer owned_shapes.deinit(gpa);
    var tensors = std.ArrayList(TestTensor).empty;
    defer tensors.deinit(gpa);

    const addF32 = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, d0: usize, d1: usize, v: f32) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try f32Bytes(g, d0 * d1, v);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;
    const addW = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, dt: WeightDtype, d0: usize, d1: usize, w: u16) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try wordBytes(g, d0 * d1, w);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = dt.safetensorsTag(), .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const hc: usize = geom.hc_count;
    const d: usize = geom.hidden_size;
    const w_one: u16 = if (wdt == .bfloat16) bf16FromF32(0.0625) else 0x2C00; // 0.0625 in F16
    const r_e: usize = 4;
    const r_m: usize = 4;
    const r_l: usize = 2;

    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_s.weight", hc, d, 0.0);
    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_a.weight", hc, d, 0.0);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_a_t", wdt, 2 * hc * d, r_e, w_one);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_b_t", wdt, r_e, hc * d, w_one);

    var p: u32 = 1;
    while (p < num_passes) : (p += 1) {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gs_tanh", .{p}) catch unreachable, hc, d, 0.1);
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, 0.05);
    }

    for (mixer_layers) |lid| {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.norm.weight", .{lid}) catch unreachable, hc, d, 0.0);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.mix_a_t", .{lid}) catch unreachable, wdt, hc * d, r_m, w_one);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.mix_b_t", .{lid}) catch unreachable, wdt, r_m, hc * d, w_one);
        p = 1;
        while (p < num_passes) : (p += 1) {
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p, lid }) catch unreachable, hc, d, 1.0);
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma", .{ p, lid }) catch unreachable, hc, d, 0.02);
        }
    }

    // Core LoRAs for all compatible targets across passes 1..num_passes-1.
    p = 1;
    while (p < num_passes) : (p += 1) {
        var lid = core_start;
        while (lid < core_end) : (lid += 1) {
            const full = geom.isFullAttn(lid);
            for (std.enums.values(Target)) |tgt| {
                if (tgt.isGdn() and full) continue;
                if (tgt.isFullAttn() and !full) continue;
                const dims = try geom.dimsForTarget(tgt);
                var kb: [160]u8 = undefined;
                try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.a_t", .{ p, lid, tgt.suffix() }) catch unreachable, wdt, dims[0], r_l, w_one);
                try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.layers.{d}.{s}.b_eff_t", .{ p, lid, tgt.suffix() }) catch unreachable, wdt, r_l, dims[1], w_one);
            }
        }
    }

    // Coda LoRAs.
    var lid = core_end;
    while (lid < core_end + coda_lora_layers) : (lid += 1) {
        const full = geom.isFullAttn(lid);
        for (std.enums.values(Target)) |tgt| {
            if (tgt.isGdn() and full) continue;
            if (tgt.isFullAttn() and !full) continue;
            if (tgt == .moe_gate and !coda_has_gate_lora) continue;
            const dims = try geom.dimsForTarget(tgt);
            var kb: [160]u8 = undefined;
            try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.a_t", .{ lid, tgt.suffix() }) catch unreachable, wdt, dims[0], r_l, w_one);
            try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "coda.layers.{d}.{s}.b_eff_t", .{ lid, tgt.suffix() }) catch unreachable, wdt, r_l, dims[1], w_one);
        }
    }

    if (has_dflash_bridges) {
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "dflash_bridges.0.weight", wdt, d, d, w_one);
    }

    // Fix up shape slices now that owned_shapes won't reallocate.
    for (tensors.items, 0..) |*t, idx| t.shape = &owned_shapes.items[idx];

    const st = try buildSafetensors(gpa, tensors.items);
    errdefer gpa.free(st);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var jbuf = std.ArrayList(u8).empty;
    errdefer jbuf.deinit(gpa);
    try jbuf.print(gpa,
        \\{{"format":"{s}","sha256":"{s}","num_passes":{d},"core_start":{d},"core_end":{d},"hc_count":{d},"hidden_size":{d},"mixer_layers":[
    , .{ format, sha_hex, num_passes, core_start, core_end, geom.hc_count, geom.hidden_size });
    for (mixer_layers, 0..) |m, idx| {
        if (idx > 0) try jbuf.append(gpa, ',');
        try jbuf.print(gpa, "{d}", .{m});
    }
    try jbuf.print(gpa,
        \\],"mixer_source":"{s}","s_hat_mode":"{s}","coda_lora_layers":{d},"loop_cd_omega":{d},"loop_cd_ref":"{s}","loop_cd_rms_mode":"{s}","has_dflash_bridges":{s},"dtype":"{s}","tensor_count":{d},"source_schema":"synthetic"}}
    , .{
        @tagName(mixer_source),
        @tagName(s_hat_mode),
        coda_lora_layers,
        cd_omega,
        @tagName(cd_ref),
        @tagName(cd_rms_mode),
        if (has_dflash_bridges) "true" else "false",
        @tagName(wdt),
        tensors.items.len,
    });
    return .{ .json = try jbuf.toOwnedSlice(gpa), .st = st };
}

/// Writes a minimal valid Qwen4 loop adapter directory under `parent/sub` for unit tests (zero external fixtures).
pub fn writeMinimalTestAdapter(
    gpa: std.mem.Allocator,
    io: std.Io,
    parent: std.Io.Dir,
    sub: []const u8,
    geom: Geometry,
    opts: struct {
        num_passes: u32 = 2,
        core_start: u32 = 2,
        core_end: u32 = 4,
        wdt: WeightDtype = .bfloat16,
        delta_rms_match: bool = false,
        sushi_compat: bool = false,
    },
) ![]u8 {
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| gpa.free(s);
        owned_names.deinit(gpa);
    }
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| gpa.free(b);
        owned_bufs.deinit(gpa);
    }
    var owned_shapes = std.ArrayList([2]usize).empty;
    defer owned_shapes.deinit(gpa);
    var tensors = std.ArrayList(TestTensor).empty;
    defer tensors.deinit(gpa);

    const hc: usize = geom.hc_count;
    const d: usize = geom.hidden_size;
    const w_one: u16 = if (opts.wdt == .bfloat16) bf16FromF32(0.0625) else 0x2C00;
    const r_e: usize = 4;

    const addF32 = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, d0: usize, d1: usize, v: f32) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try f32Bytes(g, d0 * d1, v);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;
    const addW = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, dt: WeightDtype, d0: usize, d1: usize, w: u16) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try wordBytes(g, d0 * d1, w);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = dt.safetensorsTag(), .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_s.weight", hc, d, 0.0);
    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_a.weight", hc, d, 0.0);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_a_t", opts.wdt, 2 * hc * d, r_e, w_one);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_b_t", opts.wdt, r_e, hc * d, w_one);
    var p: u32 = 1;
    while (p < opts.num_passes) : (p += 1) {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gs_tanh", .{p}) catch unreachable, hc, d, 0.1);
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, 0.05);
    }
    for (tensors.items, 0..) |*t, idx| t.shape = &owned_shapes.items[idx];

    const st = try buildSafetensors(gpa, tensors.items);
    defer gpa.free(st);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    const json = try std.fmt.allocPrint(gpa,
        \\{{"format":"{s}","sha256":"{s}","num_passes":{d},"core_start":{d},"core_end":{d},"hc_count":{d},"hidden_size":{d},"mixer_layers":[],"mixer_source":"core_exit","s_hat_mode":"mul_ref_rms","coda_lora_layers":0,"loop_cd_omega":0.0,"loop_cd_ref":"prev","loop_cd_rms_mode":"global","has_dflash_bridges":false,"delta_rms_match":{s},"sushi_compat":{s},"dtype":"{s}","tensor_count":{d},"source_schema":"synthetic"}}
    , .{
        format,
        sha_hex,
        opts.num_passes,
        opts.core_start,
        opts.core_end,
        geom.hc_count,
        geom.hidden_size,
        if (opts.delta_rms_match) "true" else "false",
        if (opts.sushi_compat) "true" else "false",
        @tagName(opts.wdt),
        tensors.items.len,
    });
    defer gpa.free(json);

    try parent.createDirPath(io, sub);
    var sub_dir = try parent.openDir(io, sub, .{});
    defer sub_dir.close(io);
    try sub_dir.writeFile(io, .{ .sub_path = manifest_filename, .data = json });
    try sub_dir.writeFile(io, .{ .sub_path = weights_filename, .data = st });

    var path_buf: [512]u8 = undefined;
    const real = path_buf[0..try sub_dir.realPath(io, &path_buf)];
    return gpa.dupe(u8, real);
}

test "qwen4_loop: loads both default_t2 (mul_ref_rms+core_exit+global+dflash_bridges) and sft_v21_t3 (rms_match+layer_tap+per_stream+no coda gate) schemas" {
    const g = testGeom();

    // Schema 1: default_t2 style (every core layer has a mixer, core_exit, mul_ref_rms, global, dflash_bridges=true, bf16)
    const b1 = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{ 2, 3, 4, 5 }, .core_exit, .mul_ref_rms, 2, true, 0.0, .prev, .global, true, .bfloat16);
    defer testing.allocator.free(b1.json);
    defer testing.allocator.free(b1.st);
    const m1 = try parseMeta(testing.allocator, b1.json);
    var l1 = try parseLoaded(testing.allocator, m1, b1.st, g);
    defer l1.deinit();
    try testing.expectEqual(@as(u32, 2), l1.meta.num_passes);
    try testing.expectEqual(@as(usize, 4), l1.mixers.len);
    try testing.expectEqual(MixerSource.core_exit, l1.meta.mixer_source);
    try testing.expectEqual(SHatMode.mul_ref_rms, l1.meta.s_hat_mode);
    try testing.expectEqual(CdRmsMode.global, l1.meta.loop_cd_rms_mode);
    try testing.expect(l1.coreLayer(0, 2).get(.gdn_qkv) != null);
    try testing.expect(l1.coreLayer(0, 2).get(.moe_gate) != null);
    try testing.expect(l1.coreLayer(0, 3).get(.attn_q) != null);
    try testing.expect(l1.codaLayer(6).?.get(.moe_gate) != null);
    try testing.expect(l1.digest() != 0);
    try testing.expect(l1.digestAt(2) != l1.digestAt(3));
    try testing.expect(l1.residentBytes() > 0);
    // dflash_bridges.0.weight must be excluded from residentBytes (2*16*16 = 512 B smaller than full data span).
    try testing.expect(l1.residentBytes() < b1.st.len);

    // Schema 2: sft_v21_t3 style (sparse mixers [3, 5], layer_tap, rms_match, per_stream, coda_has_gate_lora=false, f16)
    const b2 = try makeSyntheticBundle(testing.allocator, g, 3, 2, 6, &.{ 3, 5 }, .layer_tap, .rms_match, 2, false, 0.35, .first, .per_stream, false, .float16);
    defer testing.allocator.free(b2.json);
    defer testing.allocator.free(b2.st);
    const m2 = try parseMeta(testing.allocator, b2.json);
    var l2 = try parseLoaded(testing.allocator, m2, b2.st, g);
    defer l2.deinit();
    try testing.expectEqual(@as(u32, 3), l2.meta.num_passes);
    try testing.expectEqual(@as(usize, 2), l2.mixers.len);
    try testing.expectEqual(MixerSource.layer_tap, l2.meta.mixer_source);
    try testing.expectEqual(SHatMode.rms_match, l2.meta.s_hat_mode);
    try testing.expectEqual(CdRmsMode.per_stream, l2.meta.loop_cd_rms_mode);
    try testing.expectEqual(@as(f32, 0.35), l2.meta.effectiveCdOmega(.{}, 3));
    try testing.expectEqual(@as(f32, 0.0), l2.meta.effectiveCdOmega(.{ .cd_omega = 0.0, .cd_omega_given = true }, 3));
    try testing.expectEqual(CdRef.first, l2.meta.effectiveCdRef(.{}));
    try testing.expectEqual(CdRef.prev, l2.meta.effectiveCdRef(.{ .cd_ref = .prev, .cd_ref_given = true }));
    try testing.expect(l2.codaLayer(6).?.get(.moe_gate) == null);
    try testing.expect(l2.codaLayer(6).?.get(.shared_up) != null);
    try testing.expectEqual(@as(usize, 0), l2.meta.passSlot(1));
    try testing.expectEqual(@as(usize, 1), l2.meta.passSlot(2));
    try testing.expectEqual(@as(usize, 1), l2.meta.passSlot(4)); // clamped to num_passes - 1
    try testing.expect(l1.digest() != l2.digest());
}

test "qwen4_loop: SHA mismatch, bad format, non-finite weights, wrong tensor_count, and out-of-range layers are refused" {
    const g = testGeom();
    const b = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.0, .prev, .global, false, .bfloat16);
    defer testing.allocator.free(b.json);
    defer testing.allocator.free(b.st);
    const mt = try parseMeta(testing.allocator, b.json);

    // 1. Corrupt byte -> LoopChecksum
    const bad_st = try testing.allocator.dupe(u8, b.st);
    defer testing.allocator.free(bad_st);
    bad_st[bad_st.len - 1] ^= 0xFF;
    try expectError(error.LoopChecksum, parseLoaded(testing.allocator, mt, bad_st, g));

    // 2. Non-finite BF16 (0x7FC0 NaN) with matching SHA -> LoopNonFinite
    const nan_st = try testing.allocator.dupe(u8, b.st);
    defer testing.allocator.free(nan_st);
    nan_st[nan_st.len - 2] = 0xC0;
    nan_st[nan_st.len - 1] = 0x7F;
    var mt_nan = mt;
    std.crypto.hash.sha2.Sha256.hash(nan_st, &mt_nan.sha256, .{});
    try expectError(error.LoopNonFinite, parseLoaded(testing.allocator, mt_nan, nan_st, g));

    // 3. Wrong tensor_count -> LoopTensorCount
    var mt_tc = mt;
    mt_tc.tensor_count += 1;
    try expectError(error.LoopTensorCount, parseLoaded(testing.allocator, mt_tc, b.st, g));

    // 4. Core/coda past model layers -> LoopCore
    var g_small = g;
    g_small.layers = 7;
    try expectError(error.LoopCore, parseLoaded(testing.allocator, mt, b.st, g_small));

    // 5. Wrong hidden_size -> LoopShape
    var g_dim = g;
    g_dim.hidden_size = 32;
    try expectError(error.LoopShape, parseLoaded(testing.allocator, mt, b.st, g_dim));

    // 6. Wrong format -> LoopFormat
    try expectError(error.LoopFormat, parseMeta(testing.allocator, "{\"format\":\"other\"}"));
}

test "qwen4_loop: visit mapping, directory discovery, default-off invariant, and header-only resident estimate" {
    const g = testGeom();
    const b = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.0, .prev, .global, true, .bfloat16);
    defer testing.allocator.free(b.json);
    defer testing.allocator.free(b.st);
    const mt = try parseMeta(testing.allocator, b.json);

    // Visit mapping for layers=8, core=[2,6), depth=3: 8 + 2*4 = 16 visits.
    try testing.expectEqual(@as(usize, 0), extraLayers(mt, 1));
    try testing.expectEqual(@as(usize, 8), extraLayers(mt, 3));
    try testing.expectEqual(@as(usize, 16), visits(mt, 8, 3));
    const expected_layers = [_]usize{ 0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7 };
    for (expected_layers, 0..) |exp, v| try testing.expectEqual(exp, visitLayer(mt, 3, v));
    try testing.expectEqual(@as(usize, 0), visitOf(mt, 3, 0, 0));
    try testing.expectEqual(@as(usize, 2), visitOf(mt, 3, 0, 2));
    try testing.expectEqual(@as(usize, 6), visitOf(mt, 3, 1, 2));
    try testing.expectEqual(@as(usize, 10), visitOf(mt, 3, 2, 2));
    try testing.expectEqual(@as(usize, 14), visitOf(mt, 3, 0, 6));

    // Disk round-trip + baked `<model_dir>/loop/` discovery + default-off invariant.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    try tmp.dir.createDirPath(io, baked_subdir);
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/" ++ manifest_filename, .data = b.json });
    try tmp.dir.writeFile(io, .{ .sub_path = baked_subdir ++ "/" ++ weights_filename, .data = b.st });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const model_dir = path_buf[0..root_len];

    try testing.expect(hasBakedAdapter(io, model_dir));
    // Default-off: `!spec.isRequested()` returns null without probing.
    try testing.expect((try resolveDirForSpec(testing.allocator, io, model_dir, .{})) == null);
    const resolved = (try resolveDirForSpec(testing.allocator, io, model_dir, .{ .enabled = true })).?;
    defer testing.allocator.free(resolved);

    var loaded = try load(testing.allocator, io, resolved, g);
    defer loaded.deinit();
    const est = try estimateResidentBytesFromDir(testing.allocator, io, resolved);
    try testing.expectEqual(loaded.residentBytes(), est);

    // A 0-byte manifest is rejected by hasBakedAdapter and treated as absent by resolveDir.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ manifest_filename, .data = "" });
    try testing.expect(!hasBakedAdapter(io, model_dir));
    try testing.expect((try resolveDir(testing.allocator, io, model_dir, null)) == null);

    // A non-empty corrupt baked manifest keeps hasBakedAdapter false (for Download repair),
    // while resolveDir propagates LoopMalformed / LoopFormat instead of silently returning null.
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ manifest_filename, .data = "{not json" });
    try testing.expect(!hasBakedAdapter(io, model_dir));
    try expectError(error.LoopMalformed, resolveDir(testing.allocator, io, model_dir, null));

    try tmp.dir.writeFile(io, .{ .sub_path = "loop/" ++ manifest_filename, .data = "{\"format\":\"wrong\"}" });
    try expectError(error.LoopFormat, resolveDir(testing.allocator, io, model_dir, null));
}

test "R2L-03: qwen4_loop Loaded.digest distinguishes loop_cd_omega, loop_cd_ref, and loop_cd_rms_mode and canonicalizes -0.0" {
    const g = testGeom();
    const b_base = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.0, .prev, .global, true, .bfloat16);
    defer testing.allocator.free(b_base.json);
    defer testing.allocator.free(b_base.st);
    const b_omega = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.5, .prev, .global, true, .bfloat16);
    defer testing.allocator.free(b_omega.json);
    defer testing.allocator.free(b_omega.st);
    const b_ref = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.5, .first, .global, true, .bfloat16);
    defer testing.allocator.free(b_ref.json);
    defer testing.allocator.free(b_ref.st);
    const b_rms = try makeSyntheticBundle(testing.allocator, g, 2, 2, 6, &.{3}, .core_exit, .mul_ref_rms, 2, true, 0.5, .prev, .per_stream, true, .bfloat16);
    defer testing.allocator.free(b_rms.json);
    defer testing.allocator.free(b_rms.st);

    try testing.expectEqualSlices(u8, b_base.st, b_omega.st);
    try testing.expectEqualSlices(u8, b_base.st, b_ref.st);
    try testing.expectEqualSlices(u8, b_base.st, b_rms.st);

    var l_base = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_base.json), b_base.st, g);
    defer l_base.deinit();
    var l_omega = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_omega.json), b_omega.st, g);
    defer l_omega.deinit();
    var l_ref = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_ref.json), b_ref.st, g);
    defer l_ref.deinit();
    var l_rms = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_rms.json), b_rms.st, g);
    defer l_rms.deinit();

    try testing.expect(l_base.digest() != l_omega.digest());
    try testing.expect(l_omega.digest() != l_ref.digest());
    try testing.expect(l_omega.digest() != l_rms.digest());

    var l_neg_zero = l_base;
    l_neg_zero.meta.loop_cd_omega = -0.0;
    try testing.expectEqual(l_base.digest(), l_neg_zero.digest());
}

fn makeV4ZeroLoraBundle(
    gpa: std.mem.Allocator,
    geom: Geometry,
    num_passes: u32,
    core_start: u32,
    core_end: u32,
    mixer_layers: []const u32,
    delta_rms_match: bool,
    sushi_compat: bool,
    emit_raw: bool,
    emit_tanh: bool,
    tanh_first: bool,
    extra_unknown_key: ?[]const u8,
) !struct { json: []u8, st: []u8 } {
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |s| gpa.free(s);
        owned_names.deinit(gpa);
    }
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| gpa.free(b);
        owned_bufs.deinit(gpa);
    }
    var owned_shapes = std.ArrayList([2]usize).empty;
    defer owned_shapes.deinit(gpa);
    var tensors = std.ArrayList(TestTensor).empty;
    defer tensors.deinit(gpa);

    const addF32 = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, d0: usize, d1: usize, v: f32) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try f32Bytes(g, d0 * d1, v);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "F32", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;
    const addW = struct {
        fn f(g: std.mem.Allocator, names: *std.ArrayList([]u8), bufs: *std.ArrayList([]u8), shapes: *std.ArrayList([2]usize), ts: *std.ArrayList(TestTensor), name: []const u8, d0: usize, d1: usize, w: u16) !void {
            const n = try g.dupe(u8, name);
            try names.append(g, n);
            const b = try wordBytes(g, d0 * d1, w);
            try bufs.append(g, b);
            try shapes.append(g, .{ d0, d1 });
            try ts.append(g, .{ .name = n, .dtype = "BF16", .shape = &.{ d0, d1 }, .bytes = b });
        }
    }.f;

    const hc: usize = geom.hc_count;
    const d: usize = geom.hidden_size;
    const r: usize = 4;
    const w_val = bf16FromF32(0.0625);

    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_s.weight", hc, d, 0.0);
    try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.norm_a.weight", hc, d, 0.0);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_a_t", 2 * hc * d, r, w_val);
    try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, "workspace_entry.entry_b_t", r, hc * d, w_val);

    const raw_gm: f32 = 0.5;
    const tanh_gm: f32 = std.math.tanh(raw_gm);
    const raw_gamma: f32 = -0.35;
    const tanh_gamma: f32 = std.math.tanh(raw_gamma);
    const raw_dk: f32 = 1.4;
    const tanh_dk: f32 = 1.0 + std.math.tanh(raw_dk - 1.0);

    var p: u32 = 1;
    while (p < num_passes) : (p += 1) {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gs_tanh", .{p}) catch unreachable, hc, d, 0.12);
        if (tanh_first and emit_tanh) {
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm_tanh", .{p}) catch unreachable, hc, d, tanh_gm);
        }
        if (emit_raw) {
            const v = if (sushi_compat) tanh_gm else raw_gm;
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm", .{p}) catch unreachable, hc, d, v);
        }
        if (!tanh_first and emit_tanh) {
            try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.workspace_entry.gm_tanh", .{p}) catch unreachable, hc, d, tanh_gm);
        }
    }

    for (mixer_layers) |lid| {
        var kb: [128]u8 = undefined;
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.norm.weight", .{lid}) catch unreachable, hc, d, 0.0);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.mix_a_t", .{lid}) catch unreachable, hc * d, r, w_val);
        try addW(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "mixer.{d}.mix_b_t", .{lid}) catch unreachable, r, hc * d, w_val);
        p = 1;
        while (p < num_passes) : (p += 1) {
            if (tanh_first and emit_tanh) {
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_dk);
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_gamma);
            }
            if (emit_raw) {
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ p, lid }) catch unreachable, hc, d, if (sushi_compat) tanh_dk else raw_dk);
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma", .{ p, lid }) catch unreachable, hc, d, if (sushi_compat) tanh_gamma else raw_gamma);
            }
            if (!tanh_first and emit_tanh) {
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.one_plus_dkappa_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_dk);
                try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, std.fmt.bufPrint(&kb, "pass.{d}.mixer.{d}.gamma_tanh", .{ p, lid }) catch unreachable, hc, d, tanh_gamma);
            }
        }
    }

    if (extra_unknown_key) |uk| {
        try addF32(gpa, &owned_names, &owned_bufs, &owned_shapes, &tensors, uk, hc, d, 0.0);
    }

    for (tensors.items, 0..) |*t, idx| t.shape = &owned_shapes.items[idx];

    const st = try buildSafetensors(gpa, tensors.items);
    errdefer gpa.free(st);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(st, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var jbuf = std.ArrayList(u8).empty;
    errdefer jbuf.deinit(gpa);
    try jbuf.print(gpa,
        \\{{"format":"{s}","source_ckpt":"ckpt_best.safetensors","source_schema":"looped_qwen4_exp_v1","sha256":"{s}","num_passes":{d},"core_start":{d},"core_end":{d},"hc_count":{d},"hidden_size":{d},"mixer_layers":[
    , .{ format, sha_hex, num_passes, core_start, core_end, geom.hc_count, geom.hidden_size });
    for (mixer_layers, 0..) |m, idx| {
        if (idx > 0) try jbuf.append(gpa, ',');
        try jbuf.print(gpa, "{d}", .{m});
    }
    try jbuf.print(gpa,
        \\],"mixer_source":"core_exit","s_hat_mode":"rms_match","delta_rms_match":{s},"sushi_compat":{s},"strip_zero_loras":true,"max_trained_passes":{d},"coda_lora_layers":0,"gate_lora_rank":16,"coda_gate_lora_rank":0,"loop_cd_omega":0.0,"loop_cd_ref":"first","loop_cd_rms_mode":"per_stream","loop_cd_rms_match":true,"has_dflash_bridges":false,"dtype":"bfloat16","tensor_count":{d}}}
    , .{
        if (delta_rms_match) "true" else "false",
        if (sushi_compat) "true" else "false",
        num_passes,
        tensors.items.len,
    });
    return .{ .json = try jbuf.toOwnedSlice(gpa), .st = st };
}

test "qwen4_loop: v4 delta_rms_match manifest, digest separation, *_tanh vs sushi_compat equivalence, and qwen4_moe 40L zero-LoRA geometry" {
    // Exact Looped-Qwen4-35B-A3B (qwen4_moe) layer layout (40L, hc=4, core=[12,28), mixers=[15,19,23,27], 0 LoRAs).
    const q4_moe_geom: Geometry = .{
        .layers = 40,
        .hidden_size = 16, // scaled D for fast host test; 40L/hc=4/core/mixers match Qwen4-35B-A3B exactly
        .hc_count = 4,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .attn_output_gate = true,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
        .num_experts = 256,
        .shared_expert_intermediate_size = 512,
    };
    const mixers = [_]u32{ 15, 19, 23, 27 };

    // 1. sushi/default_t3 style: delta_rms_match=true, sushi_compat=true, pre-folded raw keys (36 tensors).
    const b_sushi = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, true, true, false, false, null);
    defer testing.allocator.free(b_sushi.json);
    defer testing.allocator.free(b_sushi.st);
    const m_sushi = try parseMeta(testing.allocator, b_sushi.json);
    try testing.expect(m_sushi.delta_rms_match);
    try testing.expect(m_sushi.sushi_compat);
    try testing.expectEqual(@as(u32, 0), m_sushi.coda_lora_layers);
    try testing.expectEqual(@as(u32, 36), m_sushi.tensor_count);
    var l_sushi = try parseLoaded(testing.allocator, m_sushi, b_sushi.st, q4_moe_geom);
    defer l_sushi.deinit();

    // 2. mlx/default_t3 style: delta_rms_match=true, sushi_compat=false, raw + *_tanh keys (54 tensors).
    const b_mlx = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, false, true, true, false, null);
    defer testing.allocator.free(b_mlx.json);
    defer testing.allocator.free(b_mlx.st);
    const m_mlx = try parseMeta(testing.allocator, b_mlx.json);
    try testing.expect(m_mlx.delta_rms_match);
    try testing.expect(!m_mlx.sushi_compat);
    try testing.expectEqual(@as(u32, 54), m_mlx.tensor_count);
    var l_mlx = try parseLoaded(testing.allocator, m_mlx, b_mlx.st, q4_moe_geom);
    defer l_mlx.deinit();

    // 2b. Reversed key order (*_tanh BEFORE raw) and *_tanh-only (no raw keys) resolve identically to mlx/default_t3.
    const b_mlx_rev = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, false, true, true, true, null);
    defer testing.allocator.free(b_mlx_rev.json);
    defer testing.allocator.free(b_mlx_rev.st);
    var l_mlx_rev = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_mlx_rev.json), b_mlx_rev.st, q4_moe_geom);
    defer l_mlx_rev.deinit();

    const b_tanh_only = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, false, false, true, true, null);
    defer testing.allocator.free(b_tanh_only.json);
    defer testing.allocator.free(b_tanh_only.st);
    var l_tanh_only = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_tanh_only.json), b_tanh_only.st, q4_moe_geom);
    defer l_tanh_only.deinit();

    // 3. Raw-only v4 without sushi_compat: folds tanh(gm), tanh(gamma), 1 + tanh(dkappa) on load.
    const b_raw = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, false, true, false, false, null);
    defer testing.allocator.free(b_raw.json);
    defer testing.allocator.free(b_raw.st);
    var l_raw = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_raw.json), b_raw.st, q4_moe_geom);
    defer l_raw.deinit();

    // All variants resolve to IDENTICAL bounded gate values and IDENTICAL resident bytes!
    try testing.expectEqual(l_sushi.residentBytes(), l_mlx.residentBytes());
    try testing.expectEqual(l_sushi.residentBytes(), l_mlx_rev.residentBytes());
    try testing.expectEqual(l_sushi.residentBytes(), l_tanh_only.residentBytes());
    try testing.expectEqual(l_sushi.residentBytes(), l_raw.residentBytes());
    for (0..2) |ps| {
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_mlx.entry.gm[ps]);
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_mlx_rev.entry.gm[ps]);
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_tanh_only.entry.gm[ps]);
        try testing.expectEqualSlices(f32, l_sushi.entry.gm[ps], l_raw.entry.gm[ps]);
        for (l_sushi.mixers, l_mlx.mixers, l_mlx_rev.mixers, l_tanh_only.mixers, l_raw.mixers) |ms, mm, mrev, mto, mr| {
            try testing.expectEqualSlices(f32, ms.gamma[ps], mm.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.gamma[ps], mrev.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.gamma[ps], mto.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.gamma[ps], mr.gamma[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mm.one_plus_dkappa[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mrev.one_plus_dkappa[ps]);
            try testing.expectEqualSlices(f32, ms.one_plus_dkappa[ps], mto.one_plus_dkappa[ps]);
            for (ms.one_plus_dkappa[ps], mr.one_plus_dkappa[ps]) |a_v, b_v| {
                try testing.expectApproxEqAbs(a_v, b_v, 1e-6);
            }
        }
    }

    // 4. Digest MUST distinguish BOTH delta_rms_match=false vs true AND sushi_compat=true vs false on identical weights!
    const b_v3_same = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, false, true, true, false, false, null);
    defer testing.allocator.free(b_v3_same.json);
    defer testing.allocator.free(b_v3_same.st);
    try testing.expectEqualSlices(u8, b_sushi.st, b_v3_same.st);
    var l_v3_same = try parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_v3_same.json), b_v3_same.st, q4_moe_geom);
    defer l_v3_same.deinit();
    try testing.expect(!l_v3_same.meta.delta_rms_match);
    try testing.expect(l_sushi.digest() != l_v3_same.digest());

    var m_same_st_raw = m_sushi;
    m_same_st_raw.sushi_compat = false;
    var l_same_st_raw = try parseLoaded(testing.allocator, m_same_st_raw, b_sushi.st, q4_moe_geom);
    defer l_same_st_raw.deinit();
    try testing.expect(l_sushi.digest() != l_same_st_raw.digest());

    // 5. Header-only resident byte estimate matches loaded.residentBytes() for sushi/, mlx/, and *_tanh-only bundles!
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const io = testing.io;
        try tmp.dir.createDirPath(io, "sushi");
        try tmp.dir.createDirPath(io, "mlx");
        try tmp.dir.createDirPath(io, "tanh_only");
        try tmp.dir.writeFile(io, .{ .sub_path = "sushi/" ++ manifest_filename, .data = b_sushi.json });
        try tmp.dir.writeFile(io, .{ .sub_path = "sushi/" ++ weights_filename, .data = b_sushi.st });
        try tmp.dir.writeFile(io, .{ .sub_path = "mlx/" ++ manifest_filename, .data = b_mlx.json });
        try tmp.dir.writeFile(io, .{ .sub_path = "mlx/" ++ weights_filename, .data = b_mlx.st });
        try tmp.dir.writeFile(io, .{ .sub_path = "tanh_only/" ++ manifest_filename, .data = b_tanh_only.json });
        try tmp.dir.writeFile(io, .{ .sub_path = "tanh_only/" ++ weights_filename, .data = b_tanh_only.st });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const root = pbuf[0..try tmp.dir.realPath(io, &pbuf)];
        const s_dir = try std.fs.path.join(testing.allocator, &.{ root, "sushi" });
        defer testing.allocator.free(s_dir);
        const m_dir = try std.fs.path.join(testing.allocator, &.{ root, "mlx" });
        defer testing.allocator.free(m_dir);
        const t_dir = try std.fs.path.join(testing.allocator, &.{ root, "tanh_only" });
        defer testing.allocator.free(t_dir);
        try testing.expectEqual(l_sushi.residentBytes(), try estimateResidentBytesFromDir(testing.allocator, io, s_dir));
        try testing.expectEqual(l_mlx.residentBytes(), try estimateResidentBytesFromDir(testing.allocator, io, m_dir));
        try testing.expectEqual(l_tanh_only.residentBytes(), try estimateResidentBytesFromDir(testing.allocator, io, t_dir));
    }

    // 6. Reject *_tanh keys when delta_rms_match=false, reject unknown keys, and reject malformed *_tanh tensors (dtype/shape/NaN)!
    const b_v3_tanh = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, false, false, true, true, false, null);
    defer testing.allocator.free(b_v3_tanh.json);
    defer testing.allocator.free(b_v3_tanh.st);
    try expectError(error.LoopKeyUnexpected, parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_v3_tanh.json), b_v3_tanh.st, q4_moe_geom));

    const b_unk = try makeV4ZeroLoraBundle(testing.allocator, q4_moe_geom, 3, 12, 28, &mixers, true, false, true, true, false, "pass.1.workspace_entry.bogus_gate");
    defer testing.allocator.free(b_unk.json);
    defer testing.allocator.free(b_unk.st);
    try expectError(error.LoopKeyUnexpected, parseLoaded(testing.allocator, try parseMeta(testing.allocator, b_unk.json), b_unk.st, q4_moe_geom));

    // Malformed *_tanh: NaN in gm_tanh -> LoopNonFinite, wrong dtype/shape -> LoopShape.
    {
        const hc: usize = q4_moe_geom.hc_count;
        const d: usize = q4_moe_geom.hidden_size;
        const w_val = bf16FromF32(0.0625);
        const f_zero = try f32Bytes(testing.allocator, hc * d, 0.0);
        defer testing.allocator.free(f_zero);
        const f_nan = try f32Bytes(testing.allocator, hc * d, std.math.nan(f32));
        defer testing.allocator.free(f_nan);
        const f_bad_shape = try f32Bytes(testing.allocator, hc * (d - 1), 0.1);
        defer testing.allocator.free(f_bad_shape);
        const w_ea = try wordBytes(testing.allocator, 2 * hc * d * 4, w_val);
        defer testing.allocator.free(w_ea);
        const w_eb = try wordBytes(testing.allocator, 4 * hc * d, w_val);
        defer testing.allocator.free(w_eb);
        const w_bad_dt = try wordBytes(testing.allocator, hc * d, w_val);
        defer testing.allocator.free(w_bad_dt);

        const cases = [_]struct { tensor: TestTensor, expected: Error }{
            .{ .tensor = .{ .name = "pass.1.workspace_entry.gm_tanh", .dtype = "F32", .shape = &.{ hc, d }, .bytes = f_nan }, .expected = error.LoopNonFinite },
            .{ .tensor = .{ .name = "pass.1.workspace_entry.gm_tanh", .dtype = "BF16", .shape = &.{ hc, d }, .bytes = w_bad_dt }, .expected = error.LoopShape },
            .{ .tensor = .{ .name = "pass.1.workspace_entry.gm_tanh", .dtype = "F32", .shape = &.{ hc, d - 1 }, .bytes = f_bad_shape }, .expected = error.LoopShape },
        };
        for (cases) |c| {
            const ts = [_]TestTensor{
                .{ .name = "workspace_entry.norm_s.weight", .dtype = "F32", .shape = &.{ hc, d }, .bytes = f_zero },
                .{ .name = "workspace_entry.norm_a.weight", .dtype = "F32", .shape = &.{ hc, d }, .bytes = f_zero },
                .{ .name = "workspace_entry.entry_a_t", .dtype = "BF16", .shape = &.{ 2 * hc * d, 4 }, .bytes = w_ea },
                .{ .name = "workspace_entry.entry_b_t", .dtype = "BF16", .shape = &.{ 4, hc * d }, .bytes = w_eb },
                .{ .name = "pass.1.workspace_entry.gs_tanh", .dtype = "F32", .shape = &.{ hc, d }, .bytes = f_zero },
                c.tensor,
            };
            const st = try buildSafetensors(testing.allocator, &ts);
            defer testing.allocator.free(st);
            var mt_bad: Meta = .{
                .sha256 = undefined,
                .num_passes = 2,
                .core_start = 12,
                .core_end = 28,
                .hc_count = @intCast(hc),
                .hidden_size = @intCast(d),
                .mixer_source = .core_exit,
                .s_hat_mode = .rms_match,
                .coda_lora_layers = 0,
                .delta_rms_match = true,
                .sushi_compat = false,
                .dtype = .bfloat16,
                .tensor_count = ts.len,
            };
            std.crypto.hash.sha2.Sha256.hash(st, &mt_bad.sha256, .{});
            try expectError(c.expected, parseLoaded(testing.allocator, mt_bad, st, q4_moe_geom));
        }
    }
}

test "qwen4 loop: .sushi-loop-meta.json sidecar does not interfere with readMetaFromDir, estimateResidentBytesFromDir, or load" {
    const a = testing.allocator;
    const io = testing.io;
    const geom: Geometry = .{
        .layers = 40,
        .hidden_size = 16,
        .hc_count = 4,
        .full_attention_interval = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .attn_output_gate = true,
        .linear_num_key_heads = 16,
        .linear_key_head_dim = 128,
        .linear_num_value_heads = 32,
        .linear_value_head_dim = 128,
        .num_experts = 256,
        .shared_expert_intermediate_size = 512,
    };
    const mixers = [_]u32{};
    const b = try makeV4ZeroLoraBundle(a, geom, 3, 12, 28, &mixers, true, false, true, true, false, null);
    defer a.free(b.json);
    defer a.free(b.st);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = b.json });
    try tmp.dir.writeFile(io, .{ .sub_path = weights_filename, .data = b.st });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const loop_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    var sha_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(b.st, &sha_raw, .{});
    const sha_hex = std.fmt.bytesToHex(sha_raw, .lower);
    try loop_spec.writeLoopMeta(a, io, loop_dir, catalog_entries[0].repo, "deadbeef1234", &sha_hex, "v1.0-t3", 1_700_000_000);

    const mt = try readMetaFromDir(a, io, loop_dir);
    try testing.expectEqual(@as(u32, 3), mt.num_passes);
    try testing.expectEqual(@as(u32, @intCast(geom.hidden_size)), mt.hidden_size);

    const est = try estimateResidentBytesFromDir(a, io, loop_dir);
    var loaded = try load(a, io, loop_dir, geom);
    defer loaded.deinit();
    try testing.expectEqual(@as(u32, 3), loaded.meta.num_passes);
    try testing.expectEqual(loaded.residentBytes(), est);
}

test "qwen4 loop: default depth=2 and cd_omega=0.25 with explicit flag/manifest overrides" {
    var mt: Meta = .{
        .sha256 = @splat(0x42),
        .num_passes = 3,
        .core_start = 16,
        .core_end = 32,
        .hc_count = 4,
        .hidden_size = 2560,
        .mixer_source = .core_exit,
        .s_hat_mode = .rms_match,
        .coda_lora_layers = 8,
        .loop_cd_omega = 0.0,
        .loop_cd_ref = .prev,
        .loop_cd_rms_mode = .per_stream,
        .dtype = .bfloat16,
        .tensor_count = 16,
    };

    // Bare --loop defaults to depth=2 and cd_omega=0.25.
    const bare: LoopSpec = .{ .enabled = true };
    try testing.expectEqual(@as(u32, 2), mt.effectiveDepth(bare));
    try testing.expectApproxEqAbs(@as(f32, 0.25), mt.effectiveCdOmega(bare, 2), 1e-6);
    try testing.expectEqual(@as(f32, 0.0), mt.effectiveCdOmega(bare, 1));

    // Runtime digest of bare --loop matches explicit --loop-depth 2 --loopcd-omega 0.25.
    const explicit_default: LoopSpec = .{
        .enabled = true,
        .depth = 2,
        .cd_omega = 0.25,
        .cd_omega_given = true,
    };
    try testing.expectEqual(mt.runtimeDigest(explicit_default), mt.runtimeDigest(bare));

    // Explicit overrides win: --loop-depth 3, --loop-depth 1, --loopcd-omega 0, --loopcd-omega 0.15.
    try testing.expectEqual(@as(u32, 3), mt.effectiveDepth(.{ .enabled = true, .depth = 3 }));
    try testing.expectEqual(@as(u32, 1), mt.effectiveDepth(.{ .enabled = true, .depth = 1 }));
    try testing.expectEqual(@as(f32, 0.0), mt.effectiveCdOmega(.{ .enabled = true, .cd_omega = 0.0, .cd_omega_given = true }, 2));
    try testing.expectApproxEqAbs(@as(f32, 0.15), mt.effectiveCdOmega(.{ .enabled = true, .cd_omega = 0.15, .cd_omega_given = true }, 2), 1e-6);

    // Nonzero manifest loop_cd_omega outranks arch default, while explicit --loopcd-omega 0 still disables it.
    mt.loop_cd_omega = 0.35;
    try testing.expectApproxEqAbs(@as(f32, 0.35), mt.effectiveCdOmega(bare, 2), 1e-6);
    try testing.expectEqual(@as(f32, 0.0), mt.effectiveCdOmega(.{ .enabled = true, .cd_omega = 0.0, .cd_omega_given = true }, 2));
}

test "qwen4_loop fold: addLoraDelta matches live (x @ a_t) @ b_eff_t exactly (transposed-convention parity)" {
    const t = std.testing;
    const a = t.allocator;
    // Tiny case: in=5, rank=3, out=4. W_folded = W_base + (a_t @ b_eff_t)^T written in
    // public [in, out] layout, i.e. delta[i,j] = sum_k a_t[i,k] * b_eff_t[k,j].
    const in: usize = 5;
    const rank: usize = 3;
    const out: usize = 4;
    const w_base = [_]f32{
        0.1, -0.2, 0.3, -0.4,
        0.5, -0.6, 0.7, -0.8,
        0.9, -1.0, 1.1, -1.2,
        1.3, -1.4, 1.5, -1.6,
        1.7, -1.8, 1.9, -2.0,
    };
    const a_t = [_]f32{
        0.11,  0.22,  0.33,
        -0.44, 0.55,  -0.66,
        0.77,  -0.88, 0.99,
        -1.1,  1.2,   -1.3,
        1.4,   -1.5,  1.6,
    };
    const b_eff_t = [_]f32{
        0.05, -0.15, 0.25, -0.35,
        0.45, -0.55, 0.65, -0.75,
        0.85, -0.95, 1.05, -1.15,
    };
    const x = [_]f32{ 1.1, -0.7, 0.4, 1.5, -0.9 };

    var w_folded = w_base;
    addLoraDelta(&w_folded, &a_t, &b_eff_t, in, rank, out);

    // Live reference: y = x @ W_base + (x @ a_t) @ b_eff_t.
    var mid: [rank]f64 = @splat(0);
    for (0..rank) |k| {
        for (0..in) |i| mid[k] += @as(f64, x[i]) * @as(f64, a_t[i * rank + k]);
    }
    for (0..out) |j| {
        var want: f64 = 0;
        for (0..in) |i| want += @as(f64, x[i]) * @as(f64, w_base[i * out + j]);
        for (0..rank) |k| want += mid[k] * @as(f64, b_eff_t[k * out + j]);
        var got: f64 = 0;
        for (0..in) |i| got += @as(f64, x[i]) * @as(f64, w_folded[i * out + j]);
        try t.expectApproxEqAbs(@as(f32, @floatCast(want)), @as(f32, @floatCast(got)), 1e-6);
    }

    // Word codecs are exact on the adapter's BF16/F16 words (0.0625 used by fixtures).
    try t.expectEqual(@as(f32, 0.0625), bf16ToF32(0x3D80));
    try t.expectEqual(@as(f32, 0.0625), f16ToF32(0x2C00));
    try t.expectEqual(@as(f32, -1.0), bf16ToF32(0xBF80));
    try t.expectEqual(@as(f32, -1.0), f16ToF32(0xBC00));
    try t.expectEqual(@as(f32, 0.0), wordToF32(.bfloat16, 0));
    try t.expectEqual(@as(f32, 0.0), wordToF32(.float16, 0));
    _ = a;
}

test "qwen4_loop fold: SUSHI_LOOP_LIVE bypass and absent folded file resolve cleanly" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const g = testGeom();
    var mt: Meta = .{
        .sha256 = @splat(0xAB),
        .num_passes = 2,
        .core_start = 2,
        .core_end = 4,
        .hc_count = g.hc_count,
        .hidden_size = g.hidden_size,
        .mixer_source = .core_exit,
        .s_hat_mode = .mul_ref_rms,
        .coda_lora_layers = 0,
        .dtype = .bfloat16,
        .tensor_count = 1,
    };
    const projs = [_]FoldedProj{.{ .pass = 1, .layer = 2, .target = .gdn_qkv, .in_dim = 16, .out_dim = 24, .rep = .bf16 }};

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [512]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Absent file -> .absent (live LoRA fallback, never an error).
    try t.expectEqual(FoldedCheck.absent, (inspectFoldedTrunk(gpa, io, root, root, mt, g, &projs)));
    try t.expect(probeFoldedTrunk(gpa, io, root, mt, g, &projs) == null);

    // Truncated file -> .mismatch (clean fallback).
    try tmp.dir.writeFile(io, .{ .sub_path = folded_filename, .data = "tiny" });
    switch (inspectFoldedTrunk(gpa, io, root, root, mt, g, &projs)) {
        .mismatch => {},
        else => return error.TestUnexpectedResult,
    }
    _ = &mt;
}

test "qwen4_loop fold: proj list covers every adapted target exactly once per pass slot" {
    const t = std.testing;
    const gpa = t.allocator;
    const g = testGeom(); // layers=8, H=16; layer 3 is QSA (interval 4), 2 & 4 are GDN
    const mt: Meta = .{
        .sha256 = @splat(0x5A),
        .num_passes = 2,
        .core_start = 2,
        .core_end = 4,
        .hc_count = g.hc_count,
        .hidden_size = g.hidden_size,
        .mixer_source = .core_exit,
        .s_hat_mode = .mul_ref_rms,
        .coda_lora_layers = 1,
        .dtype = .bfloat16,
        .tensor_count = 1,
    };
    const Ctx = struct {
        fn rep(_: *anyopaque, _: u32, _: Target) ?FoldedRep {
            return .bf16;
        }
    };
    var ctxv: u8 = 0;
    const projs = try foldedProjList(gpa, mt, g, Ctx.rep, @ptrCast(&ctxv));
    defer gpa.free(projs);
    // GDN layer: 5 GDN + router + 3 shared = 9. QSA layer: 4 attn + router + 3 shared = 8.
    // pass1 core (2..4) = 9 + 8 = 17; coda layer 4 (GDN) = 9. Total 26.
    try t.expectEqual(@as(usize, 26), projs.len);
    var seen_gdn_qkv = false;
    var seen_attn_o_coda = false;
    for (projs) |p| {
        if (p.pass == 1 and p.layer == 2 and p.target == .gdn_qkv) seen_gdn_qkv = true;
        if (p.pass == 0 and p.layer == 4 and p.target == .attn_o) seen_attn_o_coda = true;
    }
    try t.expect(seen_gdn_qkv);
    try t.expect(!seen_attn_o_coda); // layer 4 is GDN: no QSA targets
}

test "qwen4_loop fold: runtime digest folds folded digest distinctly, live digest unchanged" {
    const t = std.testing;
    var mt: Meta = .{
        .sha256 = @splat(0x11),
        .num_passes = 3,
        .core_start = 16,
        .core_end = 32,
        .hc_count = 4,
        .hidden_size = 2560,
        .mixer_source = .core_exit,
        .s_hat_mode = .mul_ref_rms,
        .coda_lora_layers = 8,
        .dtype = .bfloat16,
        .tensor_count = 829,
    };
    const spec: LoopSpec = .{ .enabled = true, .depth = 2, .cd_omega = 0.25, .cd_omega_given = true };
    const live = mt.runtimeDigest(spec);
    try t.expectEqual(live, mt.runtimeDigestWithFolded(spec, null));
    const folded: FoldedMeta = .{
        .adapter_sha256 = @splat(0x22),
        .base_trunk_sha256 = @splat(0x33),
        .rate_n = 96,
        .core_start = 16,
        .core_end = 32,
        .coda_layers = 8,
        .calib_rows = 0,
        .header_sha256 = @splat(0x44),
        .resident_bytes = 1234,
    };
    const fd = folded.digest();
    try t.expect(fd != 0);
    try t.expect(mt.runtimeDigestWithFolded(spec, fd) != live);
    try t.expect(mt.runtimeDigestWithFolded(spec, fd) != mt.runtimeDigestWithFolded(spec, fd ^ 2));
    // Bare --loop --loop-depth 2 --loopcd-omega 0.25 resolves to the same live digest.
    const bare: LoopSpec = .{ .enabled = true };
    try t.expectEqual(live, blk: {
        var m2 = mt;
        break :blk m2.runtimeDigest(bare);
    });
    _ = &mt;
}

/// tensor/loop_ops.zig passes a single i32 to Metal. All ones applies to every token,
/// even beyond bit 31. A null mask selects per-slot dispatch for wider mixed batches.
pub fn joinedCdMask(tokens: usize, all_think: bool, mask: u32) ?u32 {
    if (all_think) return std.math.maxInt(u32);
    return if (tokens <= @bitSizeOf(u32)) mask else null;
}

test "qwen4 LoopCD joins mixed masks through 32 tokens and only all-thinking beyond" {
    try std.testing.expectEqual(@as(?u32, 0x80000001), joinedCdMask(32, false, 0x80000001));
    try std.testing.expect(joinedCdMask(33, false, 0xFFFFFFFF) == null);
    try std.testing.expect(joinedCdMask(64, false, 0) == null);
    try std.testing.expectEqual(@as(?u32, 0xFFFFFFFF), joinedCdMask(64, true, 0xFFFFFFFF));
}

/// Longest prefix of whole slots that fits the expert kernel. An oversized
/// slot runs alone so the caller always advances.
pub fn moeGroupLen(rows: anytype, limit: usize) usize {
    var tokens: usize = 0;
    for (rows, 0..) |row, i| {
        tokens += @intCast(row.seq);
        if (tokens > limit) return @max(i, 1);
    }
    return rows.len;
}

test "qwen4 loop MoE keeps complete verify slots within the decode row limit" {
    const Row = struct { seq: c_int };
    const six: [4]Row = @splat(.{ .seq = 6 });
    const mixed = [_]Row{ .{ .seq = 1 }, .{ .seq = 7 }, .{ .seq = 4 }, .{ .seq = 5 } };
    try std.testing.expectEqual(@as(usize, 2), moeGroupLen(&six, 16));
    try std.testing.expectEqual(@as(usize, 3), moeGroupLen(&mixed, 16));
    try std.testing.expectEqual(@as(usize, 3), moeGroupLen(mixed[1..], 16));
    try std.testing.expectEqual(@as(usize, 1), moeGroupLen(mixed[1..], 6));
}

test "qwen4_loop: parseLoaded frees partially initialized mixers on allocation failure" {
    const g = testGeom();
    const b = try makeV4ZeroLoraBundle(testing.allocator, g, 2, 2, 4, &.{ 2, 3 }, true, true, true, false, false, null);
    defer testing.allocator.free(b.json);
    defer testing.allocator.free(b.st);
    const mt = try parseMeta(testing.allocator, b.json);
    try testing.expectEqual(2, mt.mixer_layers_len);

    try testing.checkAllAllocationFailures(testing.allocator, struct {
        fn run(gpa: std.mem.Allocator, meta: Meta, payload: []const u8, geom: Geometry) !void {
            var loaded = try parseLoaded(gpa, meta, payload, geom);
            loaded.deinit();
        }
    }.run, .{ mt, b.st, g });
}

test "qwen4_loop: computeBaseTrunkSha256Qwen4 v2 ignores pack_revision metadata and STQ bitwidth changes but detects mutated anchor weights" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "qa");
    try tmp.dir.createDirPath(io, "qb");
    try tmp.dir.createDirPath(io, "qc");

    const buildPack = struct {
        fn make(alloc: std.mem.Allocator, io_: std.Io, base: std.Io.Dir, sub: []const u8, meta_json: []const u8, prefix: []const u8, trellis_n: usize, anchor_byte: u8) !void {
            const tr_bytes = trellis_n * 2;
            const hdr = try std.fmt.allocPrint(
                alloc,
                "{{\"__metadata__\":{s},\"{s}layers.2.attn_hyper_connection.block_inject_weight.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}},\"{s}layers.2.mlp_hyper_connection.block_inject_weight.weight\":{{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[16,32]}},\"{s}layers.2.self_attn.q_proj.trellis\":{{\"dtype\":\"U16\",\"shape\":[1,1,{d}],\"data_offsets\":[32,{d}]}}}}",
                .{ meta_json, prefix, prefix, prefix, trellis_n, 32 + tr_bytes },
            );
            defer alloc.free(hdr);
            const buf = try alloc.alloc(u8, 8 + hdr.len + 32 + tr_bytes);
            defer alloc.free(buf);
            std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
            @memcpy(buf[8 .. 8 + hdr.len], hdr);
            @memset(buf[8 + hdr.len ..], anchor_byte);
            @memset(buf[8 + hdr.len + 32 ..], @as(u8, @truncate(trellis_n)));
            const shard_path = try std.fmt.allocPrint(alloc, "{s}/model-trunk.safetensors", .{sub});
            defer alloc.free(shard_path);
            try base.writeFile(io_, .{ .sub_path = shard_path, .data = buf });
            const idx = try std.fmt.allocPrint(
                alloc,
                "{{\"weight_map\":{{\"{s}layers.2.attn_hyper_connection.block_inject_weight.weight\":\"model-trunk.safetensors\",\"{s}layers.2.mlp_hyper_connection.block_inject_weight.weight\":\"model-trunk.safetensors\"}}}}",
                .{ prefix, prefix },
            );
            defer alloc.free(idx);
            const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{sub});
            defer alloc.free(idx_path);
            try base.writeFile(io_, .{ .sub_path = idx_path, .data = idx });
        }
    }.make;

    try buildPack(a, io, tmp.dir, "qa", "{\"format\":\"stq\",\"k\":\"6\"}", "language_model.model.", 48, 0x21);
    try buildPack(a, io, tmp.dir, "qb", "{\"format\":\"stq\",\"k\":\"4\",\"pack_revision\":\"2.0\"}", "model.", 32, 0x21);
    try buildPack(a, io, tmp.dir, "qc", "{\"format\":\"stq\",\"k\":\"6\"}", "language_model.model.", 48, 0x22);
    // Native HF BF16 Qwen4 checkpoint uses `model.language_model.layers.*` prefix.
    try tmp.dir.createDirPath(io, "qbf16");
    try buildPack(a, io, tmp.dir, "qbf16", "{}", "model.language_model.", 16, 0x21);

    const dir_a = try std.fs.path.join(a, &.{ root, "qa" });
    defer a.free(dir_a);
    const dir_b = try std.fs.path.join(a, &.{ root, "qb" });
    defer a.free(dir_b);
    const dir_c = try std.fs.path.join(a, &.{ root, "qc" });
    defer a.free(dir_c);
    const dir_bf16 = try std.fs.path.join(a, &.{ root, "qbf16" });
    defer a.free(dir_bf16);

    const sha_a = try computeBaseTrunkSha256Qwen4(a, io, dir_a, &.{2}, 4);
    const sha_b = try computeBaseTrunkSha256Qwen4(a, io, dir_b, &.{2}, 4);
    const sha_c = try computeBaseTrunkSha256Qwen4(a, io, dir_c, &.{2}, 4);
    const sha_bf16 = try computeBaseTrunkSha256Qwen4(a, io, dir_bf16, &.{2}, 4);

    try testing.expectEqualSlices(u8, &sha_a, &sha_b);
    try testing.expectEqualSlices(u8, &sha_a, &sha_bf16);
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_c));

    // Un-indexed single-shard `model-trunk.safetensors` matches indexed v2 digest identically.
    try tmp.dir.createDirPath(io, "qsingle");
    try buildPack(a, io, tmp.dir, "qsingle", "{}", "language_model.model.", 48, 0x21);
    try tmp.dir.deleteFile(io, "qsingle/model.safetensors.index.json");
    const dir_single = try std.fs.path.join(a, &.{ root, "qsingle" });
    defer a.free(dir_single);
    const sha_single = try computeBaseTrunkSha256Qwen4(a, io, dir_single, &.{2}, 4);
    try testing.expectEqualSlices(u8, &sha_a, &sha_single);

    // matchesBaseTrunkSha256Qwen4 accepts both v2 and legacy v1 (e.g. already-shipped folded_trunk.safetensors),
    // while rejecting mutated anchor bytes on v2.
    var dir_a_h = try tmp.dir.openDir(io, "qa", .{ .iterate = true });
    defer dir_a_h.close(io);
    const sha_a_v1 = try computeBaseTrunkSha256Qwen4V1(a, io, dir_a_h, &.{2}, 4);
    try testing.expect(!std.mem.eql(u8, &sha_a, &sha_a_v1));
    try testing.expect(try matchesBaseTrunkSha256Qwen4(a, io, dir_a, &.{2}, 4, &sha_a));
    try testing.expect(try matchesBaseTrunkSha256Qwen4(a, io, dir_a, &.{2}, 4, &sha_a_v1));
    try testing.expect(!(try matchesBaseTrunkSha256Qwen4(a, io, dir_c, &.{2}, 4, &sha_a)));

    // Fail-closed: unsafe weight_map path and truncated anchor shard must never silently fall back to v1.
    try tmp.dir.createDirPath(io, "qunsafe");
    try tmp.dir.writeFile(io, .{ .sub_path = "qunsafe/model.safetensors.index.json", .data = "{\"weight_map\":{\"language_model.model.layers.2.attn_hyper_connection.block_inject_weight.weight\":\"../qa/model-trunk.safetensors\",\"language_model.model.layers.2.mlp_hyper_connection.block_inject_weight.weight\":\"../qa/model-trunk.safetensors\"}}" });
    const dir_unsafe = try std.fs.path.join(a, &.{ root, "qunsafe" });
    defer a.free(dir_unsafe);
    try expectError(error.BaseTrunkMissing, computeBaseTrunkSha256Qwen4(a, io, dir_unsafe, &.{2}, 4));

    try tmp.dir.createDirPath(io, "qtrunc");
    try buildPack(a, io, tmp.dir, "qtrunc", "{}", "language_model.model.", 48, 0x21);
    const orig_sh = try tmp.dir.readFileAlloc(io, "qtrunc/model-trunk.safetensors", a, .limited(1 << 20));
    defer a.free(orig_sh);
    try tmp.dir.writeFile(io, .{ .sub_path = "qtrunc/model-trunk.safetensors", .data = orig_sh[0 .. orig_sh.len - 48 * 2 - 4] });
    const dir_trunc = try std.fs.path.join(a, &.{ root, "qtrunc" });
    defer a.free(dir_trunc);
    try expectError(error.BaseTrunkMissing, computeBaseTrunkSha256Qwen4(a, io, dir_trunc, &.{2}, 4));
    try expectError(error.BaseTrunkMissing, matchesBaseTrunkSha256Qwen4(a, io, dir_trunc, &.{2}, 4, &sha_a));

    // OOM safety across indexed cached v2 path (zero leaked fds, headers, or keys).
    try testing.checkAllAllocationFailures(a, struct {
        fn run(gpa: std.mem.Allocator, io_: std.Io, d_idx: []const u8) !void {
            _ = try computeBaseTrunkSha256Qwen4(gpa, io_, d_idx, &.{2}, 4);
        }
    }.run, .{ io, dir_a });
}
