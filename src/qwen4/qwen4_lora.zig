//! Cooler-native regular (`T=1`, non-recurrent) LoRA adapter loader & header probe for Qwen4
//! (`qwen4_moe` and `qwen4_exp`) launched with `--lora <dir>`.
//!
//! Pure MLX-free leaf module with zero global mutable state so `zig build test-host-bills-arch`
//! (`host_tier = true`) and `zig build units-check` validate it directly without any MLX linkage.
//!
//! Directory layout (`format == "layerstream-sushi-wide1"` or `"sushi-qwen4-lora-v1"`):
//!   - `adapter_config.json` (manifest + SHA-256 of `adapter.safetensors`)
//!   - `adapter.safetensors` (14 dense Qwen4 projections across GDN, QSA, and MoE router + shared expert)
const std = @import("std");
const model = @import("../model.zig");
const bundle = @import("../loop_bundle.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const manifest_filename = "adapter_config.json";
pub const weights_filename = "adapter.safetensors";
pub const format_layerstream = "layerstream-sushi-wide1";
pub const format_sushi = "sushi-qwen4-lora-v1";

pub const max_rank: u32 = 128;
const max_json_bytes: usize = 1 << 20; // 1 MiB
const max_header_bytes: u64 = 16 << 20; // 16 MiB
const max_payload_bytes: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

pub const WeightDtype = enum(u8) {
    bfloat16 = 1,
    float16 = 2,
    float32 = 3,

    pub fn tag(self: WeightDtype) u8 {
        return @backingInt(self);
    }

    pub fn elemBytes(self: WeightDtype) u64 {
        return switch (self) {
            .bfloat16, .float16 => 2,
            .float32 => 4,
        };
    }

    pub fn fromManifestStr(s: []const u8) ?WeightDtype {
        if (std.mem.eql(u8, s, "float32")) return .float32;
        if (std.mem.eql(u8, s, "bfloat16")) return .bfloat16;
        if (std.mem.eql(u8, s, "float16")) return .float16;
        return null;
    }
};

pub const RoundMode = enum(u8) {
    sushi = 0,
    trainer = 1,

    pub fn roundTag(self: RoundMode) u8 {
        return @backingInt(self);
    }

    pub fn fromManifestStr(s: []const u8) ?RoundMode {
        if (std.mem.eql(u8, s, "sushi")) return .sushi;
        if (std.mem.eql(u8, s, "trainer")) return .trainer;
        return null;
    }
};

pub const SourceDtype = enum {
    f32,
    bf16,
    f16,

    pub fn fromSafetensorsStr(s: []const u8) ?SourceDtype {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        return null;
    }

    pub fn elemBytes(self: SourceDtype) usize {
        return switch (self) {
            .f32 => 4,
            .bf16, .f16 => 2,
        };
    }
};

/// All 14 dense Qwen4 projections supported by regular (`T=1`) Cooler LoRA.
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
    // MoE router + shared expert gate + shared expert MLP (5)
    moe_gate,
    shared_expert_gate,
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
        if (std.mem.eql(u8, s, "mlp.gate")) return .moe_gate;
        if (std.mem.eql(u8, s, "mlp.shared_expert_gate")) return .shared_expert_gate;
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
            .moe_gate => "mlp.gate",
            .shared_expert_gate => "mlp.shared_expert_gate",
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

pub const Error = error{
    FileNotFound,
    LoopManifestInLoraFlag,
    LoraUnsupportedFormat,
    LoraInvalidRank,
    LoraInvalidScale,
    LoraScaleMismatch,
    LoraInvalidRound,
    LoraUnsupportedDtype,
    LoraChecksumMismatch,
    LoraUnsupportedTarget,
    LoraManifestMismatch,
    LoraDuplicateTensor,
    LoraLayerOutOfRange,
    LoraBadShape,
    LoraEmptyAdapter,
    LoraUnpairedFactor,
    LoraHeaderMalformed,
    LoraNonFiniteWeight,
    OutOfMemory,
};

/// Returns `[in_dim, out_dim]` for `(layer_idx, target)` on `config`, verifying layer-type compatibility.
pub fn targetDims(config: *const model.ModelConfig, layer_idx: u32, target: Target) Error![2]usize {
    if (layer_idx >= config.num_hidden_layers) return error.LoraLayerOutOfRange;
    const is_linear = config.isLinearLayer(layer_idx);
    if (target.isGdn() and !is_linear) return error.LoraUnsupportedTarget;
    if (target.isFullAttn() and is_linear) return error.LoraUnsupportedTarget;
    const is_dense_mlp = config.num_experts == 0 or layer_idx < config.first_k_dense_replace;
    if (target == .moe_gate and is_dense_mlp) return error.LoraUnsupportedTarget;
    if ((target == .shared_expert_gate or target == .shared_gate or target == .shared_up or target == .shared_down) and
        (is_dense_mlp or config.shared_expert_intermediate_size == 0))
    {
        return error.LoraUnsupportedTarget;
    }

    const d: usize = config.hidden_size;
    if (d == 0) return error.LoraBadShape;
    const hk_dk = std.math.mul(usize, config.linear_num_key_heads, config.linear_key_head_dim) catch return error.LoraBadShape;
    const two_hk_dk = std.math.mul(usize, 2, hk_dk) catch return error.LoraBadShape;
    const v_dim = std.math.mul(usize, config.linear_num_value_heads, config.linear_value_head_dim) catch return error.LoraBadShape;
    const qkv_dim = std.math.add(usize, two_hk_dk, v_dim) catch return error.LoraBadShape;
    const q_dim = std.math.mul(usize, config.num_attention_heads, config.head_dim) catch return error.LoraBadShape;
    const q_proj_out = if (config.attn_output_gate)
        (std.math.mul(usize, 2, q_dim) catch return error.LoraBadShape)
    else
        q_dim;
    const kv_dim = std.math.mul(usize, config.num_key_value_heads, config.head_dim) catch return error.LoraBadShape;
    const hv: usize = config.linear_num_value_heads;
    const ne: usize = config.num_experts;
    const sh: usize = config.shared_expert_intermediate_size;

    const dims: [2]usize = switch (target) {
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
        .shared_expert_gate => .{ d, 1 },
        .shared_gate => .{ d, sh },
        .shared_up => .{ d, sh },
        .shared_down => .{ sh, d },
    };
    if (dims[0] == 0 or dims[1] == 0) return error.LoraBadShape;
    return dims;
}

pub const ProbeSummary = struct {
    rank: u32,
    scale: f32,
    w_dtype: WeightDtype,
    round: RoundMode,
    sha256: [32]u8,
    digest: u64,
    resident_bytes: u64,
    layer_count: u32,
    pair_count: u32,
};

pub const CpuLoraPair = struct {
    in_dim: u32 = 0,
    out_dim: u32 = 0,
    rank: u32 = 0,
    /// Pre-transposed `[rank, in_dim]` in `w_dtype == .float32`.
    a_t_f32: []f32 = &.{},
    /// `[rank, out_dim]` in `w_dtype == .float32`.
    b_f32: []f32 = &.{},
    /// Pre-transposed `[rank, in_dim]` in `w_dtype == .bfloat16 | .float16`.
    a_t_u16: []u16 = &.{},
    /// `[rank, out_dim]` in `w_dtype == .bfloat16 | .float16`.
    b_u16: []u16 = &.{},

    pub fn present(self: CpuLoraPair) bool {
        return self.rank > 0;
    }

    pub fn residentBytes(self: CpuLoraPair) u64 {
        return (@as(u64, self.a_t_f32.len) + self.b_f32.len) * @sizeOf(f32) +
            (@as(u64, self.a_t_u16.len) + self.b_u16.len) * @sizeOf(u16);
    }

    pub fn deinit(self: *CpuLoraPair, gpa: std.mem.Allocator) void {
        if (self.a_t_f32.len > 0) gpa.free(self.a_t_f32);
        if (self.b_f32.len > 0) gpa.free(self.b_f32);
        if (self.a_t_u16.len > 0) gpa.free(self.a_t_u16);
        if (self.b_u16.len > 0) gpa.free(self.b_u16);
        self.* = .{};
    }
};

pub const CpuLayerLoras = struct {
    targets: [Target.count]CpuLoraPair = @splat(.{}),

    pub fn get(self: *const CpuLayerLoras, t: Target) ?*const CpuLoraPair {
        const p = &self.targets[@backingInt(t)];
        return if (p.present()) p else null;
    }

    pub fn hasAny(self: *const CpuLayerLoras) bool {
        for (self.targets) |p| {
            if (p.present()) return true;
        }
        return false;
    }

    pub fn residentBytes(self: *const CpuLayerLoras) u64 {
        var total: u64 = 0;
        for (self.targets) |p| total += p.residentBytes();
        return total;
    }

    pub fn deinit(self: *CpuLayerLoras, gpa: std.mem.Allocator) void {
        for (&self.targets) |*p| p.deinit(gpa);
    }
};

pub const CpuLoraAdapter = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    scale: f32,
    w_dtype: WeightDtype,
    round: RoundMode,
    sha256: [32]u8,
    digest: u64,
    resident_bytes: u64,
    active_layers: u32,
    active_pairs: u32,
    layers: []CpuLayerLoras = &.{},

    pub fn deinit(self: *CpuLoraAdapter) void {
        for (self.layers) |*l| l.deinit(self.gpa);
        if (self.layers.len > 0) self.gpa.free(self.layers);
        self.* = undefined;
    }
};

/// Deterministic non-zero content digest shared identically between `probeHeader` and `loadCpu`.
pub fn computeLoraDigest(
    fmt_str: []const u8,
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
    round: RoundMode,
    sha256: *const [32]u8,
    header_json: []const u8,
) u64 {
    var h = std.hash.Wyhash.init(0x5157_454E_345F_4C52);
    h.update(fmt_str);
    h.update(&.{0});
    h.update(std.mem.asBytes(&rank));
    const canon_scale: f32 = if (scale_f32 == 0.0) 0.0 else scale_f32;
    const scale_bits: u32 = @bitCast(canon_scale);
    h.update(std.mem.asBytes(&scale_bits));
    h.update(&.{ w_dtype.tag(), round.roundTag() });
    h.update(sha256);
    var hdr_len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_le, header_json.len, .little);
    h.update(&hdr_len_le);
    h.update(header_json);
    return h.final() | 1;
}

pub fn bf16ToF32(bits: u16) f32 {
    const out: u32 = @as(u32, bits) << 16;
    return @bitCast(out);
}

pub fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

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

const ManifestParsed = struct {
    fmt_tag: enum { layerstream, sushi, hf_peft, mlx_lm },
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
    has_explicit_w_dtype: bool = false,
    round: RoundMode,
    sha256: ?[32]u8 = null,
    has_adapter_layers: bool = false,
    adapter_layers: []u32 = &.{},
    has_targets: bool = false,
    targets_mask: u16 = 0,

    fn fmtStr(self: ManifestParsed) []const u8 {
        return switch (self.fmt_tag) {
            .layerstream => format_layerstream,
            .sushi => format_sushi,
            .hf_peft => "hf-peft-lora-v1",
            .mlx_lm => "mlx-lm-lora-v1",
        };
    }

    fn deinit(self: *ManifestParsed, gpa: std.mem.Allocator) void {
        if (self.adapter_layers.len > 0) gpa.free(self.adapter_layers);
        self.* = undefined;
    }
};

fn openNoFollowRegularFile(io: std.Io, dir: std.Io.Dir, filename: []const u8) Error!std.Io.File {
    const st = dir.statFile(io, filename, .{ .follow_symlinks = false }) catch |err| return switch (err) {
        error.FileNotFound => error.FileNotFound,
        else => error.LoraHeaderMalformed,
    };
    if (st.kind != .file) return error.LoraHeaderMalformed;
    const f = dir.openFile(io, filename, .{ .follow_symlinks = false }) catch |err| return switch (err) {
        error.FileNotFound => error.FileNotFound,
        else => error.LoraHeaderMalformed,
    };
    errdefer f.close(io);
    const fst = f.stat(io) catch return error.LoraHeaderMalformed;
    if (fst.kind != .file) return error.LoraHeaderMalformed;
    return f;
}

fn readNoFollowFileAlloc(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, max_bytes: usize) Error![]u8 {
    const f = try openNoFollowRegularFile(io, dir, filename);
    defer f.close(io);
    const st = f.stat(io) catch return error.LoraHeaderMalformed;
    if (st.size > max_bytes) return error.LoraHeaderMalformed;
    const len: usize = @intCast(st.size);
    const buf = try gpa.alloc(u8, len);
    errdefer gpa.free(buf);
    if ((f.readPositionalAll(io, buf, 0) catch return error.LoraHeaderMalformed) != len) {
        return error.LoraHeaderMalformed;
    }
    return buf;
}

fn parseManifestJson(gpa: std.mem.Allocator, raw: []const u8) Error!ManifestParsed {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraHeaderMalformed,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.LoraHeaderMalformed;
    const o = parsed.value.object;

    if (o.contains("loop")) return error.LoopManifestInLoraFlag;

    var fmt_tag: @FieldType(ManifestParsed, "fmt_tag") = .layerstream;
    if (o.get("format")) |fmt_v| {
        if (fmt_v != .string) return error.LoraUnsupportedFormat;
        if (std.mem.eql(u8, fmt_v.string, format_layerstream)) {
            fmt_tag = .layerstream;
        } else if (std.mem.eql(u8, fmt_v.string, format_sushi)) {
            fmt_tag = .sushi;
        } else {
            return error.LoraUnsupportedFormat;
        }
    } else if (o.get("peft_type")) |pt_v| {
        if (pt_v != .string or !std.ascii.eqlIgnoreCase(pt_v.string, "LORA")) return error.LoraUnsupportedFormat;
        fmt_tag = .hf_peft;
    } else if (o.get("lora_parameters") != null or o.get("fine_tune_type") != null) {
        if (o.get("fine_tune_type")) |ft_v| {
            if (ft_v != .string or !std.ascii.eqlIgnoreCase(ft_v.string, "lora")) return error.LoraUnsupportedFormat;
        }
        fmt_tag = .mlx_lm;
    } else {
        return error.LoraUnsupportedFormat;
    }

    if (o.get("sushi_compatible")) |sc_v| {
        if (sc_v != .bool) return error.LoraHeaderMalformed;
        if (!sc_v.bool) return error.LoraUnsupportedTarget;
    }
    if (o.get("unsupported_sushi_targets")) |ust_v| {
        if (ust_v != .array) return error.LoraHeaderMalformed;
        for (ust_v.array.items) |it| {
            if (it != .string) return error.LoraHeaderMalformed;
        }
        if (ust_v.array.items.len > 0) return error.LoraUnsupportedTarget;
    }

    // Reject PEFT options that alter LoRA math or add unsupported modules.
    if (o.get("use_dora")) |v| {
        if (v != .bool and v != .null) return error.LoraHeaderMalformed;
        if (v == .bool and v.bool) return error.LoraUnsupportedFormat;
    }
    if (o.get("fan_in_fan_out")) |v| {
        if (v != .bool and v != .null) return error.LoraHeaderMalformed;
        if (v == .bool and v.bool) return error.LoraUnsupportedFormat;
    }
    if (o.get("bias")) |v| {
        if (v != .string and v != .null) return error.LoraHeaderMalformed;
        if (v == .string and !std.ascii.eqlIgnoreCase(v.string, "none")) return error.LoraUnsupportedFormat;
    }
    if (o.get("alpha_pattern")) |v| {
        if (v != .object and v != .null) return error.LoraHeaderMalformed;
        if (v == .object and v.object.count() > 0) return error.LoraUnsupportedFormat;
    }
    if (o.get("rank_pattern")) |v| {
        if (v != .object and v != .null) return error.LoraHeaderMalformed;
        if (v == .object and v.object.count() > 0) return error.LoraUnsupportedFormat;
    }
    if (o.get("modules_to_save")) |v| {
        if (v != .array and v != .null) return error.LoraHeaderMalformed;
        if (v == .array and v.array.items.len > 0) return error.LoraUnsupportedTarget;
    }
    var use_rslora = false;
    if (o.get("use_rslora")) |v| {
        if (v != .bool and v != .null) return error.LoraHeaderMalformed;
        if (v == .bool) use_rslora = v.bool;
    }

    const params_obj: std.json.ObjectMap = if (o.get("lora_parameters")) |lp| blk: {
        if (lp != .object) return error.LoraHeaderMalformed;
        break :blk lp.object;
    } else o;

    const rank_v = params_obj.get("rank") orelse o.get("rank") orelse o.get("r") orelse return error.LoraInvalidRank;
    const rank = bundle.jsonU32(rank_v) orelse return error.LoraInvalidRank;
    if (rank < 1 or rank > max_rank) return error.LoraInvalidRank;

    var scale_opt: ?f64 = null;
    if (params_obj.get("scale") orelse o.get("scale")) |sv| {
        if (sv != .null) {
            const sf = bundle.jsonF64(sv) orelse return error.LoraInvalidScale;
            if (!std.math.isFinite(sf) or sf < 0.0) return error.LoraInvalidScale;
            scale_opt = sf;
        }
    }
    var alpha_opt: ?f64 = null;
    if (params_obj.get("alpha") orelse o.get("alpha") orelse o.get("lora_alpha")) |av| {
        if (av != .null) {
            const af = bundle.jsonF64(av) orelse return error.LoraInvalidScale;
            if (!std.math.isFinite(af) or af < 0.0) return error.LoraInvalidScale;
            alpha_opt = af;
        }
    }
    if (scale_opt == null and alpha_opt == null) return error.LoraInvalidScale;
    const rank_denom: f64 = if (use_rslora) @sqrt(@as(f64, @floatFromInt(rank))) else @as(f64, @floatFromInt(rank));
    const scale_f64: f64 = blk_sc: {
        if (scale_opt != null and alpha_opt != null) {
            const sc = scale_opt.?;
            const al = alpha_opt.?;
            if ((sc == 0.0) != (al == 0.0)) return error.LoraScaleMismatch;
            const expected = al / rank_denom;
            if (@abs(sc - expected) > 1e-5 * @max(1.0, @abs(sc))) return error.LoraScaleMismatch;
            break :blk_sc sc;
        }
        if (scale_opt) |sc| break :blk_sc sc;
        break :blk_sc alpha_opt.? / rank_denom;
    };
    const scale_f32: f32 = @floatCast(scale_f64);
    if (!std.math.isFinite(scale_f32) or scale_f32 < 0.0) return error.LoraInvalidScale;

    var round: RoundMode = .sushi;
    if (o.get("lora_round") orelse o.get("round")) |rv| {
        if (rv != .string) return error.LoraInvalidRound;
        round = RoundMode.fromManifestStr(rv.string) orelse return error.LoraInvalidRound;
    }

    var w_dtype: WeightDtype = .float32;
    var has_explicit_w_dtype = false;
    if (o.get("weight_dtype") orelse o.get("dtype")) |wv| {
        if (wv != .string) return error.LoraUnsupportedDtype;
        w_dtype = WeightDtype.fromManifestStr(wv.string) orelse return error.LoraUnsupportedDtype;
        has_explicit_w_dtype = true;
    }

    var sha256_opt: ?[32]u8 = null;
    if (o.contains("adapter_sha256")) {
        sha256_opt = bundle.jsonHex32(o, "adapter_sha256") orelse return error.LoraHeaderMalformed;
    } else if (o.contains("sha256")) {
        sha256_opt = bundle.jsonHex32(o, "sha256") orelse return error.LoraHeaderMalformed;
    } else if (fmt_tag == .layerstream or fmt_tag == .sushi) {
        return error.LoraHeaderMalformed;
    }

    var has_adapter_layers = false;
    var adapter_layers: []u32 = &.{};
    errdefer if (adapter_layers.len > 0) gpa.free(adapter_layers);
    if (o.get("adapter_layers")) |alv| {
        if (alv != .array) return error.LoraHeaderMalformed;
        has_adapter_layers = true;
        adapter_layers = try gpa.alloc(u32, alv.array.items.len);
        for (alv.array.items, 0..) |item, i| {
            adapter_layers[i] = bundle.jsonU32(item) orelse return error.LoraHeaderMalformed;
        }
        std.mem.sortUnstable(u32, adapter_layers, {}, std.sort.asc(u32));
        if (adapter_layers.len > 1) {
            for (1..adapter_layers.len) |i| {
                if (adapter_layers[i] == adapter_layers[i - 1]) return error.LoraManifestMismatch;
            }
        }
    }

    var has_targets = false;
    var targets_mask: u16 = 0;
    if (o.get("targets")) |tv| {
        if (tv != .array) return error.LoraHeaderMalformed;
        has_targets = true;
        for (tv.array.items) |item| {
            if (item != .string) return error.LoraHeaderMalformed;
            const tgt = Target.parseSuffix(item.string) orelse return error.LoraUnsupportedTarget;
            const bit: u16 = @as(u16, 1) << @intCast(@backingInt(tgt));
            if ((targets_mask & bit) != 0) return error.LoraManifestMismatch;
            targets_mask |= bit;
        }
    }

    return .{
        .fmt_tag = fmt_tag,
        .rank = rank,
        .scale_f32 = if (scale_f32 == 0.0) 0.0 else scale_f32,
        .w_dtype = w_dtype,
        .has_explicit_w_dtype = has_explicit_w_dtype,
        .round = round,
        .sha256 = sha256_opt,
        .has_adapter_layers = has_adapter_layers,
        .adapter_layers = adapter_layers,
        .has_targets = has_targets,
        .targets_mask = targets_mask,
    };
}

fn openQwen4WeightsFile(io: std.Io, dir: std.Io.Dir, fmt_tag: @FieldType(ManifestParsed, "fmt_tag")) Error!std.Io.File {
    const candidates: []const []const u8 = switch (fmt_tag) {
        .hf_peft => &.{ "adapter_model.safetensors", "adapter.safetensors", "adapters.safetensors" },
        .mlx_lm => &.{ "adapters.safetensors", "adapter.safetensors" },
        .layerstream, .sushi => &.{weights_filename},
    };
    for (candidates) |cand| {
        if (openNoFollowRegularFile(io, dir, cand)) |f| return f else |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        }
    }
    return error.FileNotFound;
}

fn streamSha256File(io: std.Io, file: std.Io.File) Error![32]u8 {
    const st = file.stat(io) catch return error.LoraHeaderMalformed;
    if (st.size > max_payload_bytes + max_header_bytes + 8) return error.LoraHeaderMalformed;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var chunk: [64 * 1024]u8 = undefined;
    var off: u64 = 0;
    while (off < st.size) {
        const want: usize = @intCast(@min(@as(u64, chunk.len), st.size - off));
        const got = file.readPositionalAll(io, chunk[0..want], off) catch return error.LoraHeaderMalformed;
        if (got != want) return error.LoraHeaderMalformed;
        hasher.update(chunk[0..got]);
        off += got;
    }
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}

fn resolveManifestWeightDtype(manifest: *ManifestParsed, hdr: *const bundle.SafetensorsHeader) void {
    if (manifest.has_explicit_w_dtype) return;
    var saw_any = false;
    var all_bf16 = true;
    var all_f16 = true;
    var it = hdr.object().iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return;
        const dt_v = kv.value_ptr.*.object.get("dtype") orelse return;
        if (dt_v != .string) return;
        saw_any = true;
        if (!std.mem.eql(u8, dt_v.string, "BF16")) all_bf16 = false;
        if (!std.mem.eql(u8, dt_v.string, "F16")) all_f16 = false;
    }
    if (saw_any) {
        if (all_bf16) manifest.w_dtype = .bfloat16 else if (all_f16) manifest.w_dtype = .float16;
    }
}

const KeyPrefix = enum {
    blocks,
    layers,
    model_layers,
    model_language_model_layers,
    language_model_model_layers,
    peft_model_layers,
    peft_layers,
    peft_model_language_model_layers,
    peft_language_model_model_layers,
};
const FactorKind = enum { lora_a, lora_b };

const ParsedKey = struct {
    prefix: KeyPrefix,
    layer_idx: u32,
    target: Target,
    factor: FactorKind,
    peft_transposed: bool = false,
};

fn parseStrictLayerIdx(s: []const u8) ?u32 {
    if (s.len == 0) return null;
    if (s.len > 1 and s[0] == '0') return null;
    for (s) |ch| {
        if (ch < '0' or ch > '9') return null;
    }
    return std.fmt.parseInt(u32, s, 10) catch null;
}

fn parseTensorKey(key: []const u8) Error!ParsedKey {
    var prefix: KeyPrefix = .blocks;
    var rest: []const u8 = undefined;
    if (std.mem.startsWith(u8, key, "blocks.")) {
        prefix = .blocks;
        rest = key["blocks.".len..];
    } else if (std.mem.startsWith(u8, key, "layers.")) {
        prefix = .layers;
        rest = key["layers.".len..];
    } else if (std.mem.startsWith(u8, key, "model.layers.")) {
        prefix = .model_layers;
        rest = key["model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "model.language_model.layers.")) {
        prefix = .model_language_model_layers;
        rest = key["model.language_model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "language_model.model.layers.")) {
        prefix = .language_model_model_layers;
        rest = key["language_model.model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "base_model.model.model.language_model.layers.")) {
        prefix = .peft_model_language_model_layers;
        rest = key["base_model.model.model.language_model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "base_model.model.model.layers.")) {
        prefix = .peft_model_layers;
        rest = key["base_model.model.model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "base_model.model.layers.")) {
        prefix = .peft_layers;
        rest = key["base_model.model.layers.".len..];
    } else if (std.mem.startsWith(u8, key, "base_model.model.language_model.model.layers.")) {
        prefix = .peft_language_model_model_layers;
        rest = key["base_model.model.language_model.model.layers.".len..];
    } else {
        return error.LoraUnsupportedTarget;
    }

    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return error.LoraUnsupportedTarget;
    const layer_str = rest[0..dot];
    const layer_idx = parseStrictLayerIdx(layer_str) orelse return error.LoraUnsupportedTarget;
    const after_layer = rest[dot + 1 ..];

    var factor: FactorKind = .lora_a;
    var peft_transposed = false;
    var mpath: []const u8 = undefined;
    if (std.mem.endsWith(u8, after_layer, ".lora_a")) {
        factor = .lora_a;
        mpath = after_layer[0 .. after_layer.len - ".lora_a".len];
    } else if (std.mem.endsWith(u8, after_layer, ".lora_b")) {
        factor = .lora_b;
        mpath = after_layer[0 .. after_layer.len - ".lora_b".len];
    } else if (std.mem.endsWith(u8, after_layer, ".lora_A.weight")) {
        factor = .lora_a;
        peft_transposed = true;
        mpath = after_layer[0 .. after_layer.len - ".lora_A.weight".len];
    } else if (std.mem.endsWith(u8, after_layer, ".lora_B.weight")) {
        factor = .lora_b;
        peft_transposed = true;
        mpath = after_layer[0 .. after_layer.len - ".lora_B.weight".len];
    } else if (std.mem.endsWith(u8, after_layer, ".lora_A.default.weight")) {
        factor = .lora_a;
        peft_transposed = true;
        mpath = after_layer[0 .. after_layer.len - ".lora_A.default.weight".len];
    } else if (std.mem.endsWith(u8, after_layer, ".lora_B.default.weight")) {
        factor = .lora_b;
        peft_transposed = true;
        mpath = after_layer[0 .. after_layer.len - ".lora_B.default.weight".len];
    } else {
        return error.LoraUnsupportedTarget;
    }

    const target = Target.parseSuffix(mpath) orelse return error.LoraUnsupportedTarget;
    return .{
        .prefix = prefix,
        .layer_idx = layer_idx,
        .target = target,
        .factor = factor,
        .peft_transposed = peft_transposed,
    };
}

const FactorSpan = struct {
    present: bool = false,
    transposed: bool = false,
    dtype: SourceDtype = .f32,
    start: usize = 0,
    end: usize = 0,
};

const PairSpan = struct {
    in_dim: usize = 0,
    out_dim: usize = 0,
    a: FactorSpan = .{},
    b: FactorSpan = .{},
};

const LayerSpans = struct {
    pairs: [Target.count]PairSpan = @splat(.{}),
};

const SpanInterval = struct {
    start: u64,
    end: u64,

    fn lessThan(_: void, lhs: SpanInterval, rhs: SpanInterval) bool {
        return lhs.start < rhs.start;
    }
};

const ValidatedHeader = struct {
    layer_spans: []LayerSpans,
    resident_bytes_upper: u64,
    layer_count: u32,
    pair_count: u32,

    fn deinit(self: *ValidatedHeader, gpa: std.mem.Allocator) void {
        if (self.layer_spans.len > 0) gpa.free(self.layer_spans);
        self.* = undefined;
    }
};

fn validateSafetensorsHeader(
    gpa: std.mem.Allocator,
    config: *const model.ModelConfig,
    manifest: *const ManifestParsed,
    hdr: *const bundle.SafetensorsHeader,
) Error!ValidatedHeader {
    if (config.num_hidden_layers == 0) return error.LoraLayerOutOfRange;
    if (hdr.data_len > max_payload_bytes) return error.LoraHeaderMalformed;

    const layer_spans = try gpa.alloc(LayerSpans, config.num_hidden_layers);
    errdefer gpa.free(layer_spans);
    @memset(layer_spans, .{});

    const obj = hdr.object();
    const tensor_total = hdr.tensorCount();
    if (tensor_total == 0) return error.LoraEmptyAdapter;

    var intervals = try gpa.alloc(SpanInterval, tensor_total);
    defer gpa.free(intervals);
    var interval_idx: usize = 0;

    var seen_prefix: ?KeyPrefix = null;
    var seen_targets_mask: u16 = 0;

    var it = obj.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) {
            if (kv.value_ptr.* != .object) return error.LoraHeaderMalformed;
            continue;
        }
        const pk = try parseTensorKey(key);
        if (seen_prefix) |sp| {
            if (sp != pk.prefix) return error.LoraDuplicateTensor;
        } else {
            seen_prefix = pk.prefix;
        }

        const dims = try targetDims(config, pk.layer_idx, pk.target);
        const tv = kv.value_ptr.*;
        if (tv != .object) return error.LoraHeaderMalformed;
        const to = tv.object;

        const dt_v = to.get("dtype") orelse return error.LoraHeaderMalformed;
        if (dt_v != .string) return error.LoraHeaderMalformed;
        const src_dt = SourceDtype.fromSafetensorsStr(dt_v.string) orelse return error.LoraUnsupportedDtype;

        const sh_v = to.get("shape") orelse return error.LoraHeaderMalformed;
        if (sh_v != .array) return error.LoraHeaderMalformed;
        if (sh_v.array.items.len != 2) return error.LoraBadShape;
        if (sh_v.array.items[0] != .integer or sh_v.array.items[1] != .integer) return error.LoraHeaderMalformed;
        if (sh_v.array.items[0].integer <= 0 or sh_v.array.items[1].integer <= 0) return error.LoraBadShape;
        const d0 = std.math.cast(usize, sh_v.array.items[0].integer) orelse return error.LoraBadShape;
        const d1 = std.math.cast(usize, sh_v.array.items[1].integer) orelse return error.LoraBadShape;

        const want_d0: usize = switch (pk.factor) {
            .lora_a => if (pk.peft_transposed) manifest.rank else dims[0],
            .lora_b => if (pk.peft_transposed) dims[1] else manifest.rank,
        };
        const want_d1: usize = switch (pk.factor) {
            .lora_a => if (pk.peft_transposed) dims[0] else manifest.rank,
            .lora_b => if (pk.peft_transposed) manifest.rank else dims[1],
        };
        if (d0 != want_d0 or d1 != want_d1) return error.LoraBadShape;

        const off_v = to.get("data_offsets") orelse return error.LoraHeaderMalformed;
        if (off_v != .array or off_v.array.items.len != 2) return error.LoraHeaderMalformed;
        if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.LoraHeaderMalformed;
        if (off_v.array.items[0].integer < 0 or off_v.array.items[1].integer < 0) return error.LoraHeaderMalformed;
        const start_u64 = std.math.cast(u64, off_v.array.items[0].integer) orelse return error.LoraHeaderMalformed;
        const end_u64 = std.math.cast(u64, off_v.array.items[1].integer) orelse return error.LoraHeaderMalformed;
        if (start_u64 > end_u64 or end_u64 > hdr.data_len) return error.LoraHeaderMalformed;

        const elems = std.math.mul(usize, d0, d1) catch return error.LoraBadShape;
        const expected_bytes = std.math.mul(usize, elems, src_dt.elemBytes()) catch return error.LoraBadShape;
        if (end_u64 - start_u64 != expected_bytes) return error.LoraHeaderMalformed;

        intervals[interval_idx] = .{ .start = start_u64, .end = end_u64 };
        interval_idx += 1;

        const pair_ptr = &layer_spans[pk.layer_idx].pairs[@backingInt(pk.target)];
        pair_ptr.in_dim = dims[0];
        pair_ptr.out_dim = dims[1];
        const f_ptr: *FactorSpan = switch (pk.factor) {
            .lora_a => &pair_ptr.a,
            .lora_b => &pair_ptr.b,
        };
        if (f_ptr.present) return error.LoraDuplicateTensor;
        f_ptr.* = .{
            .present = true,
            .transposed = pk.peft_transposed,
            .dtype = src_dt,
            .start = @intCast(start_u64),
            .end = @intCast(end_u64),
        };
        seen_targets_mask |= @as(u16, 1) << @intCast(@backingInt(pk.target));
    }

    if (interval_idx == 0) return error.LoraEmptyAdapter;
    std.mem.sortUnstable(SpanInterval, intervals[0..interval_idx], {}, SpanInterval.lessThan);
    if (intervals[0].start != 0) return error.LoraHeaderMalformed;
    for (1..interval_idx) |i| {
        if (intervals[i].start < intervals[i - 1].end) return error.LoraHeaderMalformed;
    }
    if (intervals[interval_idx - 1].end > hdr.data_len) return error.LoraHeaderMalformed;

    var found_layers = std.ArrayList(u32).empty;
    defer found_layers.deinit(gpa);

    var pair_count: u32 = 0;
    var resident_bytes_upper: u64 = 0;
    const elem_b = manifest.w_dtype.elemBytes();
    const r_u64: u64 = manifest.rank;

    for (layer_spans, 0..) |*ls, li| {
        var layer_has_pair = false;
        for (ls.pairs) |ps| {
            if (ps.a.present != ps.b.present) return error.LoraUnpairedFactor;
            if (!ps.a.present) continue;
            layer_has_pair = true;
            pair_count += 1;
            if (manifest.scale_f32 != 0.0) {
                const pair_elems = (@as(u64, ps.in_dim) + @as(u64, ps.out_dim)) * r_u64;
                resident_bytes_upper +|= pair_elems * elem_b;
            }
        }
        if (layer_has_pair) {
            try found_layers.append(gpa, @intCast(li));
        }
    }
    if (pair_count == 0) return error.LoraEmptyAdapter;

    if (manifest.has_adapter_layers) {
        if (!std.mem.eql(u32, manifest.adapter_layers, found_layers.items)) {
            return error.LoraManifestMismatch;
        }
    }
    if (manifest.has_targets) {
        if (manifest.targets_mask != seen_targets_mask) {
            return error.LoraManifestMismatch;
        }
    }

    return .{
        .layer_spans = layer_spans,
        .resident_bytes_upper = resident_bytes_upper,
        .layer_count = @intCast(found_layers.items.len),
        .pair_count = pair_count,
    };
}

/// Fast header-only validation and resident-bytes/digest probe (`< 1 ms`, reads only `adapter_config.json`
/// and `adapter.safetensors` JSON header without reading the tensor payload).
pub fn probeHeader(
    gpa: std.mem.Allocator,
    io: std.Io,
    config: *const model.ModelConfig,
    dir_path: []const u8,
) Error!ProbeSummary {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.FileNotFound;
    defer dir.close(io);

    const raw_json = try readNoFollowFileAlloc(gpa, io, dir, manifest_filename, max_json_bytes);
    defer gpa.free(raw_json);
    var manifest = try parseManifestJson(gpa, raw_json);
    defer manifest.deinit(gpa);

    const sf_file = try openQwen4WeightsFile(io, dir, manifest.fmt_tag);
    defer sf_file.close(io);
    var hdr = bundle.readSafetensorsHeaderFromOpenFile(gpa, io, sf_file, max_header_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.FileNotFound,
        error.Malformed => error.LoraHeaderMalformed,
    };
    defer hdr.deinit();

    resolveManifestWeightDtype(&manifest, &hdr);
    var vh = try validateSafetensorsHeader(gpa, config, &manifest, &hdr);
    defer vh.deinit(gpa);

    const sha256: [32]u8 = if (manifest.sha256) |s| s else try streamSha256File(io, sf_file);
    const digest = computeLoraDigest(
        manifest.fmtStr(),
        manifest.rank,
        manifest.scale_f32,
        manifest.w_dtype,
        manifest.round,
        &sha256,
        hdr.headerBytes(),
    );

    return .{
        .rank = manifest.rank,
        .scale = manifest.scale_f32,
        .w_dtype = manifest.w_dtype,
        .round = manifest.round,
        .sha256 = sha256,
        .digest = digest,
        .resident_bytes = vh.resident_bytes_upper,
        .layer_count = vh.layer_count,
        .pair_count = vh.pair_count,
    };
}

fn decodeScalarF32(src_dt: SourceDtype, raw: []const u8, idx: usize) Error!f32 {
    const v: f32 = switch (src_dt) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
        .bf16 => bf16ToF32(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)),
        .f16 => f16ToF32(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)),
    };
    if (!std.math.isFinite(v)) return error.LoraNonFiniteWeight;
    return v;
}

fn convertF32ToWord(w_dtype: WeightDtype, val: f32) Error!u16 {
    return switch (w_dtype) {
        .bfloat16 => blk: {
            const w = f32ToBf16(val);
            if ((w & 0x7F80) == 0x7F80) return error.LoraNonFiniteWeight;
            break :blk w;
        },
        .float16 => blk: {
            const h: f16 = @floatCast(val);
            const w: u16 = @bitCast(h);
            if ((w & 0x7C00) == 0x7C00) return error.LoraNonFiniteWeight;
            break :blk w;
        },
        .float32 => unreachable,
    };
}

/// Full CPU load of `<dir_path>/adapter_config.json` + `adapter.safetensors`:
/// - Streaming SHA-256 verification of the entire `adapter.safetensors` file vs `adapter_sha256`.
/// - Source + target finiteness checks on every element of `lora_a` and `lora_b`.
/// - Zero-`B` / `scale == 0.0` per-pair elision.
/// - Pre-transposes `lora_a [in_dim, rank] -> a_t [rank, in_dim]` and keeps unscaled `b [rank, out_dim]`.
pub fn loadCpu(
    gpa: std.mem.Allocator,
    io: std.Io,
    config: *const model.ModelConfig,
    dir_path: []const u8,
) Error!CpuLoraAdapter {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.FileNotFound;
    defer dir.close(io);

    const raw_json = try readNoFollowFileAlloc(gpa, io, dir, manifest_filename, max_json_bytes);
    defer gpa.free(raw_json);
    var manifest = try parseManifestJson(gpa, raw_json);
    defer manifest.deinit(gpa);

    const sf_file = try openQwen4WeightsFile(io, dir, manifest.fmt_tag);
    defer sf_file.close(io);
    var hdr = bundle.readSafetensorsHeaderFromOpenFile(gpa, io, sf_file, max_header_bytes) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Missing => error.FileNotFound,
        error.Malformed => error.LoraHeaderMalformed,
    };
    defer hdr.deinit();

    resolveManifestWeightDtype(&manifest, &hdr);
    var vh = try validateSafetensorsHeader(gpa, config, &manifest, &hdr);
    defer vh.deinit(gpa);

    const payload_len: usize = std.math.cast(usize, hdr.data_len) orelse return error.LoraHeaderMalformed;
    const payload = try gpa.alloc(u8, payload_len);
    defer gpa.free(payload);
    if ((sf_file.readPositionalAll(io, payload, hdr.data_start) catch return error.LoraHeaderMalformed) != payload_len) {
        return error.LoraHeaderMalformed;
    }

    var got_sha: [32]u8 = undefined;
    {
        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        var len_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_le, hdr.headerBytes().len, .little);
        sha.update(&len_le);
        sha.update(hdr.headerBytes());
        sha.update(payload);
        sha.final(&got_sha);
        if (manifest.sha256) |expected_sha| {
            if (!std.mem.eql(u8, &got_sha, &expected_sha)) {
                return error.LoraChecksumMismatch;
            }
        }
    }

    const digest = computeLoraDigest(
        manifest.fmtStr(),
        manifest.rank,
        manifest.scale_f32,
        manifest.w_dtype,
        manifest.round,
        &got_sha,
        hdr.headerBytes(),
    );

    const layers = try gpa.alloc(CpuLayerLoras, config.num_hidden_layers);
    @memset(layers, .{});
    var out: CpuLoraAdapter = .{
        .gpa = gpa,
        .rank = manifest.rank,
        .scale = manifest.scale_f32,
        .w_dtype = manifest.w_dtype,
        .round = manifest.round,
        .sha256 = got_sha,
        .digest = digest,
        .resident_bytes = 0,
        .active_layers = 0,
        .active_pairs = 0,
        .layers = layers,
    };
    errdefer out.deinit();

    const rank: usize = manifest.rank;
    for (vh.layer_spans, 0..) |*ls, li| {
        var layer_active = false;
        for (ls.pairs, 0..) |ps, ti| {
            if (!ps.a.present) continue;
            const in_dim = ps.in_dim;
            const out_dim = ps.out_dim;
            const raw_a = payload[ps.a.start..ps.a.end];
            const raw_b = payload[ps.b.start..ps.b.end];
            const a_elems = in_dim * rank;
            const b_elems = rank * out_dim;

            switch (manifest.w_dtype) {
                .float32 => {
                    // Validate & convert B first so zero-B elision avoids keeping A_t allocated,
                    // while still verifying finiteness of EVERY scalar in both A and B.
                    for (0..a_elems) |idx| {
                        _ = try decodeScalarF32(ps.a.dtype, raw_a, idx);
                    }
                    var all_zero_b = manifest.scale_f32 == 0.0;
                    const b_buf = try gpa.alloc(f32, b_elems);
                    errdefer gpa.free(b_buf);
                    var any_nonzero = false;
                    for (0..rank) |r| {
                        for (0..out_dim) |co| {
                            const src_idx = if (ps.b.transposed) (co * rank + r) else (r * out_dim + co);
                            const v = try decodeScalarF32(ps.b.dtype, raw_b, src_idx);
                            b_buf[r * out_dim + co] = v;
                            if ((@as(u32, @bitCast(v)) & 0x7FFF_FFFF) != 0) any_nonzero = true;
                        }
                    }
                    if (!any_nonzero) all_zero_b = true;
                    if (all_zero_b) {
                        gpa.free(b_buf);
                        continue;
                    }
                    const a_t_buf = try gpa.alloc(f32, rank * in_dim);
                    errdefer gpa.free(a_t_buf);
                    for (0..rank) |r| {
                        for (0..in_dim) |k| {
                            const src_idx = if (ps.a.transposed) (r * in_dim + k) else (k * rank + r);
                            a_t_buf[r * in_dim + k] = try decodeScalarF32(ps.a.dtype, raw_a, src_idx);
                        }
                    }
                    out.layers[li].targets[ti] = .{
                        .in_dim = @intCast(in_dim),
                        .out_dim = @intCast(out_dim),
                        .rank = @intCast(rank),
                        .a_t_f32 = a_t_buf,
                        .b_f32 = b_buf,
                    };
                },
                .bfloat16, .float16 => {
                    for (0..a_elems) |idx| {
                        const v = try decodeScalarF32(ps.a.dtype, raw_a, idx);
                        _ = try convertF32ToWord(manifest.w_dtype, v);
                    }
                    var all_zero_b = manifest.scale_f32 == 0.0;
                    const b_buf = try gpa.alloc(u16, b_elems);
                    errdefer gpa.free(b_buf);
                    var any_nonzero = false;
                    for (0..rank) |r| {
                        for (0..out_dim) |co| {
                            const src_idx = if (ps.b.transposed) (co * rank + r) else (r * out_dim + co);
                            const v = try decodeScalarF32(ps.b.dtype, raw_b, src_idx);
                            const w = try convertF32ToWord(manifest.w_dtype, v);
                            b_buf[r * out_dim + co] = w;
                            if ((w & 0x7FFF) != 0) any_nonzero = true;
                        }
                    }
                    if (!any_nonzero) all_zero_b = true;
                    if (all_zero_b) {
                        gpa.free(b_buf);
                        continue;
                    }
                    const a_t_buf = try gpa.alloc(u16, rank * in_dim);
                    errdefer gpa.free(a_t_buf);
                    for (0..rank) |r| {
                        for (0..in_dim) |k| {
                            const src_idx = if (ps.a.transposed) (r * in_dim + k) else (k * rank + r);
                            const v = try decodeScalarF32(ps.a.dtype, raw_a, src_idx);
                            a_t_buf[r * in_dim + k] = try convertF32ToWord(manifest.w_dtype, v);
                        }
                    }
                    out.layers[li].targets[ti] = .{
                        .in_dim = @intCast(in_dim),
                        .out_dim = @intCast(out_dim),
                        .rank = @intCast(rank),
                        .a_t_u16 = a_t_buf,
                        .b_u16 = b_buf,
                    };
                },
            }

            out.resident_bytes += out.layers[li].targets[ti].residentBytes();
            out.active_pairs += 1;
            layer_active = true;
        }
        if (layer_active) out.active_layers += 1;
    }

    return out;
}

// ── Pure-CPU Host Unit Tests ─────────────────────────────────────────────

fn testQwen4Config() model.ModelConfig {
    return .{
        .model_type = "qwen4_moe",
        .num_hidden_layers = 4, // layers 0,1,2 GDN; layer 3 QSA
        .hidden_size = 64,
        .hc_count = 4,
        .full_attention_interval = 4,
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 16,
        .attn_output_gate = true,
        .linear_num_key_heads = 2,
        .linear_key_head_dim = 16,
        .linear_num_value_heads = 4,
        .linear_value_head_dim = 16,
        .num_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 32,
        .shared_expert_intermediate_size = 32,
    };
}

const TestTensorSpec = struct {
    name: []const u8,
    dtype: []const u8 = "F32",
    shape: [2]usize,
    fill_f32: f32,
    raw_override: ?[]const u8 = null,
};

fn writeTestSafetensors(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    specs: []const TestTensorSpec,
) ![32]u8 {
    var hdr_buf = std.ArrayList(u8).empty;
    defer hdr_buf.deinit(gpa);
    try hdr_buf.append(gpa, '{');
    var offset: usize = 0;
    for (specs, 0..) |sp, idx| {
        if (idx > 0) try hdr_buf.append(gpa, ',');
        const eb: usize = if (std.mem.eql(u8, sp.dtype, "F32")) 4 else 2;
        const nbytes = if (sp.raw_override) |ro| ro.len else sp.shape[0] * sp.shape[1] * eb;
        try hdr_buf.print(
            gpa,
            "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{ sp.name, sp.dtype, sp.shape[0], sp.shape[1], offset, offset + nbytes },
        );
        offset += nbytes;
    }
    try hdr_buf.append(gpa, '}');

    var file_bytes = std.ArrayList(u8).empty;
    defer file_bytes.deinit(gpa);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_buf.items.len, .little);
    try file_bytes.appendSlice(gpa, &len_le);
    try file_bytes.appendSlice(gpa, hdr_buf.items);

    for (specs) |sp| {
        if (sp.raw_override) |ro| {
            try file_bytes.appendSlice(gpa, ro);
            continue;
        }
        const elems = sp.shape[0] * sp.shape[1];
        if (std.mem.eql(u8, sp.dtype, "F32")) {
            for (0..elems) |i| {
                const v: f32 = if (sp.fill_f32 == 0.0) 0.0 else sp.fill_f32 + @as(f32, @floatFromInt(i % 7)) * 0.01;
                const bits: u32 = @bitCast(v);
                var b4: [4]u8 = undefined;
                std.mem.writeInt(u32, &b4, bits, .little);
                try file_bytes.appendSlice(gpa, &b4);
            }
        } else if (std.mem.eql(u8, sp.dtype, "BF16")) {
            for (0..elems) |_| {
                const w = f32ToBf16(sp.fill_f32);
                var b2: [2]u8 = undefined;
                std.mem.writeInt(u16, &b2, w, .little);
                try file_bytes.appendSlice(gpa, &b2);
            }
        }
    }

    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(file_bytes.items, &sha, .{});
    try dir.writeFile(io, .{ .sub_path = weights_filename, .data = file_bytes.items });
    return sha;
}

test "qwen4_lora: all 14 targets validate, digest matches between probeHeader and loadCpu, and zero-B elides" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    const cfg = testQwen4Config();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // Layer 0 (GDN: 5 targets + 5 MoE targets) and Layer 3 (QSA: 4 targets), rank = 4.
    // GDN dims: D=64, qkv_dim = 2*(2*16) + 4*16 = 128, v_dim = 64, hv = 4.
    // QSA dims: D=64, q_proj_out = 4*16*2 = 128, kv_dim = 2*16 = 32, q_dim = 64.
    // MoE dims: ne = 8, sh = 32.
    const specs = [_]TestTensorSpec{
        .{ .name = "blocks.0.linear_attn.in_proj_qkv.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.linear_attn.in_proj_qkv.lora_b", .shape = .{ 4, 128 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.linear_attn.in_proj_z.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.linear_attn.in_proj_z.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.0 }, // zero-B elided!
        .{ .name = "blocks.0.linear_attn.in_proj_a.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.linear_attn.in_proj_a.lora_b", .shape = .{ 4, 4 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.linear_attn.in_proj_b.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.linear_attn.in_proj_b.lora_b", .shape = .{ 4, 4 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.linear_attn.out_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.linear_attn.out_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.mlp.gate.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.gate.lora_b", .shape = .{ 4, 8 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.mlp.shared_expert_gate.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.shared_expert_gate.lora_b", .shape = .{ 4, 1 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.mlp.shared_expert.gate_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.shared_expert.gate_proj.lora_b", .shape = .{ 4, 32 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.mlp.shared_expert.up_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.shared_expert.up_proj.lora_b", .shape = .{ 4, 32 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_a", .shape = .{ 32, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.3.self_attn.q_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.3.self_attn.q_proj.lora_b", .shape = .{ 4, 128 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.3.self_attn.k_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.3.self_attn.k_proj.lora_b", .shape = .{ 4, 32 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.3.self_attn.v_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.3.self_attn.v_proj.lora_b", .shape = .{ 4, 32 }, .fill_f32 = 0.2 },
        .{ .name = "blocks.3.self_attn.o_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.3.self_attn.o_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.2 },
    };

    const sha = try writeTestSafetensors(gpa, io, tmp.dir, &specs);
    const sha_hex = std.fmt.bytesToHex(sha, .lower);
    const manifest = try std.fmt.allocPrint(
        gpa,
        \\{{
        \\  "format": "layerstream-sushi-wide1",
        \\  "rank": 4,
        \\  "alpha": 8.0,
        \\  "scale": 2.0,
        \\  "lora_round": "sushi",
        \\  "weight_dtype": "float32",
        \\  "adapter_sha256": "{s}",
        \\  "adapter_layers": [0, 3],
        \\  "sushi_compatible": true,
        \\  "unsupported_sushi_targets": []
        \\}}
    ,
        .{&sha_hex},
    );
    defer gpa.free(manifest);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = manifest });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const probe = try probeHeader(gpa, io, &cfg, dir_path);
    try t.expectEqual(@as(u32, 4), probe.rank);
    try t.expectEqual(@as(f32, 2.0), probe.scale);
    try t.expectEqual(WeightDtype.float32, probe.w_dtype);
    try t.expectEqual(RoundMode.sushi, probe.round);
    try t.expectEqual(@as(u32, 2), probe.layer_count);
    try t.expectEqual(@as(u32, 14), probe.pair_count);

    var cpu = try loadCpu(gpa, io, &cfg, dir_path);
    defer cpu.deinit();
    try t.expectEqual(probe.digest, cpu.digest);
    // 1 pair (`in_proj_z`) had zero `lora_b` and was elided -> 13 active pairs!
    try t.expectEqual(@as(u32, 13), cpu.active_pairs);
    try t.expect(cpu.layers[0].get(.gdn_z) == null);
    try t.expect(cpu.layers[0].get(.shared_expert_gate) != null);
    try t.expect(cpu.layers[3].get(.attn_q) != null);
    try t.expect(cpu.resident_bytes < probe.resident_bytes);
}

test "qwen4_lora: fail-closed refusals on loop manifest, unsupported target, bad shape, scale mismatch, checksum, non-finite, and symlink" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    const cfg = testQwen4Config();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const valid_specs = [_]TestTensorSpec{
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_a", .shape = .{ 32, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.2 },
    };
    const sha = try writeTestSafetensors(gpa, io, tmp.dir, &valid_specs);
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    // 1. Recurrent `"loop"` key rejected with `LoopManifestInLoraFlag`.
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"format\":\"layerstream-sushi-wide1\",\"loop\":{\"depth\":2},\"rank\":4,\"scale\":1.0,\"adapter_sha256\":\"" ++ sha_hex ++ "\"}",
    });
    try expectError(error.LoopManifestInLoraFlag, probeHeader(gpa, io, &cfg, dir_path));

    // 2. Scale vs alpha/rank mismatch rejected.
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"format\":\"layerstream-sushi-wide1\",\"rank\":4,\"alpha\":8.0,\"scale\":1.5,\"adapter_sha256\":\"" ++ sha_hex ++ "\"}",
    });
    try expectError(error.LoraScaleMismatch, probeHeader(gpa, io, &cfg, dir_path));

    // 3. Checksum mismatch rejected in `loadCpu`.
    var bad_hex = sha_hex;
    bad_hex[0] = if (bad_hex[0] == 'a') 'b' else 'a';
    const bad_sha_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"layerstream-sushi-wide1\",\"rank\":4,\"scale\":1.0,\"adapter_sha256\":\"{s}\"}}",
        .{&bad_hex},
    );
    defer gpa.free(bad_sha_json);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = bad_sha_json });
    try expectError(error.LoraChecksumMismatch, loadCpu(gpa, io, &cfg, dir_path));

    // 4. Unsupported target (`lm_head`) rejected.
    const bad_tgt_specs = [_]TestTensorSpec{
        .{ .name = "blocks.0.lm_head.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.lm_head.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.1 },
    };
    const sha_bt = try writeTestSafetensors(gpa, io, tmp.dir, &bad_tgt_specs);
    const hex_bt = std.fmt.bytesToHex(sha_bt, .lower);
    const bt_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"layerstream-sushi-wide1\",\"rank\":4,\"scale\":1.0,\"adapter_sha256\":\"{s}\"}}",
        .{&hex_bt},
    );
    defer gpa.free(bt_json);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = bt_json });
    try expectError(error.LoraUnsupportedTarget, probeHeader(gpa, io, &cfg, dir_path));

    // 5. QSA target on GDN layer 0 rejected.
    const wrong_layer_specs = [_]TestTensorSpec{
        .{ .name = "blocks.0.self_attn.o_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.1 },
        .{ .name = "blocks.0.self_attn.o_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.1 },
    };
    const sha_wl = try writeTestSafetensors(gpa, io, tmp.dir, &wrong_layer_specs);
    const hex_wl = std.fmt.bytesToHex(sha_wl, .lower);
    const wl_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"layerstream-sushi-wide1\",\"rank\":4,\"scale\":1.0,\"adapter_sha256\":\"{s}\"}}",
        .{&hex_wl},
    );
    defer gpa.free(wl_json);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = wl_json });
    try expectError(error.LoraUnsupportedTarget, probeHeader(gpa, io, &cfg, dir_path));

    // 6. Non-finite weight (NaN) rejected in `loadCpu`.
    var nan_bytes: [32 * 4 * 4]u8 = @splat(0);
    std.mem.writeInt(u32, nan_bytes[0..4], 0x7FC0_0000, .little);
    const nan_specs = [_]TestTensorSpec{
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_a", .shape = .{ 32, 4 }, .fill_f32 = 0.0, .raw_override = &nan_bytes },
        .{ .name = "blocks.0.mlp.shared_expert.down_proj.lora_b", .shape = .{ 4, 64 }, .fill_f32 = 0.1 },
    };
    const sha_nan = try writeTestSafetensors(gpa, io, tmp.dir, &nan_specs);
    const hex_nan = std.fmt.bytesToHex(sha_nan, .lower);
    const nan_json = try std.fmt.allocPrint(
        gpa,
        "{{\"format\":\"layerstream-sushi-wide1\",\"rank\":4,\"scale\":1.0,\"adapter_sha256\":\"{s}\"}}",
        .{&hex_nan},
    );
    defer gpa.free(nan_json);
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = nan_json });
    try expectError(error.LoraNonFiniteWeight, loadCpu(gpa, io, &cfg, dir_path));

    // 7. Symlink `adapter_config.json` rejected.
    try tmp.dir.writeFile(io, .{ .sub_path = "real_cfg.json", .data = nan_json });
    try tmp.dir.deleteFile(io, manifest_filename);
    try tmp.dir.symLink(io, "real_cfg.json", manifest_filename, .{});
    try expectError(error.LoraHeaderMalformed, probeHeader(gpa, io, &cfg, dir_path));
}

test "qwen4_lora: loads HuggingFace PEFT adapter_model.safetensors with transposed lora_A/lora_B" {
    const t = std.testing;
    const gpa = t.allocator;
    const io = t.io;
    const cfg = testQwen4Config();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const specs = [_]TestTensorSpec{
        .{ .name = "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", .shape = .{ 4, 64 }, .fill_f32 = 0.125 },
        .{ .name = "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight", .shape = .{ 128, 4 }, .fill_f32 = 0.25 },
    };
    _ = try writeTestSafetensors(gpa, io, tmp.dir, &specs);
    try tmp.dir.rename(weights_filename, tmp.dir, "adapter_model.safetensors", io);
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8}",
    });

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const dir_path = path_buf[0..dir_len];

    const pr = try probeHeader(gpa, io, &cfg, dir_path);
    try t.expectEqual(@as(u32, 4), pr.rank);
    try t.expectApproxEqAbs(@as(f32, 2.0), pr.scale, 1e-6);
    try t.expectEqual(@as(u32, 1), pr.layer_count);
    try t.expectEqual(@as(u32, 1), pr.pair_count);

    var cpu = try loadCpu(gpa, io, &cfg, dir_path);
    defer cpu.deinit();
    try t.expectEqual(pr.digest, cpu.digest);
    try t.expectEqual(@as(u32, 1), cpu.active_pairs);
    try t.expect(cpu.layers[3].get(.attn_q) != null);

    // Canonical HF Qwen4 VLM prefixes (`base_model.model.model.language_model.layers.` & `model.language_model.layers.`)
    // work identically on both `qwen4_moe` and `qwen4_exp`.
    var exp_cfg = cfg;
    exp_cfg.model_type = "qwen4_exp";
    const vlm_peft_specs = [_]TestTensorSpec{
        .{ .name = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight", .shape = .{ 4, 64 }, .fill_f32 = 0.125 },
        .{ .name = "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight", .shape = .{ 128, 4 }, .fill_f32 = 0.25 },
    };
    _ = try writeTestSafetensors(gpa, io, tmp.dir, &vlm_peft_specs);
    try tmp.dir.rename(weights_filename, tmp.dir, "adapter_model.safetensors", io);
    // Empty `adapter_layers: []` must return clean `LoraManifestMismatch` (never panic/UB in `for (1..0)`).
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"adapter_layers\":[]}",
    });
    try expectError(error.LoraManifestMismatch, probeHeader(gpa, io, &exp_cfg, dir_path));

    // RS-LoRA (`alpha / sqrt(r)`) with canonical HF VLM prefix works on `qwen4_exp`.
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_rslora\":true}",
    });
    const pr_vlm = try probeHeader(gpa, io, &exp_cfg, dir_path);
    try t.expectApproxEqAbs(@as(f32, 4.0), pr_vlm.scale, 1e-6);

    const vlm_mlx_specs = [_]TestTensorSpec{
        .{ .name = "model.language_model.layers.3.self_attn.q_proj.lora_a", .shape = .{ 64, 4 }, .fill_f32 = 0.125 },
        .{ .name = "model.language_model.layers.3.self_attn.q_proj.lora_b", .shape = .{ 4, 128 }, .fill_f32 = 0.25 },
    };
    _ = try writeTestSafetensors(gpa, io, tmp.dir, &vlm_mlx_specs);
    try tmp.dir.rename(weights_filename, tmp.dir, "adapters.safetensors", io);
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"fine_tune_type\":\"lora\",\"lora_parameters\":{\"rank\":4,\"scale\":2.0},\"round\":\"trainer\"}",
    });
    const pr_mlx = try probeHeader(gpa, io, &exp_cfg, dir_path);
    try t.expectEqual(RoundMode.trainer, pr_mlx.round);

    // Unsupported PEFT modifiers fail closed.
    for ([_][]const u8{
        "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_dora\":true}",
        "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"fan_in_fan_out\":true}",
        "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"bias\":\"all\"}",
        "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"alpha_pattern\":{\"q_proj\":16}}",
        "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"rank_pattern\":{\"q_proj\":8}}",
    }) |bad_cfg| {
        try tmp.dir.writeFile(io, .{ .sub_path = manifest_filename, .data = bad_cfg });
        try expectError(error.LoraUnsupportedFormat, probeHeader(gpa, io, &cfg, dir_path));
    }
    try tmp.dir.writeFile(io, .{
        .sub_path = manifest_filename,
        .data = "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"modules_to_save\":[\"lm_head\"]}",
    });
    try expectError(error.LoraUnsupportedTarget, probeHeader(gpa, io, &cfg, dir_path));

    // MoE target on a leading dense layer (`layer_idx < first_k_dense_replace`) is rejected.
    var dense_lead = cfg;
    dense_lead.first_k_dense_replace = 2;
    try expectError(error.LoraUnsupportedTarget, targetDims(&dense_lead, 0, .moe_gate));
    try expectError(error.LoraUnsupportedTarget, targetDims(&dense_lead, 1, .shared_gate));
    _ = try targetDims(&dense_lead, 2, .moe_gate);
}
