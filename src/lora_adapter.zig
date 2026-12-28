//! Engine-wide generic host-tier regular (`T=1`, non-recurrent) LoRA adapter manifest & safetensors loader.
//!
//! 100% pure MLX-free leaf module with zero mutable module-level globals (`scripts/unit_globals.py`
//! multi-unit invariant) so `host_tier = true` (`zig build test-host*`) and `units-check` compile
//! and test it without linking Metal/MLX.
//!
//! Supported `--lora <dir>` directory layouts:
//!   1. LayerStream / Sushi native (`adapter_config.json` + `adapter.safetensors` or `adapters.safetensors`):
//!      `"format": "layerstream-sushi-wide1"` or `"sushi-*-lora-v1"`.
//!   2. MLX-LM (`adapter_config.json` with `lora_parameters` + `adapters.safetensors`).
//!   3. HuggingFace PEFT (`adapter_config.json` with `r` / `lora_alpha` + `adapter_model.safetensors`,
//!      transposing `.lora_A.weight [r, in]` and `.lora_B.weight [out, r]` at load time).
const std = @import("std");
const bundle = @import("loop_bundle.zig");
const expectError = @import("test_expect.zig").expectError;

pub const manifest_filename = "adapter_config.json";
pub const max_rank: u32 = 128;
pub const max_json_bytes: usize = 1 << 20; // 1 MiB
pub const max_header_bytes: u64 = 16 << 20; // 16 MiB
pub const max_payload_bytes: u64 = 4 * 1024 * 1024 * 1024; // 4 GiB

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
    /// Pre-transposed `[rank, in_dim]` when `w_dtype == .float32`.
    a_t_f32: []f32 = &.{},
    /// `[rank, out_dim]` when `w_dtype == .float32`.
    b_f32: []f32 = &.{},
    /// Pre-transposed `[rank, in_dim]` when `w_dtype == .bfloat16 | .float16`.
    a_t_u16: []u16 = &.{},
    /// `[rank, out_dim]` when `w_dtype == .bfloat16 | .float16`.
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

pub fn f32ToF16(val: f32) u16 {
    const f16_val: f16 = @floatCast(val);
    return @bitCast(f16_val);
}

pub fn computeLoraDigest(
    fmt_str: []const u8,
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
    round: RoundMode,
    sha256: *const [32]u8,
    header_json: []const u8,
) u64 {
    var h = std.hash.Wyhash.init(0x5355_5348_495F_4C52);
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

pub fn openNoFollowRegularFile(io: std.Io, dir: std.Io.Dir, filename: []const u8) Error!std.Io.File {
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

pub fn readNoFollowFileAlloc(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, filename: []const u8, max_bytes: usize) Error![]u8 {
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

pub fn streamSha256File(io: std.Io, file: std.Io.File) Error![32]u8 {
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

pub const LayoutFlavor = enum {
    /// `lora_a: [in_dim, rank]`, `lora_b: [rank, out_dim]` (LayerStream & MLX-LM).
    layerstream_mlx,
    /// `lora_A.weight: [rank, in_dim]`, `lora_B.weight: [out_dim, rank]` (HuggingFace PEFT).
    hf_peft,
};

pub const GenericManifest = struct {
    fmt_str: []u8,
    layout: LayoutFlavor,
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
    has_explicit_w_dtype: bool = false,
    round: RoundMode,
    sha256: ?[32]u8 = null,
    has_adapter_layers: bool = false,
    adapter_layers: []u32 = &.{},
    has_targets: bool = false,
    targets: [][]u8 = &.{},

    /// When `adapter_config.json` omitted `"weight_dtype"` (e.g. HF PEFT / MLX-LM manifests), infer native
    /// `BF16` or `F16` from the safetensors header so weights are not needlessly upcast to `FP32`.
    pub fn resolveEffectiveWeightDtype(self: *GenericManifest, hdr: *const bundle.SafetensorsHeader) void {
        if (self.has_explicit_w_dtype) return;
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
            if (all_bf16) self.w_dtype = .bfloat16 else if (all_f16) self.w_dtype = .float16;
        }
    }

    pub fn deinit(self: *GenericManifest, gpa: std.mem.Allocator) void {
        if (self.fmt_str.len > 0) gpa.free(self.fmt_str);
        if (self.adapter_layers.len > 0) gpa.free(self.adapter_layers);
        for (self.targets) |t| gpa.free(t);
        if (self.targets.len > 0) gpa.free(self.targets);
        self.* = undefined;
    }
};

fn isSupportedSushiFormatStr(s: []const u8) bool {
    if (std.mem.eql(u8, s, "layerstream-sushi-wide1")) return true;
    if (std.mem.startsWith(u8, s, "sushi-") and std.mem.endsWith(u8, s, "-lora-v1")) return true;
    return false;
}

pub fn parseGenericManifestJson(gpa: std.mem.Allocator, raw: []const u8) Error!GenericManifest {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraHeaderMalformed,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.LoraHeaderMalformed;
    const o = parsed.value.object;

    if (o.contains("loop")) return error.LoopManifestInLoraFlag;

    var layout: LayoutFlavor = .layerstream_mlx;
    var fmt_slice: []const u8 = "layerstream-sushi-wide1";

    if (o.get("format")) |fmt_v| {
        if (fmt_v != .string) return error.LoraUnsupportedFormat;
        if (!isSupportedSushiFormatStr(fmt_v.string)) return error.LoraUnsupportedFormat;
        fmt_slice = fmt_v.string;
    } else if (o.get("peft_type")) |pt_v| {
        if (pt_v != .string or !std.ascii.eqlIgnoreCase(pt_v.string, "LORA")) return error.LoraUnsupportedFormat;
        layout = .hf_peft;
        fmt_slice = "hf-peft-lora-v1";
    } else if (o.get("lora_parameters") != null or o.get("fine_tune_type") != null) {
        if (o.get("fine_tune_type")) |ft_v| {
            if (ft_v != .string or !std.ascii.eqlIgnoreCase(ft_v.string, "lora")) return error.LoraUnsupportedFormat;
        }
        layout = .layerstream_mlx;
        fmt_slice = "mlx-lm-lora-v1";
    } else {
        return error.LoraUnsupportedFormat;
    }

    if (o.get("sushi_compatible")) |sc_v| {
        if (sc_v != .bool) return error.LoraHeaderMalformed;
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

    // Extract rank + scale/alpha from top-level or MLX `lora_parameters`.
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

    var sha_opt: ?[32]u8 = null;
    if (o.contains("adapter_sha256")) {
        sha_opt = bundle.jsonHex32(o, "adapter_sha256") orelse return error.LoraHeaderMalformed;
    } else if (o.contains("sha256")) {
        sha_opt = bundle.jsonHex32(o, "sha256") orelse return error.LoraHeaderMalformed;
    } else if (std.mem.startsWith(u8, fmt_slice, "sushi-") and std.mem.endsWith(u8, fmt_slice, "-lora-v1")) {
        return error.LoraHeaderMalformed;
    }

    const fmt_dup = try gpa.dupe(u8, fmt_slice);
    errdefer gpa.free(fmt_dup);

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
    var targets: [][]u8 = &.{};
    var targets_built: usize = 0;
    errdefer {
        for (targets[0..targets_built]) |t| gpa.free(t);
        if (targets.len > 0) gpa.free(targets);
    }
    if (o.get("targets")) |tv| {
        if (tv != .array) return error.LoraHeaderMalformed;
        has_targets = true;
        targets = try gpa.alloc([]u8, tv.array.items.len);
        for (tv.array.items, 0..) |item, i| {
            if (item != .string) return error.LoraHeaderMalformed;
            for (targets[0..targets_built]) |prev| {
                if (std.mem.eql(u8, prev, item.string)) return error.LoraManifestMismatch;
            }
            targets[i] = try gpa.dupe(u8, item.string);
            targets_built += 1;
        }
    }

    return .{
        .fmt_str = fmt_dup,
        .layout = layout,
        .rank = rank,
        .scale_f32 = if (scale_f32 == 0.0) 0.0 else scale_f32,
        .w_dtype = w_dtype,
        .has_explicit_w_dtype = has_explicit_w_dtype,
        .round = round,
        .sha256 = sha_opt,
        .has_adapter_layers = has_adapter_layers,
        .adapter_layers = adapter_layers,
        .has_targets = has_targets,
        .targets = targets,
    };
}

pub fn openWeightsSafetensorsFile(io: std.Io, dir: std.Io.Dir, layout: LayoutFlavor) Error!std.Io.File {
    const candidates: []const []const u8 = switch (layout) {
        .layerstream_mlx => &.{ "adapter.safetensors", "adapters.safetensors" },
        .hf_peft => &.{ "adapter_model.safetensors", "adapter.safetensors", "adapters.safetensors" },
    };
    for (candidates) |cand| {
        if (openNoFollowRegularFile(io, dir, cand)) |f| {
            return f;
        } else |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        }
    }
    return error.FileNotFound;
}

pub const FactorKind = enum { lora_a, lora_b };

pub const FactorSpan = struct {
    present: bool = false,
    transposed: bool = false, // true when stored as PEFT `[rank, in]` (A) or `[out, rank]` (B)
    dtype: SourceDtype = .f32,
    start: usize = 0,
    end: usize = 0,
};

pub const PairSpan = struct {
    in_dim: usize = 0,
    out_dim: usize = 0,
    a: FactorSpan = .{},
    b: FactorSpan = .{},
};

pub const SpanInterval = struct {
    start: u64,
    end: u64,

    pub fn lessThan(_: void, lhs: SpanInterval, rhs: SpanInterval) bool {
        return lhs.start < rhs.start;
    }
};

pub fn parseStrictIndex(s: []const u8) ?u32 {
    if (s.len == 0) return null;
    if (s.len > 1 and s[0] == '0') return null;
    for (s) |ch| {
        if (ch < '0' or ch > '9') return null;
    }
    return std.fmt.parseInt(u32, s, 10) catch null;
}

/// Strips trailing `.lora_a` / `.lora_b` / `.lora_A.weight` / `.lora_B.weight` / `.lora_A` / `.lora_B`.
pub fn stripFactorSuffix(key: []const u8) ?struct { base: []const u8, factor: FactorKind, peft: bool } {
    for ([_]struct { suf: []const u8, fk: FactorKind, peft: bool }{
        .{ .suf = ".lora_a", .fk = .lora_a, .peft = false },
        .{ .suf = ".lora_b", .fk = .lora_b, .peft = false },
        .{ .suf = ".lora_A.weight", .fk = .lora_a, .peft = true },
        .{ .suf = ".lora_B.weight", .fk = .lora_b, .peft = true },
        .{ .suf = ".lora_A.default.weight", .fk = .lora_a, .peft = true },
        .{ .suf = ".lora_B.default.weight", .fk = .lora_b, .peft = true },
    }) |entry| {
        if (std.mem.endsWith(u8, key, entry.suf) and key.len > entry.suf.len) {
            return .{
                .base = key[0 .. key.len - entry.suf.len],
                .factor = entry.fk,
                .peft = entry.peft,
            };
        }
    }
    return null;
}

/// Validates a safetensors tensor metadata object against `(in_dim, out_dim, rank)` and populates `pair_ptr`.
pub fn recordValidatedFactorSpan(
    to: std.json.ObjectMap,
    data_len: u64,
    in_dim: usize,
    out_dim: usize,
    rank: u32,
    factor: FactorKind,
    peft_transposed: bool,
    pair_ptr: *PairSpan,
) Error!SpanInterval {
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

    const r_usize: usize = rank;
    const want_d0: usize = switch (factor) {
        .lora_a => if (peft_transposed) r_usize else in_dim,
        .lora_b => if (peft_transposed) out_dim else r_usize,
    };
    const want_d1: usize = switch (factor) {
        .lora_a => if (peft_transposed) in_dim else r_usize,
        .lora_b => if (peft_transposed) r_usize else out_dim,
    };
    if (d0 != want_d0 or d1 != want_d1) return error.LoraBadShape;

    const off_v = to.get("data_offsets") orelse return error.LoraHeaderMalformed;
    if (off_v != .array or off_v.array.items.len != 2) return error.LoraHeaderMalformed;
    if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.LoraHeaderMalformed;
    if (off_v.array.items[0].integer < 0 or off_v.array.items[1].integer < 0) return error.LoraHeaderMalformed;
    const start_u64 = std.math.cast(u64, off_v.array.items[0].integer) orelse return error.LoraHeaderMalformed;
    const end_u64 = std.math.cast(u64, off_v.array.items[1].integer) orelse return error.LoraHeaderMalformed;
    if (start_u64 > end_u64 or end_u64 > data_len) return error.LoraHeaderMalformed;

    const elems = std.math.mul(usize, d0, d1) catch return error.LoraBadShape;
    const expected_bytes = std.math.mul(usize, elems, src_dt.elemBytes()) catch return error.LoraBadShape;
    if (end_u64 - start_u64 != expected_bytes) return error.LoraHeaderMalformed;

    pair_ptr.in_dim = in_dim;
    pair_ptr.out_dim = out_dim;
    const f_ptr: *FactorSpan = switch (factor) {
        .lora_a => &pair_ptr.a,
        .lora_b => &pair_ptr.b,
    };
    if (f_ptr.present) return error.LoraDuplicateTensor;
    f_ptr.* = .{
        .present = true,
        .transposed = peft_transposed,
        .dtype = src_dt,
        .start = @intCast(start_u64),
        .end = @intCast(end_u64),
    };
    return .{ .start = start_u64, .end = end_u64 };
}

pub fn verifyContiguousIntervals(intervals: []SpanInterval, data_len: u64) Error!void {
    if (intervals.len == 0) return error.LoraEmptyAdapter;
    std.mem.sortUnstable(SpanInterval, intervals, {}, SpanInterval.lessThan);
    if (intervals[0].start != 0) return error.LoraHeaderMalformed;
    for (1..intervals.len) |i| {
        if (intervals[i].start > intervals[i - 1].end) {
            // Safetensors allows alignment padding between tensors in some writers (e.g. PyTorch/PEFT),
            // but intervals must never overlap!
            continue;
        }
        if (intervals[i].start < intervals[i - 1].end) return error.LoraHeaderMalformed;
    }
    if (intervals[intervals.len - 1].end > data_len) return error.LoraHeaderMalformed;
}

fn readScalarF32(bytes: []const u8, dt: SourceDtype, idx: usize) f32 {
    return switch (dt) {
        .f32 => @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little)),
        .bf16 => bf16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
        .f16 => f16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
    };
}

fn isFiniteU16(bits: u16, w_dtype: WeightDtype) bool {
    return switch (w_dtype) {
        .bfloat16 => (bits & 0x7F80) != 0x7F80,
        .float16 => (bits & 0x7C00) != 0x7C00,
        .float32 => true,
    };
}

/// Validates finiteness of a pair's payload (including post-narrowing overflow for `w_dtype`)
/// without allocating CPU buffers. Used when a validated target (e.g. MTP under `--no-mtp`) is skipped.
pub fn validatePairFinite(payload: []const u8, ps: PairSpan, rank: u32, w_dtype: WeightDtype) Error!void {
    if (!ps.a.present or !ps.b.present) return;
    const r: usize = rank;
    const a_bytes = payload[ps.a.start..ps.a.end];
    const b_bytes = payload[ps.b.start..ps.b.end];
    for (0..r * ps.in_dim) |idx| {
        const vf = readScalarF32(a_bytes, ps.a.dtype, idx);
        if (!std.math.isFinite(vf)) return error.LoraNonFiniteWeight;
        if (w_dtype != .float32) {
            const bits = if (w_dtype == .bfloat16) f32ToBf16(vf) else f32ToF16(vf);
            if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
        }
    }
    for (0..r * ps.out_dim) |idx| {
        const vf = readScalarF32(b_bytes, ps.b.dtype, idx);
        if (!std.math.isFinite(vf)) return error.LoraNonFiniteWeight;
        if (w_dtype != .float32) {
            const bits = if (w_dtype == .bfloat16) f32ToBf16(vf) else f32ToF16(vf);
            if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
        }
    }
}

/// Decodes a validated `PairSpan` from `payload` into `CpuLoraPair`:
///   - Verifies finiteness of every element in both `A` and `B` (including post-narrowing overflow,
///     even when `scale == 0` or `B == 0`).
///   - Elides pairs where `scale == 0` or every element of `B` is `0.0` (`rank = 0`, `0` resident bytes).
///   - Produces pre-transposed `a_t [rank, in_dim]` and `b [rank, out_dim]` in `w_dtype`.
pub fn decodePairFromPayload(
    gpa: std.mem.Allocator,
    payload: []const u8,
    ps: PairSpan,
    rank: u32,
    scale_f32: f32,
    w_dtype: WeightDtype,
) Error!CpuLoraPair {
    if (!ps.a.present or !ps.b.present) return .{};
    const r: usize = rank;
    const in_d = ps.in_dim;
    const out_d = ps.out_dim;
    const a_bytes = payload[ps.a.start..ps.a.end];
    const b_bytes = payload[ps.b.start..ps.b.end];
    const a_elems = r * in_d;
    const b_elems = r * out_d;

    for (0..a_elems) |idx| {
        const v = readScalarF32(a_bytes, ps.a.dtype, idx);
        if (!std.math.isFinite(v)) return error.LoraNonFiniteWeight;
        if (w_dtype != .float32) {
            const bits = if (w_dtype == .bfloat16) f32ToBf16(v) else f32ToF16(v);
            if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
        }
    }
    var any_b_nonzero = false;
    for (0..b_elems) |idx| {
        const v = readScalarF32(b_bytes, ps.b.dtype, idx);
        if (!std.math.isFinite(v)) return error.LoraNonFiniteWeight;
        if (w_dtype != .float32) {
            const bits = if (w_dtype == .bfloat16) f32ToBf16(v) else f32ToF16(v);
            if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
        }
        if (v != 0.0) any_b_nonzero = true;
    }
    if (scale_f32 == 0.0 or !any_b_nonzero) return .{};

    var out: CpuLoraPair = .{
        .in_dim = @intCast(in_d),
        .out_dim = @intCast(out_d),
        .rank = rank,
    };
    errdefer out.deinit(gpa);

    if (w_dtype == .float32) {
        out.a_t_f32 = try gpa.alloc(f32, a_elems);
        out.b_f32 = try gpa.alloc(f32, b_elems);
        for (0..r) |ri| {
            for (0..in_d) |ci| {
                const src_idx = if (ps.a.transposed) (ri * in_d + ci) else (ci * r + ri);
                out.a_t_f32[ri * in_d + ci] = readScalarF32(a_bytes, ps.a.dtype, src_idx);
            }
        }
        for (0..r) |ri| {
            for (0..out_d) |co| {
                const src_idx = if (ps.b.transposed) (co * r + ri) else (ri * out_d + co);
                out.b_f32[ri * out_d + co] = readScalarF32(b_bytes, ps.b.dtype, src_idx);
            }
        }
    } else {
        out.a_t_u16 = try gpa.alloc(u16, a_elems);
        out.b_u16 = try gpa.alloc(u16, b_elems);
        var rounded_b_nonzero = false;
        for (0..r) |ri| {
            for (0..in_d) |ci| {
                const src_idx = if (ps.a.transposed) (ri * in_d + ci) else (ci * r + ri);
                const vf = readScalarF32(a_bytes, ps.a.dtype, src_idx);
                const bits = if (w_dtype == .bfloat16) f32ToBf16(vf) else f32ToF16(vf);
                if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
                out.a_t_u16[ri * in_d + ci] = bits;
            }
        }
        for (0..r) |ri| {
            for (0..out_d) |co| {
                const src_idx = if (ps.b.transposed) (co * r + ri) else (ri * out_d + co);
                const vf = readScalarF32(b_bytes, ps.b.dtype, src_idx);
                const bits = if (w_dtype == .bfloat16) f32ToBf16(vf) else f32ToF16(vf);
                if (!isFiniteU16(bits, w_dtype)) return error.LoraNonFiniteWeight;
                out.b_u16[ri * out_d + co] = bits;
                if ((bits & 0x7FFF) != 0) rounded_b_nonzero = true;
            }
        }
        if (!rounded_b_nonzero) {
            out.deinit(gpa);
            return .{};
        }
    }
    return out;
}

pub const FusedComponent = struct {
    out_dim: u32,
    pair: ?*const CpuLoraPair,
};

/// Stacks `1..N` shared-input component `CpuLoraPair`s into a single fused `CpuLoraPair` over
/// concatenated output rows `[out_0, out_1, ..., out_{N-1}]`:
///   - `a_t_fused`: `[sum(r_i), in_dim]` (row-stacked across active components)
///   - `b_fused`:   `[sum(r_i), sum(out_i)]` (block-diagonal across active components, `0` outside each component's column slice)
/// Compatible with `loop_ops.loraAddInto` for arbitrary `sum(r_i)` (`loop_ops` tiles `R` in chunks of `128`).
pub fn assembleFusedCpuPair(
    gpa: std.mem.Allocator,
    in_dim: u32,
    w_dtype: WeightDtype,
    components: []const FusedComponent,
) Error!CpuLoraPair {
    var total_out: usize = 0;
    var total_rank: usize = 0;
    for (components) |comp| {
        total_out += comp.out_dim;
        if (comp.pair) |p| {
            if (p.present()) {
                if (p.in_dim != in_dim or p.out_dim != comp.out_dim) return error.LoraBadShape;
                total_rank += p.rank;
            }
        }
    }
    if (total_rank == 0 or total_out == 0 or in_dim == 0) return .{};

    const in_d: usize = in_dim;
    var out: CpuLoraPair = .{
        .in_dim = in_dim,
        .out_dim = @intCast(total_out),
        .rank = @intCast(total_rank),
    };
    errdefer out.deinit(gpa);

    if (w_dtype == .float32) {
        out.a_t_f32 = try gpa.alloc(f32, total_rank * in_d);
        out.b_f32 = try gpa.alloc(f32, total_rank * total_out);
        @memset(out.b_f32, 0.0);

        var r_off: usize = 0;
        var col_off: usize = 0;
        for (components) |comp| {
            defer col_off += comp.out_dim;
            const p = comp.pair orelse continue;
            if (!p.present()) continue;
            const r: usize = p.rank;
            const co: usize = comp.out_dim;
            @memcpy(out.a_t_f32[r_off * in_d .. (r_off + r) * in_d], p.a_t_f32);
            for (0..r) |ri| {
                const dst_row = (r_off + ri) * total_out;
                @memcpy(out.b_f32[dst_row + col_off .. dst_row + col_off + co], p.b_f32[ri * co .. (ri + 1) * co]);
            }
            r_off += r;
        }
    } else {
        out.a_t_u16 = try gpa.alloc(u16, total_rank * in_d);
        out.b_u16 = try gpa.alloc(u16, total_rank * total_out);
        @memset(out.b_u16, 0);

        var r_off: usize = 0;
        var col_off: usize = 0;
        for (components) |comp| {
            defer col_off += comp.out_dim;
            const p = comp.pair orelse continue;
            if (!p.present()) continue;
            const r: usize = p.rank;
            const co: usize = comp.out_dim;
            @memcpy(out.a_t_u16[r_off * in_d .. (r_off + r) * in_d], p.a_t_u16);
            for (0..r) |ri| {
                const dst_row = (r_off + ri) * total_out;
                @memcpy(out.b_u16[dst_row + col_off .. dst_row + col_off + co], p.b_u16[ri * co .. (ri + 1) * co]);
            }
            r_off += r;
        }
    }
    return out;
}

const testing = std.testing;

test "lora_adapter: parseGenericManifestJson accepts LayerStream, MLX-LM, and HF PEFT manifests" {
    const gpa = testing.allocator;

    // 1. LayerStream manifest (including legacy `sushi_compatible: false` stamp)
    var m1 = try parseGenericManifestJson(gpa,
        \\{"format":"layerstream-sushi-wide1","rank":16,"alpha":32.0,"scale":2.0,
        \\ "weight_dtype":"bfloat16","lora_round":"trainer","sushi_compatible":false,
        \\ "adapter_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        \\ "adapter_layers":[57,59],"targets":["attention.wq","ffn.shared_experts.w1"]}
    );
    defer m1.deinit(gpa);
    try testing.expectEqual(@as(u32, 16), m1.rank);
    try testing.expectApproxEqAbs(@as(f32, 2.0), m1.scale_f32, 1e-6);
    try testing.expectEqual(WeightDtype.bfloat16, m1.w_dtype);
    try testing.expectEqual(RoundMode.trainer, m1.round);
    try testing.expectEqual(LayoutFlavor.layerstream_mlx, m1.layout);
    try testing.expect(m1.sha256 != null);

    // 2. MLX-LM manifest
    var m2 = try parseGenericManifestJson(gpa,
        \\{"fine_tune_type":"lora","lora_parameters":{"rank":8,"scale":1.5}}
    );
    defer m2.deinit(gpa);
    try testing.expectEqual(@as(u32, 8), m2.rank);
    try testing.expectApproxEqAbs(@as(f32, 1.5), m2.scale_f32, 1e-6);
    try testing.expectEqual(LayoutFlavor.layerstream_mlx, m2.layout);

    // 3. HuggingFace PEFT manifest
    var m3 = try parseGenericManifestJson(gpa,
        \\{"peft_type":"LORA","r":16,"lora_alpha":24}
    );
    defer m3.deinit(gpa);
    try testing.expectEqual(@as(u32, 16), m3.rank);
    try testing.expectApproxEqAbs(@as(f32, 1.5), m3.scale_f32, 1e-6);
    try testing.expectEqual(LayoutFlavor.hf_peft, m3.layout);

    // 4. Loop manifest rejected
    try expectError(error.LoopManifestInLoraFlag, parseGenericManifestJson(gpa, "{\"loop\":{\"depth\":2}}"));

    // 5. Empty adapter_layers does not panic/UB
    var m_empty = try parseGenericManifestJson(gpa,
        \\{"peft_type":"LORA","r":4,"lora_alpha":8,"adapter_layers":[]}
    );
    defer m_empty.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), m_empty.adapter_layers.len);

    // 6. RS-LoRA scaling (`alpha / sqrt(r)`) and unsupported PEFT options fail closed
    var m_rs = try parseGenericManifestJson(gpa,
        \\{"peft_type":"LORA","r":16,"lora_alpha":32,"use_rslora":true}
    );
    defer m_rs.deinit(gpa);
    try testing.expectApproxEqAbs(@as(f32, 8.0), m_rs.scale_f32, 1e-6);

    try expectError(error.LoraUnsupportedFormat, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"use_dora\":true}"));
    try expectError(error.LoraUnsupportedFormat, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"fan_in_fan_out\":true}"));
    try expectError(error.LoraUnsupportedFormat, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"bias\":\"lora_only\"}"));
    try expectError(error.LoraUnsupportedFormat, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"alpha_pattern\":{\"q_proj\":16}}"));
    try expectError(error.LoraUnsupportedFormat, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"rank_pattern\":{\"q_proj\":8}}"));
    try expectError(error.LoraUnsupportedTarget, parseGenericManifestJson(gpa, "{\"peft_type\":\"LORA\",\"r\":4,\"lora_alpha\":8,\"modules_to_save\":[\"lm_head\"]}"));
}

test "lora_adapter: decodePairFromPayload rejects post-cast FP16 overflow to Inf" {
    const gpa = testing.allocator;
    const vals = [_]f32{ 100000.0, 1.0, 1.0, 1.0 };
    const payload = std.mem.sliceAsBytes(&vals);
    const ps: PairSpan = .{
        .in_dim = 2,
        .out_dim = 2,
        .a = .{ .present = true, .start = 0, .end = 8, .dtype = .f32 },
        .b = .{ .present = true, .start = 8, .end = 16, .dtype = .f32 },
    };
    try expectError(error.LoraNonFiniteWeight, decodePairFromPayload(gpa, payload, ps, 1, 1.0, .float16));
    try expectError(error.LoraNonFiniteWeight, validatePairFinite(payload, ps, 1, .float16));
}

test "lora_adapter: assembleFusedCpuPair produces exact block-diagonal B across sparse active components" {
    const gpa = testing.allocator;
    var p0: CpuLoraPair = .{
        .in_dim = 4,
        .out_dim = 2,
        .rank = 2,
        .a_t_f32 = try gpa.dupe(f32, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }),
        .b_f32 = try gpa.dupe(f32, &.{ 10, 20, 30, 40 }),
    };
    defer p0.deinit(gpa);
    var p2: CpuLoraPair = .{
        .in_dim = 4,
        .out_dim = 3,
        .rank = 1,
        .a_t_f32 = try gpa.dupe(f32, &.{ 9, 10, 11, 12 }),
        .b_f32 = try gpa.dupe(f32, &.{ 50, 60, 70 }),
    };
    defer p2.deinit(gpa);

    var fused = try assembleFusedCpuPair(gpa, 4, .float32, &.{
        .{ .out_dim = 2, .pair = &p0 },
        .{ .out_dim = 2, .pair = null },
        .{ .out_dim = 3, .pair = &p2 },
    });
    defer fused.deinit(gpa);

    try testing.expectEqual(@as(u32, 4), fused.in_dim);
    try testing.expectEqual(@as(u32, 7), fused.out_dim);
    try testing.expectEqual(@as(u32, 3), fused.rank);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }, fused.a_t_f32);
    try testing.expectEqualSlices(f32, &.{
        10, 20, 0, 0, 0,  0,  0,
        30, 40, 0, 0, 0,  0,  0,
        0,  0,  0, 0, 50, 60, 70,
    }, fused.b_f32);
}
