//! LoRA adapters for deepseek_v41: `exl3-mlx-deepseek-short-text-v1` adapters on the attention's `wq_a` and `wo_b`,
//! and its `-wide1` adapters on any of the targets of `Target` (every attention projection, the shared expert, and one
//! A/B per projection shared by all routed experts), applied at runtime beside the pack's own (untouched) weights.
//!
//! The math is `y = base(x) + cast_x(scale * ((f32(x) @ A) @ B))`, `scale = alpha / rank`, A `[in, r]`, B `[r, out]`.
//! `x` is the projection's own input: for `wq_a` the normed attention input (the delta lands before the q norm), for
//! `wo_b` the grouped `wo_a` output. `wo_a` holds one pair per output group. The routed-expert targets add their
//! gate/up delta (one per token) to every selected expert's pre-activation and apply their down pair to each selected
//! expert's activation.
//!
//! The directory holds `adapter_config.json` and `adapter.safetensors` (F32 tensors, no metadata), and may hold
//! `trainer_state.json`, whose checksums must then agree. Nothing is trusted that the payload does not prove.
//! Pure MLX-free leaf module.
const std = @import("std");
const dsv41_config = @import("dsv41_config.zig");

pub const format = "exl3-mlx-deepseek-short-text-v1";
/// Any target set beyond `wq_a` + `wo_b`: a format older loaders refuse.
pub const format_wide = format ++ "-wide1";
pub const engine_semantics = "deepseek-v41-sparse-prefill-v4-grouped-vjp-nested-attention";
pub const routed_semantics = "shared-across-experts";
pub const max_rank = 128;
const max_config_bytes = 1 << 20;
const max_payload_bytes = 1 << 30;

/// The adapter's target names, in the trainer's sorted order (`targets` in adapter_config.json).
pub const Target = enum(u4) {
    rexp_w1,
    rexp_w2,
    rexp_w3,
    shexp_w1,
    shexp_w2,
    shexp_w3,
    wkv,
    wo_a,
    wo_b,
    wq_a,
    wq_b,
};
pub const TargetSet = std.EnumSet(Target);

/// One F32 factor, copied out of the payload: `[rows, cols]`, or `groups` such matrices back to back (wo_a).
pub const Tensor = struct {
    data: []f32,
    rows: usize,
    cols: usize,
    /// Every value is exactly zero: a zero B makes the pair a no-op, which the model leaves unbound.
    zero: bool,
    groups: usize = 1,
};

pub const Pair = struct { a: Tensor, b: Tensor };

/// The targets beyond wq_a/wo_b on one layer; null where the adapter does not train them. `sh` and `rx` (shared and
/// routed experts) are ordered w1 (gate), w3 (up), w2 (down), as the model's shared expert is.
pub const Wide = struct {
    q_b: ?Pair = null,
    kv: ?Pair = null,
    o_a: ?Pair = null,
    sh: [3]?Pair = .{ null, null, null },
    rx: [3]?Pair = .{ null, null, null },

    fn pairs(self: *const Wide) [9]?Pair {
        return .{ self.q_b, self.kv, self.o_a, self.sh[0], self.sh[1], self.sh[2], self.rx[0], self.rx[1], self.rx[2] };
    }
};

/// The adapter's projections on backbone layer `index`.
pub const Layer = struct {
    index: u32,
    q: Pair,
    o: Pair,
    wide: Wide = .{},

    fn tensors(self: *const Layer, out: *[22]Tensor) []Tensor {
        var n: usize = 0;
        for ([_]Pair{ self.q, self.o }) |p| {
            out[n] = p.a;
            out[n + 1] = p.b;
            n += 2;
        }
        for (self.wide.pairs()) |op| if (op) |p| {
            out[n] = p.a;
            out[n + 1] = p.b;
            n += 2;
        };
        return out[0..n];
    }
};

/// The shapes a model expects: `wq_a` `[dim] -> [q_lora]`, `wo_b` `[o_in] -> [dim]`, `wq_b` `[q_lora] -> [q_out]`, `wkv`
/// `[dim] -> [kv_out]`, `wo_a` `o_groups` x `[gin] -> [o_lora]`, the experts' w1/w3 `[dim] -> [inter]` and w2 back.
pub const Geometry = struct {
    dim: usize,
    q_lora: usize,
    o_in: usize,
    layers: usize,
    q_out: usize = 0,
    kv_out: usize = 0,
    o_groups: usize = 0,
    o_lora: usize = 0,
    gin: usize = 0,
    inter: usize = 0,

    pub fn of(c: *const dsv41_config.Config) Geometry {
        const q_out = @as(usize, c.heads) * c.head_dim;
        return .{
            .dim = c.dim,
            .q_lora = c.q_lora,
            .o_in = @as(usize, c.o_groups) * c.o_lora,
            .layers = c.layers,
            .q_out = q_out,
            .kv_out = c.head_dim,
            .o_groups = c.o_groups,
            .o_lora = c.o_lora,
            .gin = if (c.o_groups == 0) 0 else q_out / c.o_groups,
            .inter = c.moe_inter,
        };
    }

    /// `[in, out]` of one target's pair (one group's, for wo_a).
    fn shape(self: Geometry, t: Target) [2]usize {
        return switch (t) {
            .wq_a => .{ self.dim, self.q_lora },
            .wq_b => .{ self.q_lora, self.q_out },
            .wkv => .{ self.dim, self.kv_out },
            .wo_a => .{ self.gin, self.o_lora },
            .wo_b => .{ self.o_in, self.dim },
            .shexp_w1, .shexp_w3, .rexp_w1, .rexp_w3 => .{ self.dim, self.inter },
            .shexp_w2, .rexp_w2 => .{ self.inter, self.dim },
        };
    }
};

/// The payload key of a target's pair on `layer` (`group` for wo_a), without `.lora_a` / `.lora_b`.
fn keyPrefix(buf: []u8, layer: usize, t: Target, group: usize) ![]const u8 {
    return switch (t) {
        .wq_a, .wq_b, .wkv, .wo_b => std.fmt.bufPrint(buf, "blocks.{d}.attn.linears.{s}", .{ layer, @tagName(t) }),
        .wo_a => std.fmt.bufPrint(buf, "blocks.{d}.attn.linears.wo_a.g{d}", .{ layer, group }),
        .shexp_w1, .shexp_w2, .shexp_w3 => std.fmt.bufPrint(buf, "blocks.{d}.ffn.shared_experts.{s}", .{ layer, @tagName(t)[6..] }),
        .rexp_w1, .rexp_w2, .rexp_w3 => std.fmt.bufPrint(buf, "blocks.{d}.ffn.experts_shared.{s}", .{ layer, @tagName(t)[5..] }),
    };
}

pub const Adapter = struct {
    gpa: std.mem.Allocator,
    rank: u32,
    alpha: f64,
    /// alpha / rank, in the f32 the branch multiplies by.
    scale: f32,
    /// Ascending by layer.
    layers: []Layer,
    /// sha256 of `adapter.safetensors`.
    sha256: [32]u8,
    targets: TargetSet = TargetSet.initMany(&.{ .wq_a, .wo_b }),

    pub fn deinit(self: *Adapter) void {
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| for (l.tensors(&buf)) |t| self.gpa.free(t.data);
        self.gpa.free(self.layers);
        self.* = undefined;
    }

    /// The identity caches are keyed by: the payload and the scale it is applied at. Never 0.
    pub fn digest(self: *const Adapter) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sushi-dsv41-lora-v1\x00");
        h.update(&self.sha256);
        h.update(std.mem.asBytes(&self.scale));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }

    /// Bytes the bound factors hold on the device (F32, as stored).
    pub fn residentBytes(self: *const Adapter) u64 {
        var n: u64 = 0;
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| for (l.tensors(&buf)) |t| {
            n += t.data.len * @sizeOf(f32);
        };
        return n;
    }

    /// Whether the adapter changes nothing: every B is zero.
    pub fn isZero(self: *const Adapter) bool {
        var buf: [22]Tensor = undefined;
        for (self.layers) |*l| {
            const ts = l.tensors(&buf);
            var i: usize = 1;
            while (i < ts.len) : (i += 2) if (!ts[i].zero) return false;
        }
        return true;
    }

    /// Whether the adapter trains the routed experts (the `rexp_*` targets).
    pub fn hasRouted(self: *const Adapter) bool {
        return self.targets.contains(.rexp_w1) or self.targets.contains(.rexp_w2) or self.targets.contains(.rexp_w3);
    }
};

pub const Error = error{
    LoraConfigMissing,
    LoraPayloadMissing,
    LoraConfigMalformed,
    LoraFormat,
    LoraEngineSemantics,
    LoraActivationMode,
    LoraRank,
    LoraAlpha,
    LoraLayers,
    LoraLayerOutOfRange,
    LoraExpertLayers,
    LoraTargets,
    LoraWoaGroups,
    LoraRoutedConfig,
    LoraChecksumMissing,
    LoraChecksum,
    LoraTrainerState,
    LoraPayloadMalformed,
    LoraKeys,
    LoraDtype,
    LoraShape,
    LoraOffsets,
    LoraNonFinite,
    OutOfMemory,
};

/// The refusal of `load`/`parse`, worded for the log.
pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoraConfigMissing => "no readable adapter_config.json in the adapter directory",
        error.LoraPayloadMissing => "no readable adapter.safetensors in the adapter directory",
        error.LoraConfigMalformed => "adapter_config.json is not a JSON object with the trainer's fields",
        error.LoraFormat => "adapter_config.json format is neither " ++ format ++ " nor " ++ format_wide,
        error.LoraEngineSemantics => "adapter_config.json engine_semantics is not " ++ engine_semantics,
        error.LoraActivationMode => "adapter_config.json activation_mode is not checkpoint (the trainer's fp8/fp4 round-trip mode)",
        error.LoraRank => "adapter_config.json rank is not an integer in 1..128",
        error.LoraAlpha => "adapter_config.json alpha is not a finite positive number",
        error.LoraLayers => "adapter_config.json adapter_layers is not a non-empty list of distinct layer indices",
        error.LoraLayerOutOfRange => "adapter_config.json names a layer this model does not have (backbone layers only)",
        error.LoraExpertLayers => "the adapter trains routed experts (expert_adapter_layers) without the " ++ format_wide ++ " format",
        error.LoraTargets => "adapter_config.json targets: " ++ format_wide ++ " needs a sorted list of known target names holding wq_a and wo_b, " ++ format ++ " none",
        error.LoraWoaGroups => "adapter_config.json wo_a_groups is not this model's wo_a group count (or wo_a is not a target)",
        error.LoraRoutedUnsupported => "the adapter trains the routed experts (rexp_* targets), which sushi does not apply yet: the fused expert chain has no insertion point for them",
        error.LoraRoutedConfig => "adapter_config.json expert_adapter_layers / routed_expert_lora disagree with the rexp_* targets (" ++ routed_semantics ++ " on every adapter layer)",
        error.LoraChecksumMissing => "adapter_config.json carries no adapter_sha256",
        error.LoraChecksum => "adapter.safetensors does not match the adapter_sha256 of adapter_config.json",
        error.LoraTrainerState => "trainer_state.json checksums disagree with the adapter files",
        error.LoraPayloadMalformed => "adapter.safetensors is not a safetensors file",
        error.LoraKeys => "adapter.safetensors does not hold exactly the lora_a/lora_b of every target on every adapter layer",
        error.LoraDtype => "an adapter tensor is not F32",
        error.LoraShape => "an adapter tensor's shape does not fit the rank and this model's projection",
        error.LoraOffsets => "adapter.safetensors tensor data overlaps, leaves gaps or runs past the file",
        error.LoraNonFinite => "an adapter tensor holds a NaN or an infinity",
        error.OutOfMemory => "out of memory reading the adapter",
        else => "the adapter could not be read",
    };
}

/// Reads and checks the adapter in `dir_path` (relative to the working directory, or absolute) against `geom`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: Geometry) Error!Adapter {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoraConfigMissing;
    defer dir.close(io);
    const config = dir.readFileAlloc(io, "adapter_config.json", gpa, .limited(max_config_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraConfigMissing,
    };
    defer gpa.free(config);
    const payload = dir.readFileAlloc(io, "adapter.safetensors", gpa, .limited(max_payload_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraPayloadMissing,
    };
    defer gpa.free(payload);
    const state: ?[]u8 = dir.readFileAlloc(io, "trainer_state.json", gpa, .limited(max_config_bytes)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.FileNotFound => null,
        else => return error.LoraTrainerState,
    };
    defer if (state) |s| gpa.free(s);
    return parse(gpa, config, payload, state, geom);
}

fn field(obj: std.json.ObjectMap, k: []const u8) ?std.json.Value {
    return obj.get(k);
}

fn hexDigest(v: std.json.Value) ?[32]u8 {
    if (v != .string or v.string.len != 64) return null;
    var d: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&d, v.string) catch return null;
    return d;
}

fn uint(v: std.json.Value) ?u64 {
    return switch (v) {
        .integer => |i| std.math.cast(u64, i),
        else => null,
    };
}

fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// The `targets` a config declares: wq_a + wo_b for the base format (which must not list them), else the sorted list.
fn parseTargets(c: std.json.ObjectMap, wide: bool) Error!TargetSet {
    const tv = field(c, "targets") orelse return if (wide) error.LoraTargets else TargetSet.initMany(&.{ .wq_a, .wo_b });
    if (!wide or tv != .array) return error.LoraTargets;
    var set = TargetSet.initMany(&.{});
    var prev: ?[]const u8 = null;
    for (tv.array.items) |item| {
        if (item != .string) return error.LoraTargets;
        const t = std.meta.stringToEnum(Target, item.string) orelse return error.LoraTargets;
        if (prev) |p| if (std.mem.order(u8, p, item.string) != .lt) return error.LoraTargets;
        prev = item.string;
        set.insert(t);
    }
    if (!set.contains(.wq_a) or !set.contains(.wo_b)) return error.LoraTargets;
    return set;
}

/// The safetensors header and data the factors are read from, and the spans read so far.
const Payload = struct {
    header: std.json.ObjectMap,
    data: []const u8,
    spans: std.ArrayList([2]usize) = .empty,

    /// Copies out the `[rows, cols]` F32 tensor `key`, checking dtype, shape, bounds and finiteness.
    fn read(self: *Payload, gpa: std.mem.Allocator, key: []const u8, rows: usize, cols: usize, dst: []f32) Error!bool {
        const t = self.header.get(key) orelse return error.LoraKeys;
        if (t != .object) return error.LoraPayloadMalformed;
        const dt = t.object.get("dtype") orelse return error.LoraPayloadMalformed;
        if (dt != .string or !std.mem.eql(u8, dt.string, "F32")) return error.LoraDtype;
        const sh = t.object.get("shape") orelse return error.LoraPayloadMalformed;
        if (sh != .array or sh.array.items.len != 2) return error.LoraShape;
        const r = uint(sh.array.items[0]) orelse return error.LoraShape;
        const cc = uint(sh.array.items[1]) orelse return error.LoraShape;
        if (r != rows or cc != cols) return error.LoraShape;
        const off = t.object.get("data_offsets") orelse return error.LoraPayloadMalformed;
        if (off != .array or off.array.items.len != 2) return error.LoraPayloadMalformed;
        const lo = uint(off.array.items[0]) orelse return error.LoraOffsets;
        const hi = uint(off.array.items[1]) orelse return error.LoraOffsets;
        const bytes: u64 = @as(u64, rows) * cols * @sizeOf(f32);
        if (lo > hi or hi > self.data.len or hi - lo != bytes) return error.LoraOffsets;
        try self.spans.append(gpa, .{ @intCast(lo), @intCast(hi) });
        const src = self.data[@intCast(lo)..@intCast(hi)];
        var zero = true;
        for (dst, 0..) |*v, j| {
            const f: f32 = @bitCast(std.mem.readInt(u32, src[4 * j ..][0..4], .little));
            if (!std.math.isFinite(f)) return error.LoraNonFinite;
            zero = zero and f == 0;
            v.* = f;
        }
        return zero;
    }
};

/// Reads one target's pair on `layer` (all its groups for wo_a) into fresh allocations, recorded in `owned`.
fn readPair(gpa: std.mem.Allocator, p: *Payload, owned: *std.ArrayList([]f32), layer: usize, t: Target, rank: usize, geom: Geometry) Error!Pair {
    const sh = geom.shape(t);
    const groups: usize = if (t == .wo_a) geom.o_groups else 1;
    if (groups == 0) return error.LoraShape;
    var out: Pair = undefined;
    var kbuf: [96]u8 = undefined;
    var nbuf: [112]u8 = undefined;
    inline for (.{ "a", "b" }, 0..) |part, i| {
        const rows = if (i == 0) sh[0] else rank;
        const cols = if (i == 0) rank else sh[1];
        const data = try gpa.alloc(f32, groups * rows * cols);
        owned.append(gpa, data) catch |e| {
            gpa.free(data);
            return e;
        };
        var zero = true;
        for (0..groups) |g| {
            const prefix = keyPrefix(&kbuf, layer, t, g) catch return error.LoraKeys;
            const key = std.fmt.bufPrint(&nbuf, "{s}.lora_{s}", .{ prefix, part }) catch return error.LoraKeys;
            const z = try p.read(gpa, key, rows, cols, data[g * rows * cols ..][0 .. rows * cols]);
            zero = zero and z;
        }
        const ten: Tensor = .{ .data = data, .rows = rows, .cols = cols, .zero = zero, .groups = groups };
        if (i == 0) out.a = ten else out.b = ten;
    }
    return out;
}

/// Checks the three files' bytes and copies the factors out (`trainer_state` is optional).
pub fn parse(gpa: std.mem.Allocator, config_json: []const u8, payload: []const u8, trainer_state: ?[]const u8, geom: Geometry) Error!Adapter {
    const cp = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraConfigMalformed,
    };
    defer cp.deinit();
    if (cp.value != .object) return error.LoraConfigMalformed;
    const c = cp.value.object;

    const fmt_v = field(c, "format") orelse return error.LoraFormat;
    if (fmt_v != .string) return error.LoraFormat;
    const wide = std.mem.eql(u8, fmt_v.string, format_wide);
    if (!wide and !std.mem.eql(u8, fmt_v.string, format)) return error.LoraFormat;
    // The trainer's loader takes a missing engine_semantics / activation_mode as its defaults.
    if (field(c, "engine_semantics")) |v| if (v != .string or !std.mem.eql(u8, v.string, engine_semantics)) return error.LoraEngineSemantics;
    if (field(c, "activation_mode")) |v| if (v != .string or !std.mem.eql(u8, v.string, "checkpoint")) return error.LoraActivationMode;
    const rank64 = uint(field(c, "rank") orelse return error.LoraRank) orelse return error.LoraRank;
    if (rank64 < 1 or rank64 > max_rank) return error.LoraRank;
    const rank: usize = @intCast(rank64);
    const alpha = number(field(c, "alpha") orelse return error.LoraAlpha) orelse return error.LoraAlpha;
    if (!std.math.isFinite(alpha) or alpha <= 0) return error.LoraAlpha;
    const scale_f32: f32 = @floatCast(alpha / @as(f64, @floatFromInt(rank)));
    if (!std.math.isFinite(scale_f32) or scale_f32 <= 0) return error.LoraAlpha;
    const targets = try parseTargets(c, wide);
    const routed = targets.contains(.rexp_w1) or targets.contains(.rexp_w2) or targets.contains(.rexp_w3);
    const lv = field(c, "adapter_layers") orelse return error.LoraLayers;
    if (lv != .array or lv.array.items.len == 0) return error.LoraLayers;
    var present = try gpa.alloc(bool, @max(geom.layers, 1));
    defer gpa.free(present);
    @memset(present, false);
    for (lv.array.items) |item| {
        const l = uint(item) orelse return error.LoraLayers;
        if (l >= geom.layers) return error.LoraLayerOutOfRange;
        if (present[@intCast(l)]) return error.LoraLayers;
        present[@intCast(l)] = true;
    }
    const n_layers = lv.array.items.len;
    if (field(c, "expert_adapter_layers")) |v| {
        if (v != .array) return error.LoraConfigMalformed;
        if (!wide and v.array.items.len != 0) return error.LoraExpertLayers;
        // Routed targets apply to every adapter layer: the list is adapter_layers, else empty.
        if (wide and v.array.items.len != (if (routed) n_layers else 0)) return error.LoraRoutedConfig;
        for (v.array.items, 0..) |item, i| {
            const l = uint(item) orelse return error.LoraRoutedConfig;
            if (l >= geom.layers or !present[@intCast(l)] or uint(lv.array.items[i]) != l) return error.LoraRoutedConfig;
        }
    } else if (routed) return error.LoraRoutedConfig;
    if (field(c, "routed_expert_lora")) |v| {
        if (!routed or v != .string or !std.mem.eql(u8, v.string, routed_semantics)) return error.LoraRoutedConfig;
    } else if (routed) return error.LoraRoutedConfig;
    if (field(c, "wo_a_groups")) |v| {
        if (!targets.contains(.wo_a) or uint(v) != geom.o_groups) return error.LoraWoaGroups;
    } else if (targets.contains(.wo_a)) return error.LoraWoaGroups;

    var file_sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &file_sha, .{});
    const want = hexDigest(field(c, "adapter_sha256") orelse return error.LoraChecksumMissing) orelse return error.LoraChecksumMissing;
    if (!std.mem.eql(u8, &want, &file_sha)) return error.LoraChecksum;
    if (trainer_state) |raw| try checkTrainerState(gpa, raw, config_json, file_sha);

    // safetensors: u64 header length, the JSON header, then the data.
    if (payload.len < 8) return error.LoraPayloadMalformed;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn > max_config_bytes or hn > payload.len - 8) return error.LoraPayloadMalformed;
    const start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, gpa, payload[8..start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraPayloadMalformed,
    };
    defer hp.deinit();
    if (hp.value != .object) return error.LoraPayloadMalformed;
    const h = hp.value.object;
    var per_layer: usize = 0;
    var it = targets.iterator();
    while (it.next()) |t| per_layer += 2 * (if (t == .wo_a) geom.o_groups else 1);
    const count = h.count() - @as(usize, if (h.contains("__metadata__")) 1 else 0);
    if (count != per_layer * n_layers) return error.LoraKeys;

    var pl: Payload = .{ .header = h, .data = payload[start..] };
    defer pl.spans.deinit(gpa);
    var owned: std.ArrayList([]f32) = .empty;
    defer owned.deinit(gpa);
    errdefer for (owned.items) |d| gpa.free(d);
    const layers = try gpa.alloc(Layer, n_layers);
    errdefer gpa.free(layers);
    var li: usize = 0;
    for (present, 0..) |on, layer| {
        if (!on) continue;
        var ly: Layer = .{ .index = @intCast(layer), .q = undefined, .o = undefined };
        var tit = targets.iterator();
        while (tit.next()) |t| {
            const pr = try readPair(gpa, &pl, &owned, layer, t, rank, geom);
            switch (t) {
                .wq_a => ly.q = pr,
                .wo_b => ly.o = pr,
                .wq_b => ly.wide.q_b = pr,
                .wkv => ly.wide.kv = pr,
                .wo_a => ly.wide.o_a = pr,
                .shexp_w1 => ly.wide.sh[0] = pr,
                .shexp_w3 => ly.wide.sh[1] = pr,
                .shexp_w2 => ly.wide.sh[2] = pr,
                .rexp_w1 => ly.wide.rx[0] = pr,
                .rexp_w3 => ly.wide.rx[1] = pr,
                .rexp_w2 => ly.wide.rx[2] = pr,
            }
        }
        layers[li] = ly;
        li += 1;
    }
    // The tensors tile the data exactly: no overlap, no gap, nothing past the last.
    std.mem.sort([2]usize, pl.spans.items, {}, struct {
        fn less(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.less);
    var cursor: usize = 0;
    for (pl.spans.items) |s| {
        if (s[0] != cursor) return error.LoraOffsets;
        cursor = s[1];
    }
    if (cursor != pl.data.len) return error.LoraOffsets;
    return .{
        .gpa = gpa,
        .rank = @intCast(rank),
        .alpha = alpha,
        .scale = scale_f32,
        .layers = layers,
        .sha256 = file_sha,
        .targets = targets,
    };
}

/// `trainer_state.json` `files` must name the payload's sha256, and the config's when it lists it (the trainer's rule).
fn checkTrainerState(gpa: std.mem.Allocator, raw: []const u8, config_json: []const u8, file_sha: [32]u8) Error!void {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoraTrainerState,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoraTrainerState;
    const files = p.value.object.get("files") orelse return error.LoraTrainerState;
    if (files != .object) return error.LoraTrainerState;
    const ad = hexDigest(files.object.get("adapter.safetensors") orelse return error.LoraTrainerState) orelse return error.LoraTrainerState;
    if (!std.mem.eql(u8, &ad, &file_sha)) return error.LoraTrainerState;
    if (files.object.get("adapter_config.json")) |v| {
        const want = hexDigest(v) orelse return error.LoraTrainerState;
        var got: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(config_json, &got, .{});
        if (!std.mem.eql(u8, &want, &got)) return error.LoraTrainerState;
    }
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

/// Tests: an adapter's two files at the `toy` geometry (rank `r`, the given layers, B all zero when `zero_b`).
pub const Fake = struct {
    payload: []u8,
    config: []u8,

    pub fn deinit(self: Fake) void {
        testing.allocator.free(self.payload);
        testing.allocator.free(self.config);
    }
};

pub const toy: Geometry = .{ .dim = 8, .q_lora = 4, .o_in = 6, .layers = 4 };

const names = [4][]const u8{ "wq_a.lora_a", "wq_a.lora_b", "wo_b.lora_a", "wo_b.lora_b" };

/// Tests: fakeWide's value at element `j` of `t`'s lora_a / lora_b (`is_b`) on `layer`, group `g`.
pub fn wideValue(layer: u32, t: Target, g: usize, is_b: bool, j: usize) f32 {
    const ti: f32 = @floatFromInt(@backingInt(t));
    return @as(f32, @floatFromInt(layer + 1)) * 0.003 * @as(f32, @floatFromInt(j % 5)) - 0.001 * ti + 0.0005 * @as(f32, @floatFromInt(g)) + (if (is_b) @as(f32, 0.002) else 0);
}

/// Tests: a `-wide1` adapter's two files at the `toy_wide` geometry for `targets` (sorted, holding wq_a and wo_b).
pub fn fakeWide(r: usize, layers: []const u32, targets: []const Target, zero_b: bool, cfg_extra: []const u8) !Fake {
    const a = testing.allocator;
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    var first = true;
    var kbuf: [96]u8 = undefined;
    var routed = false;
    for (layers) |l| for (targets) |t| {
        routed = routed or t == .rexp_w1 or t == .rexp_w2 or t == .rexp_w3;
        const sh = toy_wide.shape(t);
        const groups: usize = if (t == .wo_a) toy_wide.o_groups else 1;
        for (0..groups) |g| for ([_]bool{ false, true }) |is_b| {
            const rows = if (is_b) r else sh[0];
            const cols = if (is_b) sh[1] else r;
            const lo = data.items.len;
            for (0..rows * cols) |j| {
                const v: f32 = if (is_b and zero_b) 0 else wideValue(l, t, g, is_b, j);
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, @bitCast(v), .little);
                try data.appendSlice(a, &b);
            }
            if (!first) try hdr.append(a, ',');
            first = false;
            try hdr.print(a, "\"{s}.lora_{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ try keyPrefix(&kbuf, l, t, g), if (is_b) "b" else "a", rows, cols, lo, data.items.len });
        };
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const payload = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    std.mem.writeInt(u64, payload[0..8], hdr.items.len, .little);
    @memcpy(payload[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(payload[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    var layer_list: std.ArrayList(u8) = .empty;
    defer layer_list.deinit(a);
    for (layers, 0..) |l, i| try layer_list.print(a, "{s}{d}", .{ if (i == 0) "" else ",", l });
    var tl: std.ArrayList(u8) = .empty;
    defer tl.deinit(a);
    for (targets, 0..) |t, i| try tl.print(a, "{s}\"{s}\"", .{ if (i == 0) "" else ",", @tagName(t) });
    var woa = false;
    for (targets) |t| woa = woa or t == .wo_a;
    var extra: std.ArrayList(u8) = .empty;
    defer extra.deinit(a);
    if (woa) try extra.print(a, ",\"wo_a_groups\":{d}", .{toy_wide.o_groups});
    if (routed) try extra.print(a, ",\"routed_expert_lora\":\"{s}\"", .{routed_semantics});
    const hex = std.fmt.bytesToHex(sha, .lower);
    const config = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"adapter_sha256\":\"{s}\",\"rank\":{d},\"alpha\":32.0,\"adapter_layers\":[{s}],\"expert_adapter_layers\":[{s}],\"targets\":[{s}],\"activation_mode\":\"checkpoint\",\"engine_semantics\":\"{s}\"{s}{s}}}", .{ format_wide, &hex, r, layer_list.items, if (routed) layer_list.items else "", tl.items, engine_semantics, extra.items, cfg_extra });
    return .{ .payload = payload, .config = config };
}

pub fn fakeAdapter(r: usize, layers: []const u32, zero_b: bool, cfg_extra: []const u8) !Fake {
    const a = testing.allocator;
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    const shapes = [4][2]usize{ .{ toy.dim, r }, .{ r, toy.q_lora }, .{ toy.o_in, r }, .{ r, toy.dim } };
    var first = true;
    for (layers) |l| for (names, shapes, 0..) |name, sh, i| {
        const lo = data.items.len;
        for (0..sh[0] * sh[1]) |j| {
            const is_b = i % 2 == 1;
            const v: f32 = if (is_b and zero_b) 0 else @as(f32, @floatFromInt(l + 1)) * 0.01 * @as(f32, @floatFromInt(j % 7)) - 0.02 * @as(f32, @floatFromInt(i));
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(v), .little);
            try data.appendSlice(a, &b);
        }
        if (!first) try hdr.append(a, ',');
        first = false;
        try hdr.print(a, "\"blocks.{d}.attn.linears.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ l, name, sh[0], sh[1], lo, data.items.len });
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const payload = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    std.mem.writeInt(u64, payload[0..8], hdr.items.len, .little);
    @memcpy(payload[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(payload[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    var layer_list: std.ArrayList(u8) = .empty;
    defer layer_list.deinit(a);
    for (layers, 0..) |l, i| try layer_list.print(a, "{s}{d}", .{ if (i == 0) "" else ",", l });
    const hex = std.fmt.bytesToHex(sha, .lower);
    const config = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"adapter_sha256\":\"{s}\",\"rank\":{d},\"alpha\":32.0,\"adapter_layers\":[{s}],\"expert_adapter_layers\":[],\"activation_mode\":\"checkpoint\",\"engine_semantics\":\"{s}\"{s}}}", .{ format, &hex, r, layer_list.items, engine_semantics, cfg_extra });
    return .{ .payload = payload, .config = config };
}

test "dsv41 lora: Geometry.of maps the release DeepSeek-V4.1 config without anytype" {
    const c = try dsv41_config.parseText(dsv41_config.release_config);
    const g = Geometry.of(&c);
    try testing.expectEqual(@as(usize, c.dim), g.dim);
    try testing.expectEqual(@as(usize, c.q_lora), g.q_lora);
    try testing.expectEqual(@as(usize, c.o_groups) * c.o_lora, g.o_in);
    try testing.expectEqual(@as(usize, c.layers), g.layers);
    try testing.expectEqual(@as(usize, c.heads) * c.head_dim, g.q_out);
    try testing.expectEqual(@as(usize, c.head_dim), g.kv_out);
    try testing.expectEqual(@as(usize, c.moe_inter), g.inter);
}

test "dsv41 lora: the trainer's adapter parses with its rank, alpha / rank scale, layers and [in, r] / [r, out] factors" {
    const f = try fakeAdapter(2, &.{ 3, 1 }, false, "");
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy);
    defer ad.deinit();
    try testing.expectEqual(@as(u32, 2), ad.rank);
    try testing.expectEqual(@as(f32, 16), ad.scale);
    try testing.expectEqual(@as(usize, 2), ad.layers.len);
    try testing.expectEqual(@as(u32, 1), ad.layers[0].index);
    try testing.expectEqual(@as(u32, 3), ad.layers[1].index);
    const q = ad.layers[0].q;
    try testing.expect(q.a.rows == 8 and q.a.cols == 2 and q.b.rows == 2 and q.b.cols == 4);
    const o = ad.layers[1].o;
    try testing.expect(o.a.rows == 6 and o.a.cols == 2 and o.b.rows == 2 and o.b.cols == 8);
    try testing.expectApproxEqAbs(@as(f32, 4 * 0.01 * 5 - 0.06), o.b.data[5], 1e-7);
    try testing.expect(!ad.isZero());
    try testing.expectEqual(@as(u64, 2 * 4 * (8 * 2 + 2 * 4 + 6 * 2 + 2 * 8)), ad.residentBytes());
}

test "dsv41 lora: a zero B is flagged per pair and the adapter reads as a no-op" {
    const f = try fakeAdapter(2, &.{0}, true, "");
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy);
    defer ad.deinit();
    try testing.expect(ad.layers[0].q.b.zero and ad.layers[0].o.b.zero and !ad.layers[0].q.a.zero);
    try testing.expect(ad.isZero());
}

test "dsv41 lora: the digest follows the payload and the scale" {
    const f1 = try fakeAdapter(2, &.{0}, false, "");
    defer f1.deinit();
    const f0 = try fakeAdapter(2, &.{0}, true, "");
    defer f0.deinit();
    var a1 = try parse(testing.allocator, f1.config, f1.payload, null, toy);
    defer a1.deinit();
    var a1b = try parse(testing.allocator, f1.config, f1.payload, null, toy);
    defer a1b.deinit();
    var a0 = try parse(testing.allocator, f0.config, f0.payload, null, toy);
    defer a0.deinit();
    try testing.expectEqual(a1.digest(), a1b.digest());
    try testing.expect(a1.digest() != a0.digest());
    try testing.expect(a1.digest() != 0);
    a1b.scale = 1;
    try testing.expect(a1.digest() != a1b.digest());
}

test "dsv41 lora: every mismatch between config, payload and model is refused by name" {
    const a = testing.allocator;
    const f = try fakeAdapter(2, &.{ 1, 2 }, false, "");
    defer f.deinit();
    try testing.expectError(error.LoraShape, parse(a, f.config, f.payload, null, .{ .dim = 8, .q_lora = 5, .o_in = 6, .layers = 4 }));
    try testing.expectError(error.LoraShape, parse(a, f.config, f.payload, null, .{ .dim = 8, .q_lora = 4, .o_in = 7, .layers = 4 }));
    try testing.expectError(error.LoraLayerOutOfRange, parse(a, f.config, f.payload, null, .{ .dim = 8, .q_lora = 4, .o_in = 6, .layers = 2 }));
    const bad = try a.dupe(u8, f.payload);
    defer a.free(bad);
    bad[bad.len - 1] ^= 1;
    try testing.expectError(error.LoraChecksum, parse(a, f.config, bad, null, toy));

    const Case = struct { from: []const u8, to: []const u8, err: Error };
    for ([_]Case{
        .{ .from = format, .to = "peft-lora-v1", .err = error.LoraFormat },
        .{ .from = engine_semantics, .to = "deepseek-v41-other", .err = error.LoraEngineSemantics },
        .{ .from = "\"checkpoint\"", .to = "\"bf16\"", .err = error.LoraActivationMode },
        .{ .from = "\"rank\":2", .to = "\"rank\":3", .err = error.LoraShape },
        .{ .from = "\"rank\":2", .to = "\"rank\":0", .err = error.LoraRank },
        .{ .from = "\"rank\":2", .to = "\"rank\":2.5", .err = error.LoraRank },
        .{ .from = "\"alpha\":32.0", .to = "\"alpha\":-1", .err = error.LoraAlpha },
        .{ .from = "\"adapter_layers\":[1,2]", .to = "\"adapter_layers\":[1,3]", .err = error.LoraKeys },
        .{ .from = "\"adapter_layers\":[1,2]", .to = "\"adapter_layers\":[1]", .err = error.LoraKeys },
        .{ .from = "\"adapter_layers\":[1,2]", .to = "\"adapter_layers\":[1,1]", .err = error.LoraLayers },
        .{ .from = "\"adapter_layers\":[1,2]", .to = "\"adapter_layers\":[]", .err = error.LoraLayers },
        .{ .from = "\"expert_adapter_layers\":[]", .to = "\"expert_adapter_layers\":[39]", .err = error.LoraExpertLayers },
        .{ .from = "\"adapter_sha256\"", .to = "\"adapter_sha\"", .err = error.LoraChecksumMissing },
    }) |cs| {
        const cfg = try std.mem.replaceOwned(u8, a, f.config, cs.from, cs.to);
        defer a.free(cfg);
        try testing.expect(!std.mem.eql(u8, cfg, f.config));
        try testing.expectError(cs.err, parse(a, cfg, f.payload, null, toy));
    }
    try testing.expectError(error.LoraConfigMalformed, parse(a, "[1]", f.payload, null, toy));
    try testing.expectError(error.LoraConfigMalformed, parse(a, "{\"format\":", f.payload, null, toy));
}

test "dsv41 lora: a NaN, an F16 factor or a gap in the data is refused" {
    const a = testing.allocator;
    const cases = [_]struct { from: []const u8, to: []const u8, err: Error }{
        .{ .from = "\"dtype\":\"F32\"", .to = "\"dtype\":\"F16\"", .err = error.LoraDtype },
        .{ .from = "\"data_offsets\":[0,64]", .to = "\"data_offsets\":[4,68]", .err = error.LoraOffsets },
    };
    for (cases) |cs| {
        const f = try fakeAdapter(2, &.{0}, false, "");
        defer f.deinit();
        const at = std.mem.indexOf(u8, f.payload, cs.from) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(cs.from.len, cs.to.len);
        @memcpy(f.payload[at .. at + cs.to.len], cs.to);
        const cfg = try restamp(f.config, f.payload);
        defer a.free(cfg);
        try testing.expectError(cs.err, parse(a, cfg, f.payload, null, toy));
    }
    const f = try fakeAdapter(2, &.{0}, false, "");
    defer f.deinit();
    const nan: u32 = @bitCast(std.math.nan(f32));
    std.mem.writeInt(u32, f.payload[f.payload.len - 4 ..][0..4], nan, .little);
    const cfg = try restamp(f.config, f.payload);
    defer a.free(cfg);
    try testing.expectError(error.LoraNonFinite, parse(a, cfg, f.payload, null, toy));
}

fn restamp(config: []const u8, payload: []const u8) ![]u8 {
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    const at = (std.mem.indexOf(u8, config, "\"adapter_sha256\":\"") orelse return error.TestUnexpectedResult) + 18;
    const out = try testing.allocator.dupe(u8, config);
    const hex = std.fmt.bytesToHex(sha, .lower);
    @memcpy(out[at .. at + 64], &hex);
    return out;
}

test "dsv41 lora: trainer_state.json must name the same payload and config" {
    const a = testing.allocator;
    const f = try fakeAdapter(2, &.{0}, false, "");
    defer f.deinit();
    var ps: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(f.payload, &ps, .{});
    var cs: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(f.config, &cs, .{});
    const good = try std.fmt.allocPrint(a, "{{\"files\":{{\"adapter.safetensors\":\"{s}\",\"adapter_config.json\":\"{s}\"}}}}", .{ &std.fmt.bytesToHex(ps, .lower), &std.fmt.bytesToHex(cs, .lower) });
    defer a.free(good);
    var ad = try parse(a, f.config, f.payload, good, toy);
    ad.deinit();
    const other = try std.fmt.allocPrint(a, "{{\"files\":{{\"adapter.safetensors\":\"{s}\"}}}}", .{&std.fmt.bytesToHex(cs, .lower)});
    defer a.free(other);
    try testing.expectError(error.LoraTrainerState, parse(a, f.config, f.payload, other, toy));
    try testing.expectError(error.LoraTrainerState, parse(a, f.config, f.payload, "{\"files\":{}}", toy));
}

test "dsv41 lora: load reads the adapter directory and names a missing file" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const f = try fakeAdapter(2, &.{2}, false, "");
    defer f.deinit();
    try tmp.dir.createDirPath(io, "ad");
    const root = try tmp.dir.realPathFileAlloc(io, "ad", a);
    defer a.free(root);
    try testing.expectError(error.LoraConfigMissing, load(a, io, root, toy));
    try tmp.dir.writeFile(io, .{ .sub_path = "ad/adapter_config.json", .data = f.config });
    try testing.expectError(error.LoraPayloadMissing, load(a, io, root, toy));
    try tmp.dir.writeFile(io, .{ .sub_path = "ad/adapter.safetensors", .data = f.payload });
    var ad = try load(a, io, root, toy);
    defer ad.deinit();
    try testing.expectEqual(@as(u32, 2), ad.layers[0].index);
    try testing.expectEqualStrings("adapter.safetensors does not match the adapter_sha256 of adapter_config.json", describe(error.LoraChecksum));
}

// ── tests: wide adapters (format wide1) ──────────────────────────────────

pub const toy_wide: Geometry = .{ .dim = 8, .q_lora = 4, .o_in = 6, .layers = 4, .q_out = 12, .kv_out = 6, .o_groups = 2, .o_lora = 3, .gin = 6, .inter = 5 };

const all_targets = [_]Target{ .rexp_w1, .rexp_w2, .rexp_w3, .shexp_w1, .shexp_w2, .shexp_w3, .wkv, .wo_a, .wo_b, .wq_a, .wq_b };

test "dsv41 lora wide: every target parses with its shape, the wo_a groups stack and the factors land in order" {
    const f = try fakeWide(2, &.{ 3, 1 }, &all_targets, false, "");
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy_wide);
    defer ad.deinit();
    try testing.expectEqual(@as(usize, 2), ad.layers.len);
    try testing.expect(ad.targets.count() == 11);
    const w = ad.layers[0].wide;
    try testing.expect(w.q_b.?.a.rows == 4 and w.q_b.?.a.cols == 2 and w.q_b.?.b.rows == 2 and w.q_b.?.b.cols == 12);
    try testing.expect(w.kv.?.a.rows == 8 and w.kv.?.b.cols == 6);
    const oa = w.o_a.?;
    try testing.expect(oa.a.groups == 2 and oa.a.rows == 6 and oa.a.cols == 2 and oa.a.data.len == 2 * 6 * 2);
    try testing.expect(oa.b.groups == 2 and oa.b.rows == 2 and oa.b.cols == 3 and oa.b.data.len == 2 * 2 * 3);
    for ([_]?Pair{ w.sh[0], w.sh[1], w.rx[0], w.rx[1] }) |p| try testing.expect(p.?.a.rows == 8 and p.?.b.cols == 5);
    for ([_]?Pair{ w.sh[2], w.rx[2] }) |p| try testing.expect(p.?.a.rows == 5 and p.?.b.cols == 8);
    try testing.expectApproxEqAbs(wideValue(1, .wo_a, 1, false, 3), oa.a.data[6 * 2 + 3], 1e-7);
    try testing.expectApproxEqAbs(wideValue(1, .rexp_w2, 0, true, 4), ad.layers[0].wide.rx[2].?.b.data[4], 1e-7);
    var want: u64 = 0;
    for (ad.layers) |_| {
        want += 4 * (8 * 2 + 2 * 4) + 4 * (6 * 2 + 2 * 8); // wq_a, wo_b
        want += 4 * (4 * 2 + 2 * 12) + 4 * (8 * 2 + 2 * 6) + 4 * 2 * (6 * 2 + 2 * 3); // wq_b, wkv, wo_a
        want += 2 * (2 * 4 * (8 * 2 + 2 * 5) + 4 * (5 * 2 + 2 * 8)); // shared + routed experts
    }
    try testing.expectEqual(want, ad.residentBytes());
    try testing.expect(!ad.isZero());
    try testing.expect(ad.hasRouted());
    const z = try fakeWide(2, &.{1}, &all_targets, true, "");
    defer z.deinit();
    var adz = try parse(testing.allocator, z.config, z.payload, null, toy_wide);
    defer adz.deinit();
    try testing.expect(adz.isZero());
}

test "dsv41 lora wide: a default wq_a/wo_b adapter reads exactly as before, with no wide pair" {
    const f = try fakeAdapter(2, &.{ 1, 2 }, false, "");
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy_wide);
    defer ad.deinit();
    try testing.expect(ad.targets.count() == 2 and ad.targets.contains(.wq_a) and ad.targets.contains(.wo_b));
    for (ad.layers) |l| {
        try testing.expect(l.wide.q_b == null and l.wide.kv == null and l.wide.o_a == null);
        for (l.wide.sh ++ l.wide.rx) |p| try testing.expect(p == null);
    }
    try testing.expect(!ad.hasRouted());
}

test "dsv41 lora wide: a subset of targets parses and leaves the others unbound" {
    const f = try fakeWide(2, &.{0}, &.{ .shexp_w1, .shexp_w2, .shexp_w3, .wkv, .wo_b, .wq_a }, false, "");
    defer f.deinit();
    var ad = try parse(testing.allocator, f.config, f.payload, null, toy_wide);
    defer ad.deinit();
    const w = ad.layers[0].wide;
    try testing.expect(w.kv != null and w.q_b == null and w.o_a == null and w.sh[2] != null and w.rx[0] == null);
    try testing.expect(!ad.hasRouted());
}

test "dsv41 lora wide: config and payload mismatches are refused by name" {
    const a = testing.allocator;
    const f = try fakeWide(2, &.{ 1, 2 }, &all_targets, false, "");
    defer f.deinit();
    try testing.expectError(error.LoraShape, parse(a, f.config, f.payload, null, blk: {
        var g = toy_wide;
        g.inter = 6;
        break :blk g;
    }));
    try testing.expectError(error.LoraShape, parse(a, f.config, f.payload, null, blk: {
        var g = toy_wide;
        g.q_out = 10;
        break :blk g;
    }));
    const Case = struct { from: []const u8, to: []const u8, err: Error };
    for ([_]Case{
        .{ .from = ",\"wq_a\",\"wq_b\"]", .to = ",\"wq_b\",\"wq_a\"]", .err = error.LoraTargets },
        .{ .from = ",\"wq_a\",\"wq_b\"]", .to = ",\"wq_b\"]", .err = error.LoraTargets },
        .{ .from = ",\"wq_a\",\"wq_b\"]", .to = ",\"wq_a\",\"wq_c\"]", .err = error.LoraTargets },
        .{ .from = "\"targets\":", .to = "\"targetz\":", .err = error.LoraTargets },
        .{ .from = format ++ "-wide1", .to = format, .err = error.LoraTargets },
        .{ .from = "\"wo_a_groups\":2", .to = "\"wo_a_groups\":8", .err = error.LoraWoaGroups },
        .{ .from = "\"wo_a_groups\":2", .to = "\"wo_a_groupz\":2", .err = error.LoraWoaGroups },
        .{ .from = "\"expert_adapter_layers\":[1,2]", .to = "\"expert_adapter_layers\":[1]", .err = error.LoraRoutedConfig },
        .{ .from = "\"routed_expert_lora\":\"shared-across-experts\"", .to = "\"routed_expert_lora\":\"per-expert\"", .err = error.LoraRoutedConfig },
    }) |cs| {
        const cfg = try std.mem.replaceOwned(u8, a, f.config, cs.from, cs.to);
        defer a.free(cfg);
        try testing.expect(!std.mem.eql(u8, cfg, f.config));
        try testing.expectError(cs.err, parse(a, cfg, f.payload, null, toy_wide));
    }
    const s = try fakeWide(2, &.{1}, &.{ .wkv, .wo_b, .wq_a }, false, "");
    defer s.deinit();
    const more = try std.mem.replaceOwned(u8, a, s.config, "[\"wkv\",", "[\"shexp_w1\",\"wkv\",");
    defer a.free(more);
    try testing.expectError(error.LoraKeys, parse(a, more, s.payload, null, toy_wide));
    const r = try std.mem.replaceOwned(u8, a, s.config, "\"expert_adapter_layers\":[]", "\"expert_adapter_layers\":[1]");
    defer a.free(r);
    try testing.expectError(error.LoraRoutedConfig, parse(a, r, s.payload, null, toy_wide));
}

test "R2L-08: dsv41_lora parse rejects alpha overflowing f32 scale to +inf or underflowing to 0" {
    const a = testing.allocator;
    const f = try fakeAdapter(2, &.{1}, false, "");
    defer f.deinit();

    const cfg_inf = try std.mem.replaceOwned(u8, a, f.config, "\"alpha\":32.0", "\"alpha\":1e300");
    defer a.free(cfg_inf);
    try testing.expect(!std.mem.eql(u8, cfg_inf, f.config));
    try testing.expectError(error.LoraAlpha, parse(a, cfg_inf, f.payload, null, toy));

    const cfg_zero = try std.mem.replaceOwned(u8, a, f.config, "\"alpha\":32.0", "\"alpha\":1e-100");
    defer a.free(cfg_zero);
    try testing.expect(!std.mem.eql(u8, cfg_zero, f.config));
    try testing.expectError(error.LoraAlpha, parse(a, cfg_zero, f.payload, null, toy));
}
