//! The DeepSeek-V4.1 looped decoder's export (`--loop [<dir|off>]`, `--no-loop`, `--loop-depth T`): a span of
//! ratio-1 consumer layers (the core, `[core_start, core_end)`) runs T times, each pass after the first entered
//! through a gated workspace entry from the anchor (the stream entering the core) and the previous pass's output,
//! with a core LoRA on passes >= 1 and a coda LoRA on the layers after the core when T > 1 (stem layout). T = 1 is
//! the stock model bit for bit, unless the export is a `control` run, whose two adapters apply at T = 1.
//!
//! The directory holds `loop.json`, `entry.safetensors` (F32 `entry.p<q>.{gs, gm}` `[hc, dim]`, `.a` `[2 dim, r]`,
//! `.b` `[r, dim]` for q = 1..passes-1) and the adapter dirs `core/` and `coda/` (`dsv41_lora`). Nothing is trusted
//! that the payload does not prove. Pure MLX-free leaf module with zero global mutable state.
const std = @import("std");
const loop_spec = @import("../loop_spec.zig");
const lora = @import("dsv41_lora.zig");

pub const format = "sushi-dsv41-loop-v1";
/// Maximum pass count supported: every pass past the first holds a window ring per core layer.
pub const max_depth = loop_spec.max_depth;
pub const max_cd_omega = loop_spec.max_cd_omega;
pub const baked_subdir = loop_spec.baked_subdir;
pub const CdRef = loop_spec.CdRef;
pub const LoopSpec = loop_spec.LoopSpec;
pub const cdRefPass = loop_spec.cdRefPass;
pub const cdApplies = loop_spec.cdApplies;
pub const cdReference = loop_spec.cdReference;

const dsv41_loop_files = [_]loop_spec.CatalogFile{
    .{ .remote_path = "loop.json", .local_path = "loop.json" },
    .{ .remote_path = "entry.safetensors", .local_path = "entry.safetensors" },
    .{ .remote_path = "core/adapter.safetensors", .local_path = "core/adapter.safetensors" },
    .{ .remote_path = "core/adapter_config.json", .local_path = "core/adapter_config.json" },
    .{ .remote_path = "coda/adapter.safetensors", .local_path = "coda/adapter.safetensors" },
    .{ .remote_path = "coda/adapter_config.json", .local_path = "coda/adapter_config.json" },
};

/// Official `sliderforthewin` Hugging Face loop adapter for DeepSeek-V4.1-Flash.
pub const catalog_entries = [_]loop_spec.CatalogEntry{
    .{
        .model_types = &.{"deepseek_v41"},
        .num_hidden_layers = 40,
        .hidden_size = 5120,
        .repo = "sliderforthewin/Looped-DeepSeek-V4.1-Flash",
        .approx_bytes = 125_976_981,
        .format = .split_bundle,
        .manifest_format = format,
        .manifest_remote_path = "loop.json",
        .version = "v41-000060",
        .fingerprint = "11c3b8b53a8fe9d2ae7c76bb38d1c21a2b07aa53710dc59c7fee615603646bca".*,
        .files = &dsv41_loop_files,
    },
};

const max_json_bytes = 1 << 20;
const max_entry_bytes = 1 << 30;

/// How a LoRA site rounds: `trainer` = `(base_f32 + scale z)` rounded once to the activation dtype (the loop
/// trainer's default); `sushi` = `bf16(base) + bf16(scale z)`.
pub const Round = enum { trainer, sushi };

/// What `loop.json` says, checked: read before the model binds weights, so bills and ring counts know the core.
pub const Meta = struct {
    core_start: u32,
    core_end: u32,
    /// The trained passes: pass p >= passes reuses entry passes - 1.
    passes: u32,
    entry_rank: u32,
    dim: u32,
    hc: u32,
    lora_scale: f32,
    round: Round,
    control: bool,
    entry_sha256: [32]u8,
    has_core: bool,
    has_coda: bool,

    pub fn coreLen(self: Meta) u32 {
        return self.core_end - self.core_start;
    }

    /// The entry a pass p >= 1 runs: clamped to the last trained slot past the trained depth.
    pub fn entryOf(self: Meta, pass: usize) usize {
        return @min(pass, self.passes - 1);
    }
};

/// Extra window rings held past the backbone's `layers` rings: one per core layer for every pass past the first.
pub fn extraLayers(mt: Meta, depth_t: usize) usize {
    if (depth_t <= 1) return 0;
    return (depth_t - 1) * mt.coreLen();
}

/// The logical ring index of core layer `j`'s window ring in pass `q`: the layer's own in pass 0; past the
/// backbone's `layers` rings, one per core layer for each later pass (`extraLayers`).
pub fn passRing(mt: Meta, layers: usize, q: usize, j: usize) usize {
    return if (q == 0) mt.core_start + j else layers + (q - 1) * mt.coreLen() + j;
}

/// The layer visits of one forward at `depth_t` passes over a backbone of `layers`: the prelude, the core `depth_t`
/// times, the coda. A visit, not a layer, is what routes: pass q of a core layer picks experts of its own.
pub fn visits(mt: Meta, layers: usize, depth_t: usize) usize {
    return layers + extraLayers(mt, depth_t);
}

/// The physical layer visit `v` runs.
pub fn visitLayer(mt: Meta, depth_t: usize, v: usize) usize {
    if (depth_t <= 1) return v;
    const cs: usize = mt.core_start;
    const n: usize = mt.coreLen();
    if (v < cs) return v;
    if (v < cs + depth_t * n) return cs + (v - cs) % n;
    return v - (depth_t - 1) * n;
}

/// The visit index of physical layer `li` in pass `q` (`q` counts only inside the core).
pub fn visitOf(mt: Meta, depth_t: usize, q: usize, li: usize) usize {
    if (depth_t <= 1) return li;
    if (li < mt.core_start) return li;
    if (li < mt.core_end) return li + q * mt.coreLen();
    return li + (depth_t - 1) * mt.coreLen();
}

/// The layer whose picks visit `v`'s router input predicts for the expert prefetch, `lead` visits on; null past the
/// forward's last visit, or where that layer runs again before then (a core shorter than the lead): its pool would be
/// read ahead while a queued chain of an earlier visit of it may still read it.
pub fn prefetchLayer(mt: Meta, layers: usize, depth_t: usize, v: usize, lead: usize) ?usize {
    const t = v + lead;
    if (lead == 0 or t >= visits(mt, layers, depth_t)) return null;
    const j = visitLayer(mt, depth_t, t);
    for (v..t) |w| if (visitLayer(mt, depth_t, w) == j) return null;
    return j;
}

/// True iff `<model_dir>/loop/loop.json` exists as a readable file. Zero heap allocations.
pub fn hasBakedAdapter(io: std.Io, model_dir: []const u8) bool {
    if (model_dir.len == 0) return false;
    var root = std.Io.Dir.cwd().openDir(io, model_dir, .{}) catch return false;
    defer root.close(io);
    var sub = root.openDir(io, baked_subdir, .{}) catch return false;
    defer sub.close(io);
    const f = sub.openFile(io, "loop.json", .{}) catch return false;
    defer f.close(io);
    const st = f.stat(io) catch return false;
    return st.kind == .file;
}

/// Resolves and validates the DeepSeek-V4.1 loop export directory:
/// - If `explicit_dir` is set: reads & validates `<explicit_dir>/loop.json`, returning an owned copy of `explicit_dir`.
/// - Else: checks `<model_dir>/loop/loop.json`; if absent returns `null`; if present validates `loop.json` and
///   returns an owned `<model_dir>/loop` path.
pub fn resolveDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    explicit_dir: ?[]const u8,
) Error!?[]u8 {
    if (explicit_dir) |d| {
        _ = try readMetaFromDir(allocator, io, d);
        return try allocator.dupe(u8, d);
    }
    if (!hasBakedAdapter(io, model_dir)) return null;
    const baked = try std.fs.path.join(allocator, &.{ model_dir, baked_subdir });
    errdefer allocator.free(baked);
    _ = try readMetaFromDir(allocator, io, baked);
    return baked;
}

/// Resolves the loop directory for `spec`, honoring the default-off invariant: when `!spec.isRequested()`,
/// returns `null` with zero allocations and zero filesystem probes.
pub fn resolveDirForSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    spec: LoopSpec,
) Error!?[]u8 {
    if (!spec.isRequested()) return null;
    return resolveDir(allocator, io, model_dir, spec.dir);
}

/// Reads and validates `loop.json` from `dir_path`.
pub fn readMetaFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8) Error!Meta {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop.json", gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMissing,
    };
    defer gpa.free(raw);
    return parseMeta(gpa, raw);
}

/// Validates a `LoopSpec` against an optional loaded `Meta` and backbone `layers`. Returns null when valid,
/// or a launch refusal message naming the offending flag combination.
pub fn refusal(spec: LoopSpec, meta_opt: ?Meta, layers: usize) ?[]const u8 {
    if (spec.no_loop) {
        if (spec.depth) |d| if (d >= 2) return "--loop-depth >= 2 cannot be combined with --no-loop or --loop off";
        if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) return "--loopcd-omega and --loopcd-ref cannot be combined with --no-loop";
        return null;
    }
    if (!spec.isRequested()) {
        if (spec.cd_omega != 0 or spec.cd_omega_given or spec.cd_ref_given) return "--loopcd-omega and --loopcd-ref need --loop";
        return null;
    }
    if (spec.cd_omega != 0) if (spec.depth) |d| if (d < 2) {
        return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    };
    const mt = meta_opt orelse return null;
    if (layers > 0 and mt.core_end > layers) return "--loop: the export's core runs past this model's layers";
    const eff_depth = spec.effectiveDepth(mt.passes, mt.control);
    if (mt.control and eff_depth > 1) return "--loop: a control export runs at --loop-depth 1 only (its adapters are the T = 1 arm)";
    if (spec.cd_omega != 0 and eff_depth < 2) return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    return null;
}

pub const Error = error{
    LoopMissing,
    LoopFormat,
    LoopMalformed,
    LoopCore,
    LoopPasses,
    LoopRound,
    LoopScale,
    LoopEntryMissing,
    LoopEntryChecksum,
    LoopEntryKeys,
    LoopEntryShape,
    LoopEntryNonFinite,
    LoopAdapterScale,
    LoopAdapterLayers,
    OutOfMemory,
};

pub fn describe(err: anyerror) []const u8 {
    return switch (err) {
        error.LoopMissing => "no readable loop.json in the loop directory",
        error.LoopFormat => "loop.json format is not " ++ format,
        error.LoopMalformed => "loop.json is not a JSON object with the exporter's fields",
        error.LoopCore => "loop.json core is not [start, end) with start < end",
        error.LoopPasses => "loop.json passes is not 2.." ++ std.fmt.comptimePrint("{d}", .{max_depth}),
        error.LoopRound => "loop.json lora_round is neither trainer nor sushi",
        error.LoopScale => "loop.json lora_scale is not a finite positive number",
        error.LoopEntryMissing => "no readable entry.safetensors in the loop directory",
        error.LoopEntryChecksum => "entry.safetensors does not match loop.json entry_sha256",
        error.LoopEntryKeys => "entry.safetensors does not hold exactly entry.p<q>.{gs,gm,a,b} for q = 1..passes-1",
        error.LoopEntryShape => "an entry tensor's shape does not fit loop.json (gates [hc, dim], a [2 dim, r], b [r, dim]) or is not F32",
        error.LoopEntryNonFinite => "an entry tensor holds a NaN or an infinity",
        error.LoopAdapterScale => "an adapter's alpha / rank is not loop.json lora_scale",
        error.LoopAdapterLayers => "the core adapter names a layer outside the core, or the coda adapter one inside it or before it",
        error.OutOfMemory => "out of memory reading the loop export",
        else => lora.describe(err),
    };
}

fn uint(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u32, i),
        else => null,
    };
}

pub fn parseMeta(gpa: std.mem.Allocator, raw: []const u8) Error!Meta {
    const p = std.json.parseFromSlice(std.json.Value, gpa, raw, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer p.deinit();
    if (p.value != .object) return error.LoopMalformed;
    const o = p.value.object;
    const f = o.get("format") orelse return error.LoopFormat;
    if (f != .string or !std.mem.eql(u8, f.string, format)) return error.LoopFormat;
    const core = o.get("core") orelse return error.LoopCore;
    if (core != .array or core.array.items.len != 2) return error.LoopCore;
    const cs = uint(core.array.items[0]) orelse return error.LoopCore;
    const ce = uint(core.array.items[1]) orelse return error.LoopCore;
    if (cs >= ce) return error.LoopCore;
    const passes = uint(o.get("passes")) orelse return error.LoopPasses;
    if (passes < 2 or passes > max_depth) return error.LoopPasses;
    const rv = o.get("lora_round") orelse return error.LoopRound;
    if (rv != .string) return error.LoopRound;
    const round = std.meta.stringToEnum(Round, rv.string) orelse return error.LoopRound;
    const sv = o.get("lora_scale") orelse return error.LoopScale;
    const scale: f64 = switch (sv) {
        .integer => |i| @floatFromInt(i),
        .float => |x| x,
        else => return error.LoopScale,
    };
    if (!std.math.isFinite(scale) or scale <= 0) return error.LoopScale;
    const scale_f32: f32 = @floatCast(scale);
    if (!std.math.isFinite(scale_f32) or scale_f32 <= 0) return error.LoopScale;
    const control = if (o.get("control")) |v| (if (v == .bool) v.bool else return error.LoopMalformed) else false;
    const sha_v = o.get("entry_sha256") orelse return error.LoopMalformed;
    if (sha_v != .string or sha_v.string.len != 64) return error.LoopMalformed;
    var sha: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&sha, sha_v.string) catch return error.LoopMalformed;
    const ad = o.get("adapters") orelse return error.LoopMalformed;
    if (ad != .object) return error.LoopMalformed;
    const entry_rank = uint(o.get("entry_rank")) orelse return error.LoopMalformed;
    const dim = uint(o.get("hidden")) orelse return error.LoopMalformed;
    const hc = uint(o.get("hc_mult")) orelse return error.LoopMalformed;
    if (entry_rank == 0 or dim == 0 or hc == 0) return error.LoopMalformed;
    return .{
        .core_start = cs,
        .core_end = ce,
        .passes = passes,
        .entry_rank = entry_rank,
        .dim = dim,
        .hc = hc,
        .lora_scale = scale_f32,
        .round = round,
        .control = control,
        .entry_sha256 = sha,
        .has_core = ad.object.contains("core"),
        .has_coda = ad.object.contains("coda"),
    };
}

/// One pass's entry, F32 as stored: gs, gm `[hc, dim]`, a `[2 dim, r]`, b `[r, dim]`. `zero`: both gates are
/// exactly zero, so the entry is the anchor itself.
pub const Entry = struct {
    gs: []f32,
    gm: []f32,
    a: []f32,
    b: []f32,
    zero: bool,

    pub fn residentBytes(self: Entry) u64 {
        return (@as(u64, self.gs.len) + self.gm.len + self.a.len + self.b.len) * @sizeOf(f32);
    }
};

/// A whole loaded loop export: checked `Meta`, parsed `entry.safetensors` entries for passes `1..passes-1`,
/// and the optional `core/` and `coda/` LoRA adapters.
pub const Loaded = struct {
    gpa: std.mem.Allocator,
    meta: Meta,
    entries: []Entry,
    core: ?lora.Adapter = null,
    coda: ?lora.Adapter = null,

    pub fn deinit(self: *Loaded) void {
        for (self.entries) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| self.gpa.free(t);
        self.gpa.free(self.entries);
        if (self.core) |*c| c.deinit();
        if (self.coda) |*c| c.deinit();
        self.* = undefined;
    }

    /// Combined content digest of `entry.safetensors`, `core/`, `coda/`, scale, rounding, and core span. Never 0.
    pub fn digest(self: *const Loaded) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(format ++ "\x00");
        h.update(&self.meta.entry_sha256);
        for ([_]?lora.Adapter{ self.core, self.coda }) |a| {
            h.update(&[_]u8{@intFromBool(a != null)});
            if (a) |x| h.update(&x.sha256);
        }
        h.update(std.mem.asBytes(&self.meta.core_start));
        h.update(std.mem.asBytes(&self.meta.core_end));
        h.update(std.mem.asBytes(&self.meta.passes));
        h.update(std.mem.asBytes(&self.meta.lora_scale));
        h.update(@tagName(self.meta.round));
        h.update(&[_]u8{@intFromBool(self.meta.control)});
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }

    /// Content digest combined with an explicit pass count `depth_t`. Never 0.
    pub fn digestAt(self: *const Loaded, depth_t: usize) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        const base = self.digest();
        h.update(std.mem.asBytes(&base));
        const d: u32 = @intCast(depth_t);
        h.update(std.mem.asBytes(&d));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }

    /// Total F32 resident device weight bytes across all entry tensors plus `core/` and `coda/` adapters.
    pub fn residentBytes(self: *const Loaded) u64 {
        var total: u64 = 0;
        for (self.entries) |e| total += e.residentBytes();
        if (self.core) |*c| total += c.residentBytes();
        if (self.coda) |*c| total += c.residentBytes();
        return total;
    }
};

fn safetensorsF32ResidentBytes(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8) Error!u64 {
    const f = dir.openFile(io, sub_path, .{}) catch return error.LoopEntryMissing;
    defer f.close(io);
    const st = f.stat(io) catch return error.LoopEntryMissing;
    if (st.size < 8) return error.LoopMalformed;
    var hdr_len_buf: [8]u8 = undefined;
    if ((f.readPositionalAll(io, &hdr_len_buf, 0) catch return error.LoopMalformed) != 8) return error.LoopMalformed;
    const hn = std.mem.readInt(u64, &hdr_len_buf, .little);
    if (hn == 0 or hn > max_json_bytes or hn > st.size - 8) return error.LoopMalformed;
    const hdr_bytes = try gpa.alloc(u8, @intCast(hn));
    defer gpa.free(hdr_bytes);
    if ((f.readPositionalAll(io, hdr_bytes, 8) catch return error.LoopMalformed) != hdr_bytes.len) return error.LoopMalformed;
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, hdr_bytes, .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.LoopMalformed;
    var total: u64 = 0;
    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        if (kv.value_ptr.* != .object) return error.LoopMalformed;
        const shape_val = kv.value_ptr.object.get("shape") orelse return error.LoopMalformed;
        if (shape_val != .array) return error.LoopMalformed;
        var elems: u64 = 1;
        for (shape_val.array.items) |dim| {
            if (dim != .integer or dim.integer < 0) return error.LoopMalformed;
            elems *|= @intCast(dim.integer);
        }
        // `dsv41_loop` entries and `dsv41_lora` adapters store all resident tensors in F32 (`@sizeOf(f32)`).
        total +|= elems *| @sizeOf(f32);
    }
    return total;
}

/// Fast header-only estimate of F32 resident GPU weight bytes across `entry.safetensors`, `core/`, and `coda/`
/// for pre-load budget solving and Stage-1 cold-load billing (`< 1 ms`, skips reading tensor bodies).
pub fn estimateResidentBytesFromDir(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, mt: Meta) Error!u64 {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    var total = try safetensorsF32ResidentBytes(gpa, io, d, "entry.safetensors");
    if (mt.has_core) total +|= try safetensorsF32ResidentBytes(gpa, io, d, "core/adapter.safetensors");
    if (mt.has_coda) total +|= try safetensorsF32ResidentBytes(gpa, io, d, "coda/adapter.safetensors");
    return total;
}

/// Conservative upper-bound GPU weight bytes for non-destructive `shared_gu` STQ banks built during
/// `attachLoop` (one stacked `[dim, 2 * moe_inter]` bank per potentially adapted core/coda layer at max 8 bpw
/// plus f16 `suh`/`svh`). Returns 0 on non-STQ trunks (where `shared_gu` is never built).
pub fn estimateSharedGuBytes(dim: u32, moe_inter: u32, layers: u32, has_stq_trunk: bool, mt: Meta) u64 {
    if (!has_stq_trunk or dim == 0 or moe_inter == 0) return 0;
    const core_n: u64 = if (mt.has_core and mt.core_end > mt.core_start) @intCast(mt.core_end - mt.core_start) else 0;
    const coda_n: u64 = if (mt.has_coda and layers > mt.core_end) @intCast(layers - mt.core_end) else 0;
    const adapted_layers = core_n +| coda_n;
    if (adapted_layers == 0) return 0;
    const trellis_max = @as(u64, dim) *| @as(u64, moe_inter) *| 2;
    const scales = (@as(u64, dim) +| @as(u64, moe_inter)) *| 4;
    return adapted_layers *| (trellis_max +| scales);
}

/// Reads the export in `dir_path` against the model's adapter geometry.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: lora.Geometry) !Loaded {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMissing;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop.json", gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMissing,
    };
    defer gpa.free(raw);
    const mt = try parseMeta(gpa, raw);
    if (mt.core_end > geom.layers) return error.LoopCore;
    if (mt.dim != geom.dim) return error.LoopEntryShape;
    const payload = d.readFileAlloc(io, "entry.safetensors", gpa, .limited(max_entry_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryMissing,
    };
    defer gpa.free(payload);
    var ex: Loaded = .{ .gpa = gpa, .meta = mt, .entries = try parseEntries(gpa, mt, payload) };
    errdefer ex.deinit();
    const sub = [2]struct { []const u8, bool, *?lora.Adapter }{ .{ "core", mt.has_core, &ex.core }, .{ "coda", mt.has_coda, &ex.coda } };
    for (sub) |s| if (s[1]) {
        const path = try std.fs.path.join(gpa, &.{ dir_path, s[0] });
        defer gpa.free(path);
        s[2].* = try lora.load(gpa, io, path, geom);
    };
    try checkAdapters(&ex);
    return ex;
}

/// The adapters' scale is loop.json's, the core adapter's layers lie in the core and the coda's after it.
pub fn checkAdapters(ex: *const Loaded) Error!void {
    const mt = ex.meta;
    if (ex.core) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_start or l.index >= mt.core_end) return error.LoopAdapterLayers;
    }
    if (ex.coda) |a| {
        if (a.scale != mt.lora_scale) return error.LoopAdapterScale;
        for (a.layers) |l| if (l.index < mt.core_end) return error.LoopAdapterLayers;
    }
}

/// The entries of `entry.safetensors`, checked whole against `mt` (sha256, the exact key set, shapes, F32, finite).
pub fn parseEntries(gpa: std.mem.Allocator, mt: Meta, payload: []const u8) Error![]Entry {
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &sha, .{});
    if (!std.mem.eql(u8, &sha, &mt.entry_sha256)) return error.LoopEntryChecksum;
    if (payload.len < 8) return error.LoopEntryKeys;
    const hn = std.mem.readInt(u64, payload[0..8], .little);
    if (hn > max_json_bytes or hn > payload.len - 8) return error.LoopEntryKeys;
    const start: usize = 8 + @as(usize, @intCast(hn));
    const hp = std.json.parseFromSlice(std.json.Value, gpa, payload[8..start], .{ .duplicate_field_behavior = .@"error" }) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryKeys,
    };
    defer hp.deinit();
    if (hp.value != .object) return error.LoopEntryKeys;
    const h = hp.value.object;
    const n = mt.passes - 1;
    const count = h.count() - @as(usize, if (h.contains("__metadata__")) 1 else 0);
    if (count != 4 * n) return error.LoopEntryKeys;
    const data = payload[start..];
    const out = try gpa.alloc(Entry, n);
    var made: usize = 0;
    errdefer {
        for (out[0..made]) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| gpa.free(t);
        gpa.free(out);
    }
    const D: usize = mt.dim;
    const two_d = std.math.mul(usize, 2, D) catch return error.LoopEntryShape;
    const shapes = [4][2]usize{ .{ mt.hc, D }, .{ mt.hc, D }, .{ two_d, mt.entry_rank }, .{ mt.entry_rank, D } };
    const names = [4][]const u8{ "gs", "gm", "a", "b" };
    for (out, 1..) |*e, q| {
        var ts: [4][]f32 = undefined;
        var got: usize = 0;
        errdefer for (ts[0..got]) |t| gpa.free(t);
        for (names, shapes, 0..) |nm, sh, i| {
            var kb: [48]u8 = undefined;
            const k = std.fmt.bufPrint(&kb, "entry.p{d}.{s}", .{ q, nm }) catch return error.LoopEntryKeys;
            ts[i] = try readF32(gpa, h, data, k, sh);
            got += 1;
        }
        var zero = true;
        for ([_][]f32{ ts[0], ts[1] }) |t| for (t) |v| {
            zero = zero and v == 0;
        };
        e.* = .{ .gs = ts[0], .gm = ts[1], .a = ts[2], .b = ts[3], .zero = zero };
        made += 1;
    }
    return out;
}

fn readF32(gpa: std.mem.Allocator, h: std.json.ObjectMap, data: []const u8, key: []const u8, shape: [2]usize) Error![]f32 {
    const t = h.get(key) orelse return error.LoopEntryKeys;
    if (t != .object) return error.LoopEntryKeys;
    const dt = t.object.get("dtype") orelse return error.LoopEntryShape;
    if (dt != .string or !std.mem.eql(u8, dt.string, "F32")) return error.LoopEntryShape;
    const sh = t.object.get("shape") orelse return error.LoopEntryShape;
    if (sh != .array or sh.array.items.len != 2) return error.LoopEntryShape;
    const r0 = uint(sh.array.items[0]) orelse return error.LoopEntryShape;
    const c0 = uint(sh.array.items[1]) orelse return error.LoopEntryShape;
    if (r0 != shape[0] or c0 != shape[1]) return error.LoopEntryShape;
    const off = t.object.get("data_offsets") orelse return error.LoopEntryShape;
    if (off != .array or off.array.items.len != 2) return error.LoopEntryShape;
    const lo = uint(off.array.items[0]) orelse return error.LoopEntryShape;
    const hi = uint(off.array.items[1]) orelse return error.LoopEntryShape;
    const elems = std.math.mul(usize, shape[0], shape[1]) catch return error.LoopEntryShape;
    const bytes = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.LoopEntryShape;
    if (lo > hi or hi > data.len or hi - lo != bytes) return error.LoopEntryShape;
    const dst = try gpa.alloc(f32, elems);
    errdefer gpa.free(dst);
    for (dst, 0..) |*v, j| {
        const x: f32 = @bitCast(std.mem.readInt(u32, data[lo + 4 * j ..][0..4], .little));
        if (!std.math.isFinite(x)) return error.LoopEntryNonFinite;
        v.* = x;
    }
    return dst;
}

// ── tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

/// Tests: an export's `loop.json` and `entry.safetensors` at `hc` x `dim`, rank `r`, `passes` trained, the gates of
/// pass q all `gate * q` (0 = an identity entry). The caller frees both.
pub const FakeLoop = struct {
    json: []u8,
    entry: []u8,

    pub fn deinit(self: FakeLoop, a: std.mem.Allocator) void {
        a.free(self.json);
        a.free(self.entry);
    }
};

/// Tests: the value fakeLoop writes at element `j` of pass `q`'s tensor `t` (0 gs, 1 gm, 2 a, 3 b).
pub fn fakeValue(q: usize, t: usize, j: usize, gate: f32) f32 {
    if (t < 2) return gate * @as(f32, @floatFromInt(q)) * (if (t == 0) @as(f32, 1) else -0.5) * (1 + 0.01 * @as(f32, @floatFromInt(j % 11)));
    return 0.02 * @as(f32, @floatFromInt((j * 7 + q * 3 + t) % 13)) - 0.12;
}

pub fn fakeLoop(a: std.mem.Allocator, core: [2]u32, passes: u32, hc: usize, dim: usize, r: usize, gate: f32, extra: []const u8) !FakeLoop {
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(a);
    try hdr.append(a, '{');
    const shapes = [4][2]usize{ .{ hc, dim }, .{ hc, dim }, .{ 2 * dim, r }, .{ r, dim } };
    const names = [4][]const u8{ "a", "b", "gm", "gs" }; // sorted, as the exporter writes them
    const order = [4]usize{ 2, 3, 1, 0 };
    for (1..passes) |q| for (names, order) |nm, t| {
        const lo = data.items.len;
        for (0..shapes[t][0] * shapes[t][1]) |j| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(fakeValue(q, t, j, gate)), .little);
            try data.appendSlice(a, &b);
        }
        if (hdr.items.len > 1) try hdr.append(a, ',');
        try hdr.print(a, "\"entry.p{d}.{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ q, nm, shapes[t][0], shapes[t][1], lo, data.items.len });
    };
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
    const entry = try a.alloc(u8, 8 + hdr.items.len + data.items.len);
    errdefer a.free(entry);
    std.mem.writeInt(u64, entry[0..8], hdr.items.len, .little);
    @memcpy(entry[8 .. 8 + hdr.items.len], hdr.items);
    @memcpy(entry[8 + hdr.items.len ..], data.items);
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(entry, &sha, .{});
    const hex = std.fmt.bytesToHex(sha, .lower);
    const json = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"core\":[{d},{d}],\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":{d},\"lora_rank\":2,\"lora_scale\":16.0,\"lora_round\":\"trainer\",\"control\":false,\"entry_sha256\":\"{s}\",\"adapters\":{{{s}}}}}", .{ format, core[0], core[1], passes, r, dim, hc, &hex, extra });
    return .{ .json = json, .entry = entry };
}

test "dsv41 loop: an export's meta and entries parse, a zero gate pair is flagged, and the trained slot is clamped" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);
    const mt = try parseMeta(a, f.json);
    try testing.expect(mt.core_start == 6 and mt.core_end == 8 and mt.passes == 3 and mt.coreLen() == 2);
    try testing.expect(mt.round == .trainer and mt.lora_scale == 16.0 and !mt.control and !mt.has_core);
    try testing.expectEqual(@as(usize, 0), extraLayers(mt, 1));
    try testing.expectEqual(@as(usize, 2), extraLayers(mt, 2));
    try testing.expectEqual(@as(usize, 4), extraLayers(mt, 3));
    try testing.expectEqual(@as(usize, 1), mt.entryOf(1));
    try testing.expectEqual(@as(usize, 2), mt.entryOf(2));
    try testing.expectEqual(@as(usize, 2), mt.entryOf(5));
    const es = try parseEntries(a, mt, f.entry);
    defer {
        for (es) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| a.free(t);
        a.free(es);
    }
    try testing.expectEqual(@as(usize, 2), es.len);
    try testing.expect(!es[0].zero and es[1].a.len == 16 * 2 and es[1].b.len == 2 * 8 and es[0].gs.len == 32);
    try testing.expectEqual(fakeValue(2, 2, 5, 0.5), es[1].a[5]);
    try testing.expectEqual(fakeValue(1, 1, 7, 0.5), es[0].gm[7]);
    const z = try fakeLoop(a, .{ 6, 8 }, 2, 4, 8, 2, 0, "");
    defer z.deinit(a);
    const zes = try parseEntries(a, try parseMeta(a, z.json), z.entry);
    defer {
        for (zes) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| a.free(t);
        a.free(zes);
    }
    try testing.expect(zes.len == 1 and zes[0].zero);
}

test "dsv41 loop: load reads entries plus core/coda adapters, checks layer spans & scales, and computes exact digest & residentBytes" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const f = try fakeLoop(a, .{ 1, 3 }, 3, 4, 8, 2, 0.5, "\"core\":{},\"coda\":{}");
    defer f.deinit(a);
    const core_ad = try lora.fakeAdapter(2, &.{ 1, 2 }, false, "");
    defer core_ad.deinit();
    const coda_ad = try lora.fakeAdapter(2, &.{3}, false, "");
    defer coda_ad.deinit();

    try tmp.dir.createDirPath(io, "exp/core");
    try tmp.dir.createDirPath(io, "exp/coda");
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/loop.json", .data = f.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/entry.safetensors", .data = f.entry });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter_config.json", .data = core_ad.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter.safetensors", .data = core_ad.payload });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/coda/adapter_config.json", .data = coda_ad.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/coda/adapter.safetensors", .data = coda_ad.payload });

    const exp_dir = try tmp.dir.realPathFileAlloc(io, "exp", a);
    defer a.free(exp_dir);
    var loaded = try load(a, io, exp_dir, lora.toy);
    defer loaded.deinit();

    try testing.expect(loaded.core != null and loaded.coda != null);
    const entry_bytes = 2 * @sizeOf(f32) * (4 * 8 + 4 * 8 + 16 * 2 + 2 * 8);
    try testing.expectEqual(entry_bytes + loaded.core.?.residentBytes() + loaded.coda.?.residentBytes(), loaded.residentBytes());
    try testing.expect(loaded.digest() != 0);
    try testing.expect(loaded.digestAt(2) != loaded.digestAt(3));

    // digest() distinguishes (core=X, coda=null) from (core=null, coda=X) for identical adapter payloads.
    const only_core: Loaded = .{ .gpa = a, .meta = loaded.meta, .entries = loaded.entries, .core = loaded.core, .coda = null };
    const only_coda: Loaded = .{ .gpa = a, .meta = loaded.meta, .entries = loaded.entries, .core = null, .coda = loaded.core };
    try testing.expect(only_core.digest() != only_coda.digest());

    // load() validates geom.dim and geom.layers even for entry-only exports (no core/coda adapters).
    const entry_only = try fakeLoop(a, .{ 1, 3 }, 2, 4, 8, 2, 0.5, "");
    defer entry_only.deinit(a);
    try tmp.dir.createDirPath(io, "entry_only");
    try tmp.dir.writeFile(io, .{ .sub_path = "entry_only/loop.json", .data = entry_only.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry_only/entry.safetensors", .data = entry_only.entry });
    const eo_dir = try tmp.dir.realPathFileAlloc(io, "entry_only", a);
    defer a.free(eo_dir);
    var eo_ok = try load(a, io, eo_dir, lora.toy);
    eo_ok.deinit();
    var bad_dim_geom = lora.toy;
    bad_dim_geom.dim = 16;
    try testing.expectError(error.LoopEntryShape, load(a, io, eo_dir, bad_dim_geom));
    var bad_layers_geom = lora.toy;
    bad_layers_geom.layers = 2;
    try testing.expectError(error.LoopCore, load(a, io, eo_dir, bad_layers_geom));

    // Core adapter referencing a layer outside [1, 3) is refused.
    const bad_core = try lora.fakeAdapter(2, &.{0}, false, "");
    defer bad_core.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter_config.json", .data = bad_core.config });
    try tmp.dir.writeFile(io, .{ .sub_path = "exp/core/adapter.safetensors", .data = bad_core.payload });
    try testing.expectError(error.LoopAdapterLayers, load(a, io, exp_dir, lora.toy));
}

test "dsv41 loop: every mismatch between loop.json and entry.safetensors is refused by name" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);
    const Case = struct { from: []const u8, to: []const u8, err: anyerror };
    for ([_]Case{
        .{ .from = format, .to = "sushi-dsv41-loop-v0", .err = error.LoopFormat },
        .{ .from = "\"core\":[6,8]", .to = "\"core\":[8,6]", .err = error.LoopCore },
        .{ .from = "\"passes\":3", .to = "\"passes\":1", .err = error.LoopPasses },
        .{ .from = "\"passes\":3", .to = "\"passes\":9", .err = error.LoopPasses },
        .{ .from = "\"lora_round\":\"trainer\"", .to = "\"lora_round\":\"twice\"", .err = error.LoopRound },
        .{ .from = "\"lora_scale\":16.0", .to = "\"lora_scale\":-1", .err = error.LoopScale },
        .{ .from = "\"control\":false", .to = "\"control\":0", .err = error.LoopMalformed },
        .{ .from = "\"entry_rank\":2", .to = "\"entry_rank\":0", .err = error.LoopMalformed },
        .{ .from = "\"hidden\":8", .to = "\"hidden\":0", .err = error.LoopMalformed },
        .{ .from = "\"hc_mult\":4", .to = "\"hc_mult\":0", .err = error.LoopMalformed },
    }) |cs| {
        const j = try std.mem.replaceOwned(u8, a, f.json, cs.from, cs.to);
        defer a.free(j);
        try testing.expect(!std.mem.eql(u8, j, f.json));
        try testing.expectError(cs.err, parseMeta(a, j));
    }
    const mt = try parseMeta(a, f.json);
    for ([_]struct { Meta, anyerror }{
        .{ blk: {
            var m = mt;
            m.dim = 16;
            break :blk m;
        }, error.LoopEntryShape },
        .{ blk: {
            var m = mt;
            m.passes = 2;
            break :blk m;
        }, error.LoopEntryKeys },
        .{ blk: {
            var m = mt;
            m.entry_rank = 4;
            break :blk m;
        }, error.LoopEntryShape },
    }) |cs| try testing.expectError(cs[1], parseEntries(a, cs[0], f.entry));
    const bad = try a.dupe(u8, f.entry);
    defer a.free(bad);
    bad[bad.len - 1] ^= 0x7f;
    try testing.expectError(error.LoopEntryChecksum, parseEntries(a, mt, bad));
    std.mem.writeInt(u32, bad[bad.len - 4 ..][0..4], 0x7fc00000, .little);
    var m2 = mt;
    std.crypto.hash.sha2.Sha256.hash(bad, &m2.entry_sha256, .{});
    try testing.expectError(error.LoopEntryNonFinite, parseEntries(a, m2, bad));

    // Crafted u32 dimensions whose `shape[0] * shape[1] * 4` overflows usize return LoopEntryShape (no ReleaseSafe panic).
    const big: u32 = std.math.maxInt(u32);
    const ovf_hdr = try std.fmt.allocPrint(
        a,
        "{{\"entry.p1.gs\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.gm\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.a\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}," ++
            "\"entry.p1.b\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[0,0]}}}}",
        .{ big, big, big, big, @as(u64, 2) * big, big, big, big },
    );
    defer a.free(ovf_hdr);
    const ovf_payload = try a.alloc(u8, 8 + ovf_hdr.len);
    defer a.free(ovf_payload);
    std.mem.writeInt(u64, ovf_payload[0..8], ovf_hdr.len, .little);
    @memcpy(ovf_payload[8..], ovf_hdr);
    var m_ovf = mt;
    m_ovf.passes = 2;
    m_ovf.hc = big;
    m_ovf.dim = big;
    m_ovf.entry_rank = big;
    std.crypto.hash.sha2.Sha256.hash(ovf_payload, &m_ovf.entry_sha256, .{});
    try testing.expectError(error.LoopEntryShape, parseEntries(a, m_ovf, ovf_payload));
}

test "dsv41 loop: baked <model-dir>/loop/ discovery, hasBakedAdapter, explicit override, and default-off invariant" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const f = try fakeLoop(a, .{ 24, 36 }, 3, 4, 5120, 128, 0.5, "");
    defer f.deinit(a);

    // Absent `<model-dir>/loop/loop.json`: hasBakedAdapter is false and resolveDir returns null.
    try testing.expect(!hasBakedAdapter(io, root));
    try testing.expect((try resolveDir(a, io, root, null)) == null);

    // Baked `<model-dir>/loop/loop.json`: discovered when requested, untouched when loop is OFF.
    try tmp.dir.createDirPath(io, "loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop/loop.json", .data = f.json });
    try testing.expect(hasBakedAdapter(io, root));
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{})) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .depth = 1 })) == null);
    try testing.expect((try resolveDirForSpec(testing.failing_allocator, io, root, .{ .enabled = true, .no_loop = true })) == null);

    const baked = (try resolveDir(a, io, root, null)).?;
    defer a.free(baked);
    try testing.expect(std.mem.endsWith(u8, baked, "/loop"));

    const via_depth = (try resolveDirForSpec(a, io, root, .{ .depth = 2 })).?;
    defer a.free(via_depth);
    try testing.expectEqualStrings(baked, via_depth);

    // Explicit dir validates loop.json and overrides baked dir.
    try tmp.dir.createDirPath(io, "custom");
    try tmp.dir.writeFile(io, .{ .sub_path = "custom/loop.json", .data = f.json });
    const custom_dir = try std.fs.path.join(a, &.{ root, "custom" });
    defer a.free(custom_dir);
    const chosen = (try resolveDir(a, io, root, custom_dir)).?;
    defer a.free(chosen);
    try testing.expectEqualStrings(custom_dir, chosen);

    // Invalid explicit dir fails by name.
    try tmp.dir.createDirPath(io, "corrupt");
    try tmp.dir.writeFile(io, .{ .sub_path = "corrupt/loop.json", .data = "{\"format\":\"wrong\"}" });
    const corrupt_dir = try std.fs.path.join(a, &.{ root, "corrupt" });
    defer a.free(corrupt_dir);
    try testing.expectError(error.LoopFormat, resolveDir(a, io, root, corrupt_dir));
}

test "dsv41 loop: refusal validates LoopSpec against Meta and layers without global state" {
    const f = try fakeLoop(testing.allocator, .{ 24, 32 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(testing.allocator);
    var mt = try parseMeta(testing.allocator, f.json);

    try testing.expect(refusal(.{}, null, 40) == null);
    try testing.expect(refusal(.{ .enabled = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true }, mt, 30) != null);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_omega = 0.25 }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_omega = 0, .cd_omega_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop", refusal(.{ .cd_ref_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", refusal(.{ .no_loop = true, .cd_omega = 0.2 }, null, 40).?);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref cannot be combined with --no-loop", refusal(.{ .no_loop = true, .cd_omega = 0, .cd_omega_given = true }, null, 40).?);
    try testing.expectEqualStrings("--loop-depth >= 2 cannot be combined with --no-loop or --loop off", refusal(.{ .no_loop = true, .depth = 3 }, null, 40).?);
    try testing.expect(refusal(.{ .no_loop = true, .depth = 1 }, null, 40) == null);
    try testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", refusal(.{ .enabled = true, .depth = 1, .cd_omega = 0.25 }, mt, 40).?);
    try testing.expect(refusal(.{ .enabled = true, .depth = 1, .cd_omega = 0, .cd_omega_given = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true, .depth = 2, .cd_omega = 0.25 }, mt, 40) == null);

    mt.control = true;
    try testing.expect(refusal(.{ .enabled = true }, mt, 40) == null);
    try testing.expect(refusal(.{ .enabled = true, .depth = 2 }, mt, 40) != null);
}

test "dsv41 loop: DSpark rounds that give rows back leave every pass's window ring as one-row steps leave it" {
    const cfg = @import("dsv41_config.zig");
    const c = try cfg.parseText(cfg.release_config);
    const mt: Meta = .{ .core_start = 24, .core_end = 32, .passes = 3, .entry_rank = 64, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const a = testing.allocator;
    const depth_t = max_depth;
    const window: usize = c.window;
    const cap: usize = window + cfg.ring_slack;
    const rings = c.layers + extraLayers(mt, depth_t);
    const max_pos = 1024;
    const Row = struct { pos: usize = std.math.maxInt(usize), pass: usize = 0, tag: u32 = 0 };
    const slots = try a.alloc(Row, rings * cap);
    defer a.free(slots);
    @memset(slots, .{});
    const kept = try a.alloc(u32, depth_t * max_pos);
    defer a.free(kept);
    const Sim = struct {
        fn write(s: []Row, mt_: Meta, layers: usize, cap_: usize, q: usize, p0: usize, n: usize, tag: u32) void {
            const first = p0 + n - @min(n, cap_);
            for (0..mt_.coreLen()) |j| for (first..p0 + n) |p| {
                s[passRing(mt_, layers, q, j) * cap_ + (p % cap_)] = .{ .pos = p, .pass = q, .tag = tag + @as(u32, @intCast(p - p0)) };
            };
        }
    };
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const r = rng.random();
    var n: usize = 200;
    for (0..depth_t) |q| {
        Sim.write(slots, mt, c.layers, cap, q, 0, n, 0);
        for (0..n) |p| kept[q * max_pos + p] = @intCast(p);
    }
    var round: u32 = 1;
    while (n + cfg.ring_slack < max_pos) : (round += 1) {
        const rows = r.intRangeAtMost(usize, 1, cfg.ring_slack);
        const keep = r.intRangeAtMost(usize, 1, rows);
        const tag = round << 8;
        for (0..depth_t) |q| {
            Sim.write(slots, mt, c.layers, cap, q, n, rows, tag);
            for (0..rows) |i| for (0..mt.coreLen()) |j| for ((n + i + 1) -| window..n + i + 1) |p| {
                const got = slots[passRing(mt, c.layers, q, j) * cap + (p % cap)];
                const want: u32 = if (p >= n) tag + @as(u32, @intCast(p - n)) else kept[q * max_pos + p];
                try testing.expect(got.pos == p and got.pass == q and got.tag == want);
            };
            for (0..keep) |i| kept[q * max_pos + n + i] = tag + @as(u32, @intCast(i));
        }
        n += keep;
    }
    for (1..depth_t) |q| for (0..mt.coreLen()) |j| {
        const at = passRing(mt, c.layers, q, j);
        try testing.expect(at >= c.layers and at < rings);
        for (0..q) |q0| for (0..mt.coreLen()) |j0| try testing.expect(passRing(mt, c.layers, q0, j0) != at);
    };
}

test "dsv41 loop: a forward visits the prelude, the core once a pass and the coda in order, and prefetch skips repeating core layers" {
    const mt: Meta = .{ .core_start = 24, .core_end = 36, .passes = 3, .entry_rank = 128, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const layers = 40;
    for (1..max_depth + 1) |t| {
        var order: [layers + (max_depth - 1) * 12]usize = undefined;
        var n: usize = 0;
        for (0..24) |li| {
            order[n] = li;
            n += 1;
        }
        for (0..t) |_| for (24..36) |li| {
            order[n] = li;
            n += 1;
        };
        for (36..layers) |li| {
            order[n] = li;
            n += 1;
        }
        try testing.expectEqual(n, visits(mt, layers, t));
        for (order[0..n], 0..) |li, v| try testing.expectEqual(li, visitLayer(mt, t, v));
        var v: usize = 0;
        for (0..24) |li| {
            try testing.expectEqual(v, visitOf(mt, t, 0, li));
            v += 1;
        }
        for (0..t) |q| for (24..36) |li| {
            try testing.expectEqual(v, visitOf(mt, t, q, li));
            v += 1;
        };
        for (36..layers) |li| {
            try testing.expectEqual(v, visitOf(mt, t, t - 1, li));
            v += 1;
        }
        for (0..n) |w| for ([_]usize{ 1, 3, 5 }) |lead| {
            const got = prefetchLayer(mt, layers, t, w, lead);
            if (w + lead >= n) {
                try testing.expect(got == null);
                continue;
            }
            try testing.expectEqual(@as(?usize, order[w + lead]), got);
            if (t == 1) try testing.expectEqual(@as(?usize, w + lead), got);
        };
    }
    try testing.expect(prefetchLayer(mt, layers, 2, 10, 0) == null);
    try testing.expectEqual(@as(?usize, 24), prefetchLayer(mt, layers, 2, visitOf(mt, 2, 0, 33), 3));
    try testing.expectEqual(@as(?usize, 37), prefetchLayer(mt, layers, 2, visitOf(mt, 2, 1, 34), 3));

    const short: Meta = .{ .core_start = 6, .core_end = 8, .passes = 3, .entry_rank = 4, .dim = 8, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = false, .has_coda = false };
    try testing.expectEqual(@as(usize, 12), visits(short, 8, 3));
    const want = [12]?usize{ 3, 4, 5, 6, 7, null, null, null, null, null, null, null };
    for (want, 0..) |j, w| try testing.expectEqual(j, prefetchLayer(short, 8, 3, w, 3));
}

test "R2L-08: dsv41_loop parseMeta rejects lora_scale overflowing f32 to +inf or underflowing to 0" {
    const a = testing.allocator;
    const json_inf =
        \\{"format":"sushi-dsv41-loop-v1","core":[0,2],"passes":2,"lora_round":"trainer","lora_scale":1e300,
        \\"entry_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"adapters":{},"entry_rank":4,"hidden":8,"hc_mult":4}
    ;
    try testing.expectError(error.LoopScale, parseMeta(a, json_inf));

    const json_zero =
        \\{"format":"sushi-dsv41-loop-v1","core":[0,2],"passes":2,"lora_round":"trainer","lora_scale":1e-100,
        \\"entry_sha256":"0000000000000000000000000000000000000000000000000000000000000000",
        \\"adapters":{},"entry_rank":4,"hidden":8,"hc_mult":4}
    ;
    try testing.expectError(error.LoopScale, parseMeta(a, json_zero));
}

test "dsv41 loop: .sushi-loop-meta.json sidecar does not interfere with load" {
    const a = testing.allocator;
    const io = testing.io;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "loop.json", .data = f.json });
    try tmp.dir.writeFile(io, .{ .sub_path = "entry.safetensors", .data = f.entry });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const loop_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    var sha_raw: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(f.entry, &sha_raw, .{});
    const sha_hex = std.fmt.bytesToHex(sha_raw, .lower);
    try loop_spec.writeLoopMeta(a, io, loop_dir, catalog_entries[0].repo, "cafebabe5678", &sha_hex, "v41-000060", 1_700_000_000);

    const geom: lora.Geometry = .{
        .dim = 8,
        .q_lora = 4,
        .o_in = 4,
        .layers = 10,
    };
    var loaded = try load(a, io, loop_dir, geom);
    defer loaded.deinit();
    try testing.expectEqual(@as(u32, 3), loaded.meta.passes);
    try testing.expectEqual(@as(u32, 8), loaded.meta.dim);
}
