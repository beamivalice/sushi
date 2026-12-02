//! The looped decoder's export (`--loop <dir>`, `--no-loop`, `--loop-depth T`): a span of DeepSeek-V4.1's ratio-1
//! consumer layers (the core, `[core_start, core_end)`) runs T times, each pass after the first entered through a gated
//! workspace entry from the anchor (the stream entering the core) and the previous pass's output, with a core LoRA on
//! passes >= 1 and a coda LoRA on the layers after the core when T > 1 (stem layout). T = 1 is the stock model bit for
//! bit, unless the export is a `control` run, whose two adapters apply at T = 1.
//!
//! The directory holds `loop.json`, `entry.safetensors` (F32 `entry.p<q>.{gs, gm}` `[hc, dim]`, `.a` `[2 dim, r]`,
//! `.b` `[r, dim]` for q = 1..passes-1) and the adapter dirs `core/` and `coda/` (`dsv41_lora`). Nothing is trusted that
//! the payload does not prove. MLX-free: the model binds the factors.
const std = @import("std");
const lora = @import("dsv41_lora.zig");

pub const format = "sushi-dsv41-loop-v1";
/// The depths a process can run: every pass past the first holds a window ring per core layer.
pub const max_depth = 8;
/// Default pass count when a bundled adapter beside the executable is auto-discovered.
pub const bundled_default_depth: usize = 2;
/// Candidate adapter directories beside the executable, searched in order when neither `--loop`, `--no-loop`, nor
/// `--loop-depth 1` is passed.
pub const bundled_subdirs = [_][]const u8{ "adapters/r5a-000300", "loop-adapter" };
const max_json_bytes = 1 << 20;
const max_entry_bytes = 1 << 30;

/// How a LoRA site rounds: `trainer` = `(base_f32 + scale z)` rounded once to the activation dtype (the loop
/// trainer's default); `sushi` = `bf16(base) + bf16(scale z)`.
pub const Round = enum { trainer, sushi };

/// What `loop.json` says, checked: read at the flag, so the bills and the state's ring count know the core before the
/// model loads.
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

/// The `State.layers` index of core layer `j`'s window ring in pass `q`: the layer's own in pass 0; past the backbone's
/// `layers` rings, one per core layer for each later pass (`extraLayers`), which `dsv41_model.swapRings` swaps in.
pub fn passRing(mt: Meta, layers: usize, q: usize, j: usize) usize {
    return if (q == 0) mt.core_start + j else layers + (q - 1) * mt.coreLen() + j;
}

/// The layer visits of one forward at `depth_t` passes over a backbone of `layers`: the prelude, the core `depth_t`
/// times, the coda. A visit, not a layer, is what routes: pass q of a core layer picks experts of its own.
pub fn visits(mt: Meta, depth_t: usize, layers: usize) usize {
    return layers + (depth_t - 1) * mt.coreLen();
}

/// The layer visit `v` runs.
pub fn visitLayer(mt: Meta, depth_t: usize, v: usize) usize {
    const cs: usize = mt.core_start;
    const n: usize = mt.coreLen();
    if (v < cs) return v;
    if (v < cs + depth_t * n) return cs + (v - cs) % n;
    return v - (depth_t - 1) * n;
}

/// The visit of layer `li` in pass `q` (q counts only inside the core).
pub fn visitOf(mt: Meta, depth_t: usize, q: usize, li: usize) usize {
    if (li < mt.core_start) return li;
    if (li < mt.core_end) return li + q * mt.coreLen();
    return li + (depth_t - 1) * mt.coreLen();
}

/// The layer whose picks visit `v`'s router input predicts for the expert prefetch, `lead` visits on; null past the
/// forward's last visit, or where that layer runs again before then (a core shorter than the lead): its pool would be
/// read ahead while a queued chain of an earlier visit of it may still read it.
pub fn prefetchLayer(mt: Meta, depth_t: usize, layers: usize, v: usize, lead: usize) ?usize {
    const t = v + lead;
    if (lead == 0 or t >= visits(mt, depth_t, layers)) return null;
    const j = visitLayer(mt, depth_t, t);
    for (v..t) |w| if (visitLayer(mt, depth_t, w) == j) return null;
    return j;
}

/// The launch's loop, as the flags or bundled auto-discovery set it (inference thread reads it at load).
pub var dir: ?[]const u8 = null;
pub var meta: ?Meta = null;
/// `--loop-depth`: 0 = not given (the bundled default of 2 when auto-loaded, else the export's trained passes).
pub var depth_flag: u8 = 0;
/// Whether `--loop <dir>` was explicitly given on the command line.
pub var explicit_dir: bool = false;
/// Whether `--no-loop` or `--loop off` disabled looping and bundled auto-discovery.
pub var no_loop: bool = false;
/// Whether `dir`/`meta` came from bundled adapter auto-discovery beside the executable.
pub var auto_loaded: bool = false;
var auto_probed = std.atomic.Value(bool).init(false);
var auto_mu: std.c.pthread_mutex_t = .{};
var auto_dir_buf: [std.fs.max_path_bytes]u8 = undefined;
/// Why `--loop` was refused, for the flag's error line.
pub var refused: []const u8 = "";

/// The depth this process runs: `--loop-depth`, else 1 for a control export, 2 for a bundled auto-loaded adapter,
/// else the trained passes; 1 without a loop.
pub fn depth() usize {
    const mt = meta orelse return 1;
    if (depth_flag != 0) return depth_flag;
    if (mt.control) return 1;
    if (auto_loaded) return @min(bundled_default_depth, mt.passes);
    return mt.passes;
}

/// Whether the forward runs anything but the stock layers: a pass past the first, or a control export's adapters.
pub fn active() bool {
    const mt = meta orelse return false;
    return depth() > 1 or mt.control;
}

/// The window rings a state holds past the backbone's: one per core layer for every pass past the first.
pub fn extraLayers() usize {
    const mt = meta orelse return 0;
    return (depth() - 1) * mt.coreLen();
}

/// `--loop <dir|off>`: reads and checks `loop.json` now, so a bad export stops the launch before anything loads.
/// Passing `off` disables looping and bundled auto-discovery.
pub fn applyDir(value: []const u8) bool {
    if (std.mem.eql(u8, value, "off")) return applyNoLoop(value);
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = std.heap.page_allocator;
    const json_path = std.fs.path.join(gpa, &.{ value, "loop.json" }) catch return false;
    defer gpa.free(json_path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, json_path, gpa, .limited(max_json_bytes)) catch {
        refused = "no readable loop.json in the directory";
        return false;
    };
    defer gpa.free(raw);
    meta = parseMeta(gpa, raw) catch |e| {
        refused = describe(e);
        return false;
    };
    dir = value;
    explicit_dir = true;
    no_loop = false;
    auto_loaded = false;
    return true;
}

/// `--no-loop`: disables looping and bundled adapter auto-discovery.
pub fn applyNoLoop(_: []const u8) bool {
    no_loop = true;
    explicit_dir = false;
    auto_loaded = false;
    dir = null;
    meta = null;
    return true;
}

/// Probes `exe_dir` for a bundled adapter (`adapters/r5a-000300`, fallback `loop-adapter`) when neither `--loop`,
/// `--no-loop`, nor `--loop-depth 1` was given. Returns true when a valid bundled export is auto-loaded.
pub fn tryAutoDiscoverIn(io: std.Io, gpa: std.mem.Allocator, exe_dir: []const u8, layers: usize) bool {
    if (explicit_dir or no_loop or depth_flag == 1 or meta != null) return false;
    for (bundled_subdirs) |sub| {
        const cand_dir = std.fmt.bufPrint(&auto_dir_buf, "{s}/{s}", .{ exe_dir, sub }) catch continue;
        const json_path = std.fs.path.join(gpa, &.{ cand_dir, "loop.json" }) catch continue;
        defer gpa.free(json_path);
        const raw = std.Io.Dir.cwd().readFileAlloc(io, json_path, gpa, .limited(max_json_bytes)) catch continue;
        defer gpa.free(raw);
        const parsed = parseMeta(gpa, raw) catch continue;
        if (layers > 0 and parsed.core_end > layers) continue;
        dir = cand_dir;
        meta = parsed;
        auto_loaded = true;
        return true;
    }
    return false;
}

/// Lazily probes the running executable's directory for a bundled loop adapter on first DeepSeek-V4.1 config parse.
pub fn ensureAutoDiscovered(layers: usize) void {
    if (comptime @import("builtin").is_test) return;
    if (explicit_dir or no_loop or depth_flag == 1 or meta != null or auto_probed.load(.acquire)) return;
    _ = std.c.pthread_mutex_lock(&auto_mu);
    defer _ = std.c.pthread_mutex_unlock(&auto_mu);
    if (explicit_dir or no_loop or depth_flag == 1 or meta != null or auto_probed.load(.acquire)) return;
    defer auto_probed.store(true, .release);
    const io = std.Io.Threaded.global_single_threaded.io();
    var ebuf: [std.fs.max_path_bytes]u8 = undefined;
    const n = std.process.executablePath(io, &ebuf) catch return;
    const exe_dir = std.fs.path.dirname(ebuf[0..n]) orelse return;
    _ = tryAutoDiscoverIn(io, std.heap.page_allocator, exe_dir, layers);
}

/// `--loop-depth T`: 1..max_depth.
pub fn applyDepth(value: []const u8) bool {
    const n = std.fmt.parseInt(u8, value, 10) catch return false;
    if (n < 1 or n > max_depth) return false;
    depth_flag = n;
    return true;
}

/// A loop flag that cannot run on a model of `layers` backbone layers, worded for the launch; null when it can.
pub fn refusal(layers: usize) ?[]const u8 {
    const mt = meta orelse return if (depth_flag > 1)
        "--loop-depth needs --loop <dir>"
    else if (cd_omega != 0 or cd_ref_given)
        "--loopcd-omega and --loopcd-ref need --loop <dir>"
    else
        null;
    if (mt.core_end > layers) return "--loop: the export's core runs past this model's layers";
    if (mt.control and depth() > 1) return "--loop: a control export runs at --loop-depth 1 only (its adapters are the T = 1 arm)";
    if (cd_omega != 0 and depth() < 2) return "--loopcd-omega acts between passes: it needs --loop-depth 2 or more";
    return null;
}

/// LoopCD-Hidden (`--loopcd-omega w`, `--loopcd-ref first|prev`), inference only: the coda reads
/// `rms_match(m + w (m - r), m)` in place of the last pass's output `m`, with `r` the first pass's output or the one
/// before the last, the RMS matched per (row, stream) over `dim`.
pub const CdRef = enum { first, prev };
pub const max_cd_omega = 4;
pub var cd_omega: f32 = 0;
pub var cd_ref: CdRef = .prev;
pub var cd_ref_given = false;

/// `--loopcd-omega w`: 0..max_cd_omega, read as f64 and rounded once, as the trainer's Python float reaches MLX.
pub fn applyCdOmega(value: []const u8) bool {
    const x = std.fmt.parseFloat(f64, value) catch return false;
    if (!std.math.isFinite(x) or x < 0 or x > max_cd_omega) return false;
    cd_omega = @floatCast(x);
    return true;
}

pub fn applyCdRef(value: []const u8) bool {
    cd_ref = std.meta.stringToEnum(CdRef, value) orelse return false;
    cd_ref_given = true;
    return true;
}

/// The pass (from 0) whose output LoopCD extrapolates from at `depth_t` passes; null where it is off (w 0, one pass).
pub fn cdRefPass(omega: f32, ref: CdRef, depth_t: usize) ?usize {
    if (omega == 0 or depth_t < 2) return null;
    return switch (ref) {
        .first => 0,
        .prev => depth_t - 2,
    };
}

/// Whether a forward's rows take LoopCD: a request's when it runs in thinking mode; a forward no request carries
/// (`sushi kld`, a warm) always, as it scores rows rather than serving a request.
pub fn cdApplies(thinking: bool, carries_request: bool) bool {
    return thinking or !carries_request;
}

/// Tests: LoopCD of one (row, stream) vector in f64, the reference the model's op is held to; `rms(x)` is
/// `sqrt(mean(x * x) + 1e-6)`.
pub fn cdReference(out: []f32, final: []const f32, ref: []const f32, omega: f32) void {
    const n: f64 = @floatFromInt(final.len);
    var sf: f64 = 0;
    var sh: f64 = 0;
    for (final, ref) |f, r| {
        const h = @as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r));
        sf += @as(f64, f) * f;
        sh += h * h;
    }
    const scale = @sqrt(sf / n + 1e-6) / @sqrt(sh / n + 1e-6);
    for (out, final, ref) |*o, f, r| o.* = @floatCast((@as(f64, f) + @as(f64, omega) * (@as(f64, f) - @as(f64, r))) * scale);
}

pub const Error = error{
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
    const control = if (o.get("control")) |v| (if (v == .bool) v.bool else return error.LoopMalformed) else false;
    const sha_v = o.get("entry_sha256") orelse return error.LoopMalformed;
    if (sha_v != .string or sha_v.string.len != 64) return error.LoopMalformed;
    var sha: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&sha, sha_v.string) catch return error.LoopMalformed;
    const ad = o.get("adapters") orelse return error.LoopMalformed;
    if (ad != .object) return error.LoopMalformed;
    return .{
        .core_start = cs,
        .core_end = ce,
        .passes = passes,
        .entry_rank = uint(o.get("entry_rank")) orelse return error.LoopMalformed,
        .dim = uint(o.get("hidden")) orelse return error.LoopMalformed,
        .hc = uint(o.get("hc_mult")) orelse return error.LoopMalformed,
        .lora_scale = @floatCast(scale),
        .round = round,
        .control = control,
        .entry_sha256 = sha,
        .has_core = ad.object.contains("core"),
        .has_coda = ad.object.contains("coda"),
    };
}

/// One pass's entry, F32 as stored: gs, gm `[hc, dim]`, a `[2 dim, r]`, b `[r, dim]`. `zero`: both gates are exactly zero,
/// so the entry is the anchor itself.
pub const Entry = struct {
    gs: []f32,
    gm: []f32,
    a: []f32,
    b: []f32,
    zero: bool,
};

/// A whole export: the checked meta, the entries of passes 1..passes-1, and the two adapters.
pub const Export = struct {
    gpa: std.mem.Allocator,
    meta: Meta,
    entries: []Entry,
    core: ?lora.Adapter = null,
    coda: ?lora.Adapter = null,

    pub fn deinit(self: *Export) void {
        for (self.entries) |e| for ([_][]f32{ e.gs, e.gm, e.a, e.b }) |t| self.gpa.free(t);
        self.gpa.free(self.entries);
        if (self.core) |*c| c.deinit();
        if (self.coda) |*c| c.deinit();
        self.* = undefined;
    }

    /// What a stored state computed under this export at `depth_t` is keyed by (the prefix cache's namespace).
    pub fn digest(self: *const Export, depth_t: usize) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("sushi-dsv41-loop-v1\x00");
        h.update(&self.meta.entry_sha256);
        for ([_]?lora.Adapter{ self.core, self.coda }) |a| if (a) |x| h.update(&x.sha256);
        h.update(std.mem.asBytes(&self.meta.lora_scale));
        h.update(@tagName(self.meta.round));
        const d: u32 = @intCast(depth_t);
        h.update(std.mem.asBytes(&d));
        var out: [32]u8 = undefined;
        h.final(&out);
        return std.mem.readInt(u64, out[0..8], .little) | 1;
    }
};

/// Reads the export in `dir_path` against the model's adapter geometry.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir_path: []const u8, geom: lora.Geometry) !Export {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return error.LoopMalformed;
    defer d.close(io);
    const raw = d.readFileAlloc(io, "loop.json", gpa, .limited(max_json_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopMalformed,
    };
    defer gpa.free(raw);
    const mt = try parseMeta(gpa, raw);
    const payload = d.readFileAlloc(io, "entry.safetensors", gpa, .limited(max_entry_bytes)) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.LoopEntryMissing,
    };
    defer gpa.free(payload);
    var ex: Export = .{ .gpa = gpa, .meta = mt, .entries = try parseEntries(gpa, mt, payload) };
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
pub fn checkAdapters(ex: *const Export) Error!void {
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
    const shapes = [4][2]usize{ .{ mt.hc, D }, .{ mt.hc, D }, .{ 2 * D, mt.entry_rank }, .{ mt.entry_rank, D } };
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
    const bytes = shape[0] * shape[1] * 4;
    if (lo > hi or hi > data.len or hi - lo != bytes) return error.LoopEntryShape;
    const dst = try gpa.alloc(f32, shape[0] * shape[1]);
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
    const json = try std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"core\":[{d},{d}],\"passes\":{d},\"entry_rank\":{d},\"hidden\":{d},\"hc_mult\":{d},\"lora_rank\":2,\"lora_scale\":3.0,\"lora_round\":\"trainer\",\"control\":false,\"entry_sha256\":\"{s}\",\"adapters\":{{{s}}}}}", .{ format, core[0], core[1], passes, r, dim, hc, &hex, extra });
    return .{ .json = json, .entry = entry };
}

test "dsv41 loop: an export's meta and entries parse, a zero gate pair is flagged, and the trained slot is clamped" {
    const a = testing.allocator;
    const f = try fakeLoop(a, .{ 6, 8 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(a);
    const mt = try parseMeta(a, f.json);
    try testing.expect(mt.core_start == 6 and mt.core_end == 8 and mt.passes == 3 and mt.coreLen() == 2);
    try testing.expect(mt.round == .trainer and mt.lora_scale == 3.0 and !mt.control and !mt.has_core);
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
        .{ .from = "\"lora_scale\":3.0", .to = "\"lora_scale\":-1", .err = error.LoopScale },
        .{ .from = "\"control\":false", .to = "\"control\":0", .err = error.LoopMalformed },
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
    // A NaN with its checksum restamped.
    std.mem.writeInt(u32, bad[bad.len - 4 ..][0..4], 0x7fc00000, .little);
    var m2 = mt;
    std.crypto.hash.sha2.Sha256.hash(bad, &m2.entry_sha256, .{});
    try testing.expectError(error.LoopEntryNonFinite, parseEntries(a, m2, bad));
}

test "dsv41 loop: the flags set the depth, a control export runs at T = 1 only, and the rings follow the depth" {
    const was = .{ dir, meta, depth_flag, explicit_dir, no_loop, auto_loaded };
    defer {
        dir = was[0];
        meta = was[1];
        depth_flag = was[2];
        explicit_dir = was[3];
        no_loop = was[4];
        auto_loaded = was[5];
    }
    dir = null;
    meta = null;
    depth_flag = 0;
    explicit_dir = false;
    no_loop = false;
    auto_loaded = false;
    try testing.expect(!active() and depth() == 1 and extraLayers() == 0 and refusal(40) == null);
    try testing.expect(applyDepth("3") and !applyDepth("0") and !applyDepth("9") and !applyDepth("x"));
    try testing.expectEqualStrings("--loop-depth needs --loop <dir>", refusal(40).?);
    const f = try fakeLoop(testing.allocator, .{ 24, 32 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(testing.allocator);
    meta = try parseMeta(testing.allocator, f.json);
    try testing.expect(active() and depth() == 3 and extraLayers() == 16 and refusal(40) == null);
    try testing.expect(refusal(30) != null);
    depth_flag = 0;
    try testing.expect(depth() == 3);
    depth_flag = 1;
    try testing.expect(!active() and extraLayers() == 0);
    meta.?.control = true;
    try testing.expect(active() and refusal(40) == null);
    depth_flag = 2;
    try testing.expect(refusal(40) != null);
    depth_flag = 0;
    try testing.expect(depth() == 1 and refusal(40) == null);
}

test "dsv41 loop: DSpark rounds that give rows back leave every pass's window ring as one-row steps leave it" {
    // The state's window rings as `dsv41_model` addresses them: pass q's ring of core layer j at `passRing`,
    // `ringRows` rows, a position at `ringSlot`. A round writes its rows into every pass's ring and a verify that keeps
    // fewer moves only the position (`finishVerify`). Each row a round runs must read, in each pass's ring, its own
    // pass's rows: the kept history before the round and the round's own rows up to itself.
    const cfg = @import("dsv41_config.zig");
    const c = try cfg.parseText(cfg.release_config);
    const mt: Meta = .{ .core_start = 24, .core_end = 32, .passes = 3, .entry_rank = 64, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const a = testing.allocator;
    const depth_t = max_depth;
    const window: usize = c.window;
    const cap: usize = c.ringRows(true);
    const rings = c.layers + (depth_t - 1) * mt.coreLen();
    const max_pos = 4096;
    const Row = struct { pos: usize = std.math.maxInt(usize), pass: usize = 0, tag: u32 = 0 };
    const slots = try a.alloc(Row, rings * cap);
    defer a.free(slots);
    @memset(slots, .{});
    const kept = try a.alloc(u32, depth_t * max_pos);
    defer a.free(kept);
    const Sim = struct {
        fn write(s: []Row, mt_: Meta, layers: usize, cap_: usize, q: usize, p0: usize, n: usize, tag: u32) void {
            // `Ring.write`: of a chunk of n rows only the last `cap` survive.
            const first = p0 + n - @min(n, cap_);
            for (0..mt_.coreLen()) |j| for (first..p0 + n) |p| {
                s[passRing(mt_, layers, q, j) * cap_ + cfg.ringSlot(cap_, p)] = .{ .pos = p, .pass = q, .tag = tag + @as(u32, @intCast(p - p0)) };
            };
        }
    };
    var rng = std.Random.DefaultPrng.init(0x5eed);
    const r = rng.random();
    var n: usize = 300;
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
                const got = slots[passRing(mt, c.layers, q, j) * cap + cfg.ringSlot(cap, p)];
                const want: u32 = if (p >= n) tag + @as(u32, @intCast(p - n)) else kept[q * max_pos + p];
                try testing.expect(got.pos == p and got.pass == q and got.tag == want);
            };
            for (0..keep) |i| kept[q * max_pos + n + i] = tag + @as(u32, @intCast(i));
        }
        n += keep;
    }
    // Every pass past the first has rings of its own, after the backbone's.
    for (1..depth_t) |q| for (0..mt.coreLen()) |j| {
        const at = passRing(mt, c.layers, q, j);
        try testing.expect(at >= c.layers and at < rings);
        for (0..q) |q0| for (0..mt.coreLen()) |j0| try testing.expect(passRing(mt, c.layers, q0, j0) != at);
    };
}

test "dsv41 loop: LoopCD's flags take w in 0..4 and first or prev, need --loop and two passes, and pick the reference pass" {
    const was = .{ dir, meta, depth_flag, cd_omega, cd_ref, cd_ref_given };
    defer {
        dir = was[0];
        meta = was[1];
        depth_flag = was[2];
        cd_omega = was[3];
        cd_ref = was[4];
        cd_ref_given = was[5];
    }
    dir = null;
    meta = null;
    depth_flag = 0;
    cd_omega = 0;
    cd_ref = .prev;
    cd_ref_given = false;
    try testing.expect(refusal(40) == null);
    for ([_][]const u8{ "-0.1", "4.5", "nan", "inf", "x", "" }) |bad| try testing.expect(!applyCdOmega(bad));
    try testing.expect(!applyCdRef("last") and !applyCdRef("") and cd_omega == 0 and refusal(40) == null);
    try testing.expect(applyCdOmega("0.1"));
    try testing.expectEqual(@as(f32, @floatCast(@as(f64, 0.1))), cd_omega);
    try testing.expectEqualStrings("--loopcd-omega and --loopcd-ref need --loop <dir>", refusal(40).?);
    cd_omega = 0;
    try testing.expect(applyCdRef("first") and cd_ref == .first);
    try testing.expect(refusal(40) != null);
    const f = try fakeLoop(testing.allocator, .{ 24, 32 }, 3, 4, 8, 2, 0.5, "");
    defer f.deinit(testing.allocator);
    meta = try parseMeta(testing.allocator, f.json);
    try testing.expect(applyCdOmega("0.25") and cd_omega == 0.25 and refusal(40) == null);
    depth_flag = 1;
    try testing.expectEqualStrings("--loopcd-omega acts between passes: it needs --loop-depth 2 or more", refusal(40).?);
    try testing.expect(applyCdOmega("0") and refusal(40) == null);
    // The reference pass: the first, or the one before the last; none at w 0 or one pass.
    try testing.expectEqual(@as(?usize, 0), cdRefPass(0.25, .first, 3));
    for ([_]usize{ 2, 3, 4 }) |t| try testing.expectEqual(@as(?usize, t - 2), cdRefPass(0.15, .prev, t));
    try testing.expect(cdRefPass(0, .prev, 3) == null and cdRefPass(0.25, .first, 1) == null);
    // A direct request runs the plain loop; a thinking one and a forward no request carries take LoopCD.
    try testing.expect(cdApplies(true, true) and !cdApplies(false, true) and cdApplies(false, false));
}

test "dsv41 loop: a forward visits the prelude, the core once a pass and the coda in order, and the prefetch targets the visit `lead` on, never a layer that runs again before it" {
    const mt: Meta = .{ .core_start = 24, .core_end = 36, .passes = 3, .entry_rank = 128, .dim = 5120, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = true, .has_coda = true };
    const layers = 40;
    for (1..max_depth + 1) |t| {
        // The visits as `runLayers` makes them: prelude, the core t times, the coda.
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
        try testing.expectEqual(n, visits(mt, t, layers));
        for (order[0..n], 0..) |li, v| try testing.expectEqual(li, visitLayer(mt, t, v));
        // visitOf numbers each (pass, layer) as runLayers reaches it.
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
            const got = prefetchLayer(mt, t, layers, w, lead);
            if (w + lead >= n) {
                try testing.expect(got == null);
                continue;
            }
            // The core (12) is longer than every lead here: the target is always the visit `lead` on.
            try testing.expectEqual(@as(?usize, order[w + lead]), got);
            // One pass: the stock rule, layer li + lead while it is a layer.
            if (t == 1) try testing.expectEqual(@as(?usize, w + lead), got);
        };
    }
    try testing.expect(prefetchLayer(mt, 2, layers, 10, 0) == null);
    // Depth 2: the core's last layers predict the second pass's first, the second pass's last the coda's.
    try testing.expectEqual(@as(?usize, 24), prefetchLayer(mt, 2, layers, visitOf(mt, 2, 0, 33), 3));
    try testing.expectEqual(@as(?usize, 37), prefetchLayer(mt, 2, layers, visitOf(mt, 2, 1, 34), 3));
    // A core of two layers under a lead of three: the target layer runs again before its visit, so none is read ahead.
    const short: Meta = .{ .core_start = 6, .core_end = 8, .passes = 3, .entry_rank = 4, .dim = 8, .hc = 4, .lora_scale = 2, .round = .trainer, .control = false, .entry_sha256 = @splat(0), .has_core = false, .has_coda = false };
    try testing.expectEqual(@as(usize, 12), visits(short, 3, 8));
    // Visits 0..5 are the prelude, 6..11 the core 6, 7 three times.
    const want = [12]?usize{ 3, 4, 5, 6, 7, null, null, null, null, null, null, null };
    for (want, 0..) |j, w| try testing.expectEqual(j, prefetchLayer(short, 3, 8, w, 3));
}

test "dsv41 loop: the LoopCD reference extrapolates past the last pass and keeps its RMS, and is the last pass at w 0" {
    const final = [_]f32{ 3, 4 };
    const ref = [_]f32{ 1, 2 };
    var out: [2]f32 = undefined;
    cdReference(&out, &final, &ref, 0.5);
    // h = [4, 5], scaled by rms(final) / rms(h) = sqrt(12.5 + 1e-6) / sqrt(20.5 + 1e-6).
    const s = @sqrt(12.5 + 1e-6) / @sqrt(20.5 + 1e-6);
    try testing.expectApproxEqRel(@as(f32, @floatCast(4 * s)), out[0], 1e-6);
    try testing.expectApproxEqRel(@as(f32, @floatCast(5 * s)), out[1], 1e-6);
    var rng = std.Random.DefaultPrng.init(7);
    var fv: [64]f32 = undefined;
    var rv: [64]f32 = undefined;
    for (&fv, &rv) |*a, *b| {
        a.* = rng.random().floatNorm(f32) * 3;
        b.* = a.* + rng.random().floatNorm(f32);
    }
    var o: [64]f32 = undefined;
    cdReference(&o, &fv, &rv, 0);
    try testing.expectEqualSlices(f32, &fv, &o);
    cdReference(&o, &fv, &rv, 0.25);
    var so: f64 = 0;
    var sf: f64 = 0;
    for (o, fv) |a, b| {
        so += @as(f64, a) * a;
        sf += @as(f64, b) * b;
    }
    try testing.expectApproxEqRel(sf, so, 1e-5);
    // Along h = final + w (final - ref): every element's ratio to h is the one scale.
    const k = o[0] / (fv[0] + 0.25 * (fv[0] - rv[0]));
    for (o, fv, rv) |a, b, c| try testing.expectApproxEqRel(k * (b + 0.25 * (b - c)), a, 1e-4);
}

test "dsv41 loop: bundled adapter auto-discovery finds adapters/r5a-000300 or loop-adapter at depth 2, and --no-loop / --loop off / --loop-depth 1 / explicit --loop override it" {
    const a = testing.allocator;
    const io = testing.io;
    const was = .{ dir, meta, depth_flag, explicit_dir, no_loop, auto_loaded };
    defer {
        dir = was[0];
        meta = was[1];
        depth_flag = was[2];
        explicit_dir = was[3];
        no_loop = was[4];
        auto_loaded = was[5];
    }
    const reset = struct {
        fn run() void {
            dir = null;
            meta = null;
            depth_flag = 0;
            explicit_dir = false;
            no_loop = false;
            auto_loaded = false;
        }
    }.run;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const f = try fakeLoop(a, .{ 24, 36 }, 3, 4, 5120, 128, 0.5, "");
    defer f.deinit(a);

    // No bundled dir: nothing auto-loaded.
    reset();
    try testing.expect(!tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(meta == null and !auto_loaded and !active());

    // Fallback `<exe-dir>/loop-adapter` works when `adapters/r5a-000300` is absent.
    try tmp.dir.createDirPath(io, "loop-adapter");
    try tmp.dir.writeFile(io, .{ .sub_path = "loop-adapter/loop.json", .data = f.json });
    reset();
    try testing.expect(tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(auto_loaded and active() and depth() == 2 and extraLayers() == 12);
    try testing.expect(std.mem.endsWith(u8, dir.?, "/loop-adapter"));

    // Primary `<exe-dir>/adapters/r5a-000300` takes precedence over fallback `loop-adapter`.
    try tmp.dir.createDirPath(io, "adapters/r5a-000300");
    try tmp.dir.writeFile(io, .{ .sub_path = "adapters/r5a-000300/loop.json", .data = f.json });
    reset();
    try testing.expect(tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(auto_loaded and active() and depth() == 2 and extraLayers() == 12);
    try testing.expect(std.mem.endsWith(u8, dir.?, "/adapters/r5a-000300"));

    // `--loop-depth 3` overrides the bundled default of 2 when auto-discovered.
    reset();
    try testing.expect(applyDepth("3"));
    try testing.expect(tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(auto_loaded and depth() == 3 and extraLayers() == 24);

    // `--no-loop` suppresses auto-discovery.
    reset();
    try testing.expect(applyNoLoop(""));
    try testing.expect(!tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(meta == null and !active() and refusal(40) == null);

    // `--loop off` suppresses auto-discovery.
    reset();
    try testing.expect(applyDir("off"));
    try testing.expect(!tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(meta == null and !active() and refusal(40) == null);

    // `--loop-depth 1` suppresses auto-discovery and is not refused.
    reset();
    try testing.expect(applyDepth("1"));
    try testing.expect(!tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(meta == null and !active() and refusal(40) == null);

    // Explicit `--loop <dir>` overrides bundled auto-discovery and uses trained passes (3).
    try tmp.dir.createDirPath(io, "custom-loop");
    try tmp.dir.writeFile(io, .{ .sub_path = "custom-loop/loop.json", .data = f.json });
    const custom_dir = try std.fs.path.join(a, &.{ root, "custom-loop" });
    defer a.free(custom_dir);
    reset();
    try testing.expect(applyDir(custom_dir));
    try testing.expect(!tryAutoDiscoverIn(io, a, root, 40));
    try testing.expect(!auto_loaded and explicit_dir and depth() == 3 and std.mem.eql(u8, dir.?, custom_dir));
}
