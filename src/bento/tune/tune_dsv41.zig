//! DeepSeek-V4.1 E2E tune architecture adapter (ONE ARCH = ONE FILE).
//!
//! Owned exclusively by Slice 3 (`tune-dsv41-arch`).
//! To drop DSv4.1 from `bento tune`, delete this file and remove its registration line
//! in `root.zig`, `tune_trainer.zig`, and `build.zig`.
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const types = @import("tune_types.zig");

const host = @import("tensor_host");
const Config = host.dsv41_config.Config;
const eng = host.dsv41_engram;
const st = @import("../core/safetensors.zig");
const exl3 = @import("sushi_trellis");
const format = exl3.format;
const tune = @import("tune_ops.zig");
const tune_nax = @import("tune_nax.zig");
const Ops = tune.Ops;
const Pool = @import("../core/pool.zig").Pool;
const metal = @import("../core/metal_ctx.zig");
const Bytes = []const u8;
const Buf = types.ParamBuf;
const Arena = std.heap.ArenaAllocator;
const GiB = 1 << 30;

fn eq(x: Bytes, y: Bytes) bool {
    return std.mem.eql(u8, x, y);
}
fn fl(i: usize) f32 {
    return @floatFromInt(i);
}
fn zeros(a: A, n: usize) ![]f32 {
    const v = try a.alloc(f32, n);
    @memset(v, 0);
    return v;
}
fn bf(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
fn roundB(v: f32) f32 {
    return bf(pack.bf16FromF32(v));
}
fn half(v: f32) f32 {
    return @floatCast(@as(f16, @floatCast(v)));
}
fn fp8(v: u8) f32 {
    const e = (v >> 3) & 15;
    const mag = fl((v & 7) + @as(usize, if (e == 0) 0 else 8)) * @exp2(fl(@max(e, 1)) - 10);
    return if (v >= 128) -mag else mag;
}
fn size(shape: []const usize) !usize {
    var n: usize = 1;
    for (shape) |d| {
        if (d == 0) return error.ShapeMismatch;
        n = try std.math.mul(usize, n, d);
    }
    return n;
}
const Shard = struct { file: std.Io.File, len: usize, tuned: bool = false, tile_order: ?Bytes = null };
const Tensor = struct {
    name: Bytes,
    dt: Bytes,
    shape: []const usize,
    shard: *Shard,
    offset: u64,
    len: usize,
    raw: ?Bytes = null,
    gpu: ?metal.metal.Buffer = null,
    fn check(t: *Tensor, dt: Bytes, shape: []const usize) !void {
        if (!eq(t.dt, dt)) return error.DtypeMismatch;
        if (!std.mem.eql(usize, t.shape, shape)) return error.ShapeMismatch;
        const width: usize = if (eq(dt, "F32") or eq(dt, "U32")) 4 else if (eq(dt, "BF16") or eq(dt, "F16") or eq(dt, "U16")) 2 else 1;
        if (try std.math.mul(usize, try size(shape), width) != t.len) return error.ShapeMismatch;
    }
    fn read(t: *Tensor, a: A, io: std.Io, offset: usize, len: usize) !Bytes {
        if (t.raw) |raw| return raw[offset..][0..len];
        const buf = try a.alignedAlloc(u8, .@"4", len);
        errdefer a.free(buf);
        try pack.readAllChunked(t.shard.file, io, buf, t.offset + offset, pack.read_chunk);
        return buf;
    }
    fn pin(t: *Tensor, m: *Model) !Bytes {
        t.raw = try t.read(m.alloc(), m.io, 0, t.len);
        return t.raw.?;
    }
    fn pinMetal(t: *Tensor, m: *Model) !Bytes {
        if (t.raw) |raw| return raw;
        if (m.ctx != null and t.len > 0) {
            const buf = try m.allocPinnedMetal(t.len);
            const dst = buf.bytes()[0..t.len];
            // Avoid polluting macOS BSD buffer cache with 180 GB of duplicate file pages
            // when reading shards directly into wired Metal unified memory.
            if (comptime @import("builtin").os.tag == .macos) {
                _ = std.c.fcntl(t.shard.file.handle, std.c.F.NOCACHE, @as(c_int, 1));
            }
            defer if (comptime @import("builtin").os.tag == .macos) {
                _ = std.c.fcntl(t.shard.file.handle, std.c.F.NOCACHE, @as(c_int, 0));
            };
            try pack.readAllChunked(t.shard.file, m.io, dst, t.offset, pack.read_chunk);
            t.raw = dst;
            t.gpu = buf;
            return dst;
        }
        return t.pin(m);
    }
    fn at(t: *const Tensor, i: usize) f32 {
        const raw = t.raw.?;
        if (eq(t.dt, "F32")) return @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        const v = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
        return if (eq(t.dt, "F16")) format.f16BitsToF32(v) else bf(v);
    }
};
const Index = std.StringHashMapUnmanaged(*Tensor);
fn indexFiles(m: *Model, dir: std.Io.Dir, teacher: bool) !Index {
    const a = m.alloc();
    var tmp = Arena.init(m.a);
    defer tmp.deinit();
    const ta = tmp.allocator();
    const bytes = try dir.readFileAlloc(m.io, "model.safetensors.index.json", ta, .limited(128 << 20));
    const json = try std.json.parseFromSliceLeaky(std.json.Value, ta, bytes, .{});
    if (json != .object) return error.InvalidIndex;
    const map = json.object.get("weight_map") orelse return error.InvalidIndex;
    if (map != .object) return error.InvalidIndex;
    var index: Index = .empty;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    var it = map.object.iterator();
    while (it.next()) |item| {
        if (teacher and !eq(item.key_ptr.*, "head.weight")) continue;
        if (item.value_ptr.* != .string) return error.InvalidIndex;
        const name = item.value_ptr.string;
        if (!eq(std.fs.path.basename(name), name) or !std.mem.endsWith(u8, name, ".safetensors")) return error.InvalidIndex;
        if ((try seen.getOrPut(ta, name)).found_existing) continue;
        const shard = try a.create(Shard);
        try m.shards.ensureUnusedCapacity(a, 1);
        shard.* = .{ .file = try dir.openFile(m.io, name, .{}), .len = 0 };
        m.shards.appendAssumeCapacity(shard);
        shard.len = try shard.file.length(m.io);
        if (shard.len < 8) return error.TruncatedSafetensors;
        // Only the header is touched. Keep offsets, never slices into this mapping.
        const view = try std.posix.mmap(null, shard.len, .{ .READ = true }, .{ .TYPE = .SHARED }, shard.file.handle, 0);
        defer std.posix.munmap(view);
        if (std.mem.readInt(u64, view[0..8], .little) > 128 << 20) return error.InvalidIndex;
        var file = try st.parse(m.a, view);
        defer file.deinit(m.a);
        if (file.metadata.get("tile_order")) |to| shard.tile_order = try a.dupe(u8, to);
        var ti = file.tensors.iterator();
        while (ti.next()) |entry| {
            const k = entry.key_ptr.*;
            if (teacher and !eq(k, "head.weight")) continue;
            const owner = map.object.get(k) orelse continue;
            if (owner != .string or !eq(owner.string, name)) continue;
            const v = entry.value_ptr.*;
            const t = try a.create(Tensor);
            t.* = .{ .name = try a.dupe(u8, k), .dt = try a.dupe(u8, v.dtype), .shape = try a.dupe(usize, v.shape), .shard = shard, .offset = @intFromPtr(v.bytes.ptr) - @intFromPtr(view.ptr), .len = v.bytes.len };
            try index.put(a, t.name, t);
        }
    }
    return index;
}

test "tune dsv41: pair1-w18-v3 cannot use legacy PAIR1 tune kernels" {
    var tensor = Tensor{ .name = "gate_proj.trellis", .dt = "U16", .shape = &.{ 2, 8, 8, 48 }, .shard = undefined, .offset = 0, .len = 2 * 8 * 8 * 48 * 2 };
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w18, .table = exl3.codebook_tables.indexOf("pair1-w18-v3") };
    try expectError(error.UnsupportedCodebook, Model.validateCodes(.{ .input = 128, .output = 128, .groups = 2, .codes = &tensor, .dec = dec }, true));
}

const Weight = struct {
    t: *Tensor,
    param: ?usize = null,
    offset: usize = 0,
    group: ?usize = null,
    gi: usize = 0,
    first: usize = 0,
    width: usize = 0,
    unit: usize,
    fn coverage(w: Weight, m: *Model, i: usize) f32 {
        return if (w.width == 0) 1 else m.keep[w.unit * m.c.experts + w.first + i / w.width];
    }
    fn unfolded(w: Weight, m: *Model, p: []const Buf, i: usize) f32 {
        const b = w.t.at(i);
        const idx = w.param orelse return b;
        if (w.coverage(m, i) == 0) return b;
        const delta = p[idx].data[w.offset + i];
        return if (m.specs.items[idx].group == .router) b + delta else b * (1 + delta);
    }
    fn value(w: Weight, m: *Model, p: []const Buf, i: usize) f32 {
        var v = w.unfolded(m, p, i);
        if (w.group) |idx| v *= p[idx].data[w.gi];
        if (m.smooth) return v;
        if (eq(w.t.dt, "F16")) return half(v);
        if (eq(w.t.dt, "BF16")) return roundB(v);
        return v;
    }
};
const Bank = struct {
    input: usize,
    output: usize,
    groups: usize,
    order: format.TileOrder = .pack,
    dense: []const f32 = &.{},
    codes: ?*Tensor = null,
    full_precision: bool = false,
    cached: ?[]f16 = null,
    cached_gpu: ?tune.Bound = null,
    dec: format.Decode = undefined,
    su: Weight = undefined,
    sv: Weight = undefined,
    fn codesSpec(b: Bank, m: *Model, a: A, g: usize, count: usize) !tune.Codes {
        const t = b.codes.?;
        const bytes = t.len / b.groups;
        const off = g * bytes;
        const len = count * bytes;
        const start = if (t.raw == null) std.Io.Timestamp.now(m.io, .awake) else null;
        const raw = try t.read(a, m.io, off, len);
        if (start) |then| m.codes_wait_s += elapsed(m.io, then);
        const words = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(raw)));
        const n = t.shape[t.shape.len - 1];
        const bank = tune.Bank{
            .experts = count,
            .it = b.input / 16,
            .ot = b.output / 16,
            .n = n,
            .order = if (b.order == .pair_major) .pair_major else .pack,
            .window = b.dec.window,
            .table = b.dec.table,
        };
        const codebook: tune.Codebook = switch (b.dec.codebook) {
            .pair1 => .pair1,
            .spec1 => .spec1,
            else => return error.UnsupportedCodebook,
        };
        const bound: ?tune.Bound = if (t.gpu) |buf| .{ .buffer = buf, .offset = off } else null;
        return .{ .words = words, .bank = bank, .codebook = codebook, .bound = bound };
    }
    fn codesSpecIndexed(b: Bank, m: *Model, a: A, expert_ids: []const u32) !tune.Codes {
        const t = b.codes.?;
        const bytes = t.len / b.groups;
        const n = t.shape[t.shape.len - 1];
        const bank = tune.Bank{
            .experts = expert_ids.len,
            .it = b.input / 16,
            .ot = b.output / 16,
            .n = n,
            .order = if (b.order == .pair_major) .pair_major else .pack,
            .window = b.dec.window,
            .table = b.dec.table,
        };
        const codebook: tune.Codebook = switch (b.dec.codebook) {
            .pair1 => .pair1,
            .spec1 => .spec1,
            else => return error.UnsupportedCodebook,
        };
        if (t.raw) |raw| {
            const words = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(raw)));
            const bound: ?tune.Bound = if (t.gpu) |buf| .{ .buffer = buf, .offset = 0 } else null;
            return .{ .words = words, .bank = bank, .codebook = codebook, .bound = bound, .expert_ids = expert_ids };
        }
        // Disk-streaming fallback: read only the active experts sequentially into a compact buffer.
        const buf = try a.alignedAlloc(u8, .@"4", expert_ids.len * bytes);
        const start = std.Io.Timestamp.now(m.io, .awake);
        for (expert_ids, 0..) |le, slot| {
            try pack.readAllChunked(t.shard.file, m.io, buf[slot * bytes ..][0..bytes], t.offset + @as(u64, le) * bytes, pack.read_chunk);
        }
        m.codes_wait_s += elapsed(m.io, start);
        const words = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(buf)));
        return .{ .words = words, .bank = bank, .codebook = codebook, .bound = null, .expert_ids = null };
    }
    fn decode(b: Bank, m: *Model, a: A, g: usize, count: usize) ![]f16 {
        if (b.cached) |inner| return inner;
        const spec = try b.codesSpec(m, a, g, count);
        const y = try a.alloc(f16, count * b.input * b.output);
        switch (spec.codebook) {
            .pair1 => try m.ops.decodePair1Inner(spec.words, y, spec.bank),
            .spec1 => try m.ops.decodeSpec1Inner(spec.words, y, spec.bank),
        }
        return y;
    }
};
const HC = struct { matrix: []const f32, scale: Weight, base: Weight };
const Group = struct { first: usize, n: usize, banks: [3]Bank };
const Layer = struct {
    norms: [2]Weight,
    hc: [2]HC,
    sink: Weight,
    qn: Weight,
    kn: Weight,
    qa: Bank,
    qb: Bank,
    kv: Bank,
    oa: Bank,
    ob: Bank,
    cn: Weight = undefined,
    ckv: Bank = undefined,
    cgate: Bank = undefined,
    iq: Bank = undefined,
    ik: Bank = undefined,
    ip: Bank = undefined,
    ikn: Weight = undefined,
    router: Weight,
    router_f32: []f32 = &.{},
    router_f32_gpu: ?tune.Bound = null,
    bias: []const f32,
    bias_gpu: ?tune.Bound = null,
    shared: [3]Bank,
    groups: []Group,
    expert_base_f16: [6]?tune.Bound = @splat(null),
    expert_gids: []u32 = &.{},
    expert_gids_gpu: ?tune.Bound = null,
    expert_all_pinned: bool = false,
    en: ?Bank = null,
    qk: []f32 = &.{},
};
const Prof = struct {
    enabled: bool = false,
    embed: f64 = 0,
    roundb: f64 = 0,
    norm_fwd: f64 = 0,
    norm_bwd: f64 = 0,
    linear_fwd: f64 = 0,
    linear_bwd: f64 = 0,
    collapse_fwd: f64 = 0,
    collapse_bwd: f64 = 0,
    expand_fwd: f64 = 0,
    expand_bwd: f64 = 0,
    mix_fwd: f64 = 0,
    mix_bwd: f64 = 0,
    gate_fwd: f64 = 0,
    gate_bwd: f64 = 0,
    rope_fwd: f64 = 0,
    rope_bwd: f64 = 0,
    select: f64 = 0,
    attn_fwd: f64 = 0,
    attn_bwd: f64 = 0,
    router_fwd: f64 = 0,
    router_bwd: f64 = 0,
    experts_fwd: f64 = 0,
    experts_bwd: f64 = 0,
    experts_chunks: usize = 0,
    head: f64 = 0,

    fn now(self: Prof, io: std.Io) std.Io.Timestamp {
        return if (self.enabled) std.Io.Timestamp.now(io, .awake) else .{ .nanoseconds = 0 };
    }
    fn add(self: Prof, io: std.Io, t0: std.Io.Timestamp, dst: *f64) void {
        if (self.enabled) dst.* += elapsed(io, t0);
    }
    fn dump(self: Prof, stage: types.StageTimes) void {
        if (!self.enabled) return;
        std.debug.print(
            \\=== bento tune PER-OP PROFILE (1 runBatch) ===
            \\  stage: fwd={d:.3}s  head={d:.3}s  bwd={d:.3}s  total={d:.3}s
            \\  embed={d:.3}s  roundB={d:.3}s
            \\  norm:     fwd={d:.3}s  bwd={d:.3}s
            \\  linear:   fwd={d:.3}s  bwd={d:.3}s
            \\  collapse: fwd={d:.3}s  bwd={d:.3}s
            \\  expand:   fwd={d:.3}s  bwd={d:.3}s
            \\  mix:      fwd={d:.3}s  bwd={d:.3}s
            \\  gate:     fwd={d:.3}s  bwd={d:.3}s
            \\  rope:     fwd={d:.3}s  bwd={d:.3}s
            \\  select:   {d:.3}s
            \\  attn:     fwd={d:.3}s  bwd={d:.3}s
            \\  router:   fwd={d:.3}s  bwd={d:.3}s
            \\  experts:  fwd={d:.3}s  bwd={d:.3}s  (chunks={d})
            \\  head:     {d:.3}s
            \\==============================================
            \\
        , .{
            stage.forward_s, stage.head_s,     stage.backward_s,  stage.forward_s + stage.head_s + stage.backward_s,
            self.embed,      self.roundb,      self.norm_fwd,     self.norm_bwd,
            self.linear_fwd, self.linear_bwd,  self.collapse_fwd, self.collapse_bwd,
            self.expand_fwd, self.expand_bwd,  self.mix_fwd,      self.mix_bwd,
            self.gate_fwd,   self.gate_bwd,    self.rope_fwd,     self.rope_bwd,
            self.select,     self.attn_fwd,    self.attn_bwd,     self.router_fwd,
            self.router_bwd, self.experts_fwd, self.experts_bwd,  self.experts_chunks,
            self.head,
        });
    }
};
const PinnedMetal = struct { buf: metal.metal.Buffer, cap: usize };
var test_metal_ws_queries: std.atomic.Value(usize) = std.atomic.Value(usize).init(0);

fn queryGpuWorkingSet(ctx: ?*metal.Ctx) usize {
    if (ctx == null) return 0;
    if (@import("build_options").test_seams) _ = test_metal_ws_queries.fetchAdd(1, .monotonic);
    return host.metal.Device.recommendedMaxWorkingSetSize();
}

const Model = struct {
    a: A,
    io: std.Io,
    arena: Arena,
    c: Config,
    expert_tile_order: format.TileOrder = .pack,
    // Test the continuous function differentiated by straight-through rounding.
    smooth: bool = false,
    prof: Prof = .{},
    mask: types.GroupMask,
    ops: Ops,
    ctx: ?*metal.Ctx = null,
    gpu_working_set_bytes: usize = 0,
    nax_max_rows: usize = 8192,
    slice_target_rows: usize = 8192,
    layer_arena: ?*metal.UnifiedArena = null,
    batch_arena: ?*metal.UnifiedArena = null,
    scratch_arena: ?*metal.UnifiedArena = null,
    metal_bufs: std.ArrayList(PinnedMetal) = .empty,
    owns_ctx: bool = true,
    index: Index = .empty,
    shards: std.ArrayList(*Shard) = .empty,
    specs: std.ArrayList(types.ParamSpec) = .empty,
    weights: std.ArrayList(Weight) = .empty,
    layers: []Layer = undefined,
    keep: []f32 = undefined,
    keep_gpu: ?tune.Bound = null,
    embed: *Tensor = undefined,
    scales: ?*Tensor = null,
    biases: *Tensor = undefined,
    bits: usize = 0,
    teacher: []u16 = &.{},
    teacher_gpu: ?tune.Bound = null,
    sha: [32]u8 = @splat(0),
    mode: types.TuneMode = .run,
    final: Weight = undefined,
    head: Bank = undefined,
    tables: std.ArrayList(eng.Table) = .empty,
    row_caches: std.ArrayList(*eng.RowCache) = .empty,
    hash: eng.Hash = undefined,
    token_map: []u32 = &.{},
    codes_wait_s: f64 = 0,
    fn executing(m: *const Model) bool {
        return m.mode == .run or m.mode == .probe;
    }
    fn alloc(m: *Model) A {
        return m.arena.allocator();
    }
    fn allocPinnedMetal(m: *Model, len: usize) !metal.metal.Buffer {
        const ctx = m.ctx.?;
        const buf = try ctx.allocArenaTracked(len);
        errdefer ctx.releaseTracked(buf, len);
        try m.metal_bufs.append(m.alloc(), .{ .buf = buf, .cap = len });
        return buf;
    }
    fn tensor(m: *Model, key: Bytes) !*Tensor {
        return m.index.get(key) orelse error.MissingTensor;
    }
    fn name(m: *Model, l: usize, s: Bytes) !Bytes {
        return if (l == m.c.layers) s else fmt(m.alloc(), "layers.{d}.{s}", .{ l, s });
    }
    fn spec(m: *Model, l: usize, key: Bytes, name_: Bytes, group: types.ParamGroup, kind: types.ParamKind, shape: []const usize) !?usize {
        if (!m.mask.includes(group)) return null;
        var spec_: types.ParamSpec = .{ .unit_idx = @intCast(l), .key = key, .tensor_name = name_, .group = group, .kind = kind, .ndim = @intCast(shape.len), .numel = try size(shape) };
        @memcpy(spec_.shape[0..shape.len], shape);
        try m.specs.append(m.alloc(), spec_);
        return m.specs.items.len - 1;
    }
    fn track(m: *Model, w: Weight) !Weight {
        if (w.param != null or w.group != null) {
            if (m.mode == .write) _ = try w.t.pin(m);
            w.t.shard.tuned = true;
            try m.weights.append(m.alloc(), w);
        }
        return w;
    }
    fn weight(m: *Model, l: usize, key: Bytes, name_: Bytes, shape: []const usize) !Weight {
        const t = try m.tensor(name_);
        if (key[0] == '_') {
            try t.check(if (eq(key, "_")) "BF16" else "F16", shape);
            if (m.executing()) _ = try t.pin(m);
            return .{ .unit = l, .t = t };
        }
        const kind: types.ParamKind = switch (key[0]) {
            'b' => .rel_f16_scale,
            'n' => .rel_bf16_norm,
            'r' => if (eq(t.dt, "F32")) .add_f32_router else .add_bf16_router,
            else => .rel_f32,
        };
        try t.check(switch (kind) {
            .rel_f16_scale => "F16",
            .rel_bf16_norm, .add_bf16_router => "BF16",
            else => "F32",
        }, shape);
        if (m.executing()) _ = try t.pin(m);
        const group: types.ParamGroup = switch (key[0]) {
            'b' => .banks,
            'h' => .hc,
            'r' => .router,
            else => .norms,
        };
        return m.track(.{ .unit = l, .t = t, .param = try m.spec(l, key, t.name, group, kind, shape) });
    }
    fn dense(m: *Model, name_: Bytes, shape: []const usize) ![]f32 {
        const t = try m.tensor(name_);
        try t.check(t.dt, shape);
        var scale_tensor: ?*Tensor = null;
        if (eq(t.dt, "F8_E4M3") or eq(t.dt, "F8_E4M3FN")) {
            if (shape.len != 2 or !std.mem.endsWith(u8, name_, ".weight")) return error.DtypeMismatch;
            const scales = try m.tensor(try fmt(m.alloc(), "{s}.scale", .{name_[0 .. name_.len - 7]}));
            const cols = (shape[1] + 31) / 32;
            try scales.check("F8_E8M0", &.{ (shape[0] + 31) / 32, cols });
            scale_tensor = scales;
        } else if (!eq(t.dt, "BF16") and !eq(t.dt, "F16") and !eq(t.dt, "F32")) return error.DtypeMismatch;
        if (!m.executing()) return &.{};
        const y = try m.alloc().alloc(f32, try size(shape));
        const raw = try t.read(m.a, m.io, 0, t.len);
        defer if (t.raw == null) m.a.free(@as([]align(4) const u8, @alignCast(raw)));
        if (scale_tensor) |scales| {
            const cols = scales.shape[1];
            const s = try scales.pin(m);
            for (y, raw, 0..) |*v, x, i| v.* = fp8(x) * @exp2(fl(s[i / shape[1] / 32 * cols + i % shape[1] / 32]) - 127);
        } else {
            var tmp = t.*;
            tmp.raw = raw;
            for (y, 0..) |*v, i| v.* = tmp.at(i);
        }
        return y;
    }
    fn bank(m: *Model, l: usize, key: Bytes, s: Bytes, input: usize, output: usize, groups: usize) !Bank {
        const a = m.alloc();
        const base = try m.name(l, s);
        var b = Bank{ .input = input, .output = output, .groups = groups };
        if (m.index.get(try fmt(a, "{s}.trellis", .{base}))) |t| {
            b.codes = t;
            b.dec = m.c.trunk_dec orelse return error.MissingTrunkQuant;
            try validateCodes(b, groups != 1);
            if (m.executing()) _ = try t.pinMetal(m);
            inline for (.{ "suh", "svh" }, 0..) |suffix, i| {
                const d = if (i == 0) input else output;
                const w = try m.weight(l, try fmt(a, "{s}.{s}", .{ key, suffix }), try fmt(a, "{s}.{s}", .{ base, suffix }), if (groups == 1) &.{d} else &.{ groups, d });
                if (i == 0) b.su = w else b.sv = w;
            }
        } else b.dense = try m.dense(try fmt(a, "{s}.weight", .{base}), &.{ groups * output, input });
        return b;
    }
    fn validateCodes(b: Bank, grouped: bool) !void {
        // The tune kernels still use the original PAIR1 rows for both windows.
        if (b.dec.isPair1W18V3()) return error.UnsupportedCodebook;
        const t = b.codes.?;
        if (t.shape.len == 0 or b.input % 128 != 0 or b.output % 128 != 0) return error.ShapeMismatch;
        const n = t.shape[t.shape.len - 1];
        const rate = format.kFromPackedDim(n) orelse return error.InvalidRate;
        if (b.dec.codebook.pair(rate) == null and b.dec.hashMask(rate) == null) return error.InvalidRate;
        const it = b.input / 16;
        const ot = b.output / 16;
        switch (b.order) {
            .pair_major => {
                if (!std.mem.endsWith(u8, t.name, ".trellis_pm")) return error.TrellisTileOrderMismatch;
                try t.check("U16", &.{ b.groups, ot / 2, it, 2, n });
            },
            .pack => {
                if (!std.mem.endsWith(u8, t.name, ".trellis")) return error.TrellisTileOrderMismatch;
                try t.check("U16", if (grouped) &.{ b.groups, it, ot, n } else &.{ it, ot, n });
            },
        }
    }

    fn validateRoutedTileOrder(m: *const Model) !void {
        if (m.c.expert_dec == null) return;
        const order = m.expert_tile_order;
        const marker = ".mlp.switch_mlp.";
        var seen_pack = false;
        var seen_major = false;
        var shard_holds: std.AutoHashMapUnmanaged(*const Shard, void) = .empty;
        defer shard_holds.deinit(m.a);
        var it = m.index.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const at = std.mem.indexOf(u8, key, marker) orelse continue;
            const parsed = exl3.group_layout.Name.parse(key[at + marker.len ..]) catch continue;
            if (parsed.part != 0) continue;
            const t = entry.value_ptr.*;
            try shard_holds.put(m.a, t.shard, {});
            if (parsed.pair_major) seen_major = true else seen_pack = true;
            if (seen_major and seen_pack) return error.TrellisTileOrderMixed;
            if (parsed.tileOrder() != order) return error.TrellisTileOrderMismatch;
            if (t.shape.len > 5) return error.TrellisGroupGeometry;
            var shape64: [5]u64 = undefined;
            for (t.shape, 0..) |dim, idx| shape64[idx] = dim;
            _ = try exl3.group_layout.trellisRate(
                order,
                shape64[0..t.shape.len],
                if (parsed.projection == 2) m.c.moe_inter else m.c.dim,
                if (parsed.projection == 2) m.c.dim else m.c.moe_inter,
            );
        }
        var sit = shard_holds.keyIterator();
        while (sit.next()) |shard_ptr| {
            try exl3.shardTileOrderAgrees(order, shard_ptr.*.tile_order);
        }
    }

    fn code(m: *Model, base: Bytes) !?*Tensor {
        const pm = m.index.get(try fmt(m.alloc(), "{s}.trellis_pm", .{base}));
        const pk = m.index.get(try fmt(m.alloc(), "{s}.trellis", .{base}));
        if (pm != null and pk != null) return error.TrellisTileOrderMixed;
        return switch (m.expert_tile_order) {
            .pair_major => if (pk != null) error.TrellisTileOrderMismatch else pm,
            .pack => if (pm != null) error.TrellisTileOrderMismatch else pk,
        };
    }
    fn experts(m: *Model, l: usize, budget: *usize) ![]Group {
        const a = m.alloc();
        const c = m.c;
        const dec = c.expert_dec orelse return error.MissingExpertQuant;
        if (dec.codebook != .pair1) return error.UnsupportedCodebook;
        var gs: std.ArrayList(Group) = .empty;
        var total: usize = 0;
        var bytes: usize = 0;
        var bases: [3]Bytes = undefined;
        for (projections, 0..) |p, i| bases[i] = try fmt(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj", .{ l, p });
        const plain = try m.code(bases[0]) != null;
        while (total < c.experts) {
            const gi = gs.items.len;
            var group = Group{ .n = 0, .first = total, .banks = undefined };
            for (bases, 0..) |base, i| {
                const prefix = if (plain) base else try fmt(a, "{s}.g{d}", .{ base, gi });
                const t = (try m.code(prefix)) orelse return error.MissingCodes;
                if (t.shape.len < 4 or t.shape[0] == 0 or t.shape[0] > c.experts - total) return error.ShapeMismatch;
                if (i == 0) group.n = t.shape[0];
                try exl3.shardTileOrderAgrees(m.expert_tile_order, t.shard.tile_order);
                var b = Bank{ .input = if (i == 2) c.moe_inter else c.dim, .output = if (i == 2) c.dim else c.moe_inter, .groups = group.n, .order = m.expert_tile_order, .codes = t, .dec = dec };
                try validateCodes(b, true);
                bytes = try std.math.add(usize, bytes, t.len);
                inline for (.{ "suh", "svh" }, 0..) |s, j| {
                    const d = if (j == 0) b.input else b.output;
                    const stored = try m.tensor(try fmt(a, "{s}.{s}", .{ prefix, s }));
                    try stored.check("F16", &.{ group.n, d });
                    if (m.executing()) _ = try stored.pin(m);
                    const w = Weight{ .t = stored, .unit = l, .offset = total * d, .first = total, .width = d, .gi = gi };
                    if (j == 0) b.su = w else b.sv = w;
                }
                group.banks[i] = b;
            }
            total += group.n;
            try gs.append(a, group);
            if (plain and total != c.experts) return error.ShapeMismatch;
        }
        for (bases) |base| {
            const extra = try fmt(a, "{s}.g{d}", .{ base, if (plain) 0 else gs.items.len });
            if (try m.code(extra) != null) return error.InconsistentExpertGroups;
        }
        for (bases, projections, 0..) |base, p, i| {
            const idx = try m.spec(l, try fmt(a, "g.{s}", .{p}), try fmt(a, "{s}.svh", .{base}), .group_scales, .abs_f32_group_scale, &.{gs.items.len});
            for (gs.items) |*g| g.banks[i].sv.group = idx;
        }
        for (bases, projections, 0..) |base, p, i| {
            inline for (.{ "suh", "svh" }, 0..) |s, j| {
                const d = if (j == 0) gs.items[0].banks[i].input else gs.items[0].banks[i].output;
                const idx = try m.spec(l, try fmt(a, "e.{s}.{s}", .{ p, s }), try fmt(a, "{s}.{s}", .{ base, s }), .experts, .rel_f16_scale, &.{ c.experts, d });
                for (gs.items) |*g| {
                    const w = if (j == 0) &g.banks[i].su else &g.banks[i].sv;
                    w.param = idx;
                    _ = try m.track(w.*);
                }
            }
        }
        if (bytes <= budget.*) {
            for (gs.items) |g| for (g.banks) |b| {
                _ = try b.codes.?.pinMetal(m);
            };
            budget.* -= bytes;
        }
        return gs.items;
    }
    fn loadLayer(m: *Model, l: usize, budget: *usize) !Layer {
        const c = m.c;
        const d: usize = c.dim;
        const hd: usize = c.head_dim;
        const q = hd * c.heads;
        var x: Layer = undefined;
        x.en = null;
        x.qk = &.{};
        inline for (.{ "attn", "ffn" }, 0..) |part, i| x.norms[i] = try m.weight(l, "n." ++ part ++ "_norm", try m.name(l, part ++ "_norm.weight"), &.{d});
        inline for (.{ "attn", "ffn" }, 0..) |part, i| {
            const prefix = "hc_" ++ part ++ "_";
            x.hc[i] = .{ .matrix = try m.dense(try m.name(l, prefix ++ "fn"), &.{ 24, 4 * d }), .scale = try m.weight(l, "h." ++ part ++ ".scale", try m.name(l, prefix ++ "scale"), &.{3}), .base = try m.weight(l, "h." ++ part ++ ".base", try m.name(l, prefix ++ "base"), &.{24}) };
        }
        x.sink = try m.weight(l, "s.sink", try m.name(l, "attn.attn_sink"), &.{c.heads});
        x.qn = try m.weight(l, "n.q_norm", try m.name(l, "attn.q_norm.weight"), &.{c.q_lora});
        x.kn = try m.weight(l, "n.kv_norm", try m.name(l, "attn.kv_norm.weight"), &.{hd});
        x.qa = try m.bank(l, "b.wq_a", "attn.wq_a", d, c.q_lora, 1);
        x.qb = try m.bank(l, "b.wq_b", "attn.wq_b", c.q_lora, q, 1);
        x.kv = try m.bank(l, "b.wkv", "attn.wkv", d, hd, 1);
        x.oa = try m.bank(l, "b.wo_a", "attn.wo_a", q / c.o_groups, c.o_lora, c.o_groups);
        x.ob = try m.bank(l, "b.wo_b", "attn.wo_b", @as(usize, c.o_lora) * c.o_groups, d, 1);
        if (c.isKvSource(l)) {
            x.cn = try m.weight(l, "n.c_norm", try m.name(l, "attn.compressor.norm.weight"), &.{hd});
            x.ckv = try m.bank(l, "b.c_wkv", "attn.compressor.wkv", d, hd, 1);
            if (c.ratios[l] > 1) {
                x.cgate = try m.bank(l, "b.c_wgate", "attn.compressor.wgate", d, hd, 1);
                x.ckv.full_precision = true;
                x.cgate.full_precision = true;
            }
        }
        if (c.isIndexSource(l)) {
            if (c.index_head_dim < c.rope_dim) return error.ShapeMismatch;
            x.iq = try m.bank(l, "_", "attn.indexer.wq_b", c.q_lora, @as(usize, c.index_heads) * c.index_head_dim, 1);
            x.ip = try m.bank(l, "_", "attn.indexer.weights_proj", d, c.index_heads, 1);
            if (c.isOwner(l)) {
                x.ik = try m.bank(l, "_", "attn.indexer.wk", hd, c.index_head_dim, 1);
                x.ikn = try m.weight(l, "_", try m.name(l, "attn.indexer.k_norm.weight"), &.{c.index_head_dim});
            }
        }
        inline for (.{ "w1", "w2", "w3" }, 0..) |k, i| x.shared[i] = try m.bank(l, "b.shared_" ++ k, "ffn.shared_experts." ++ k, if (i == 1) c.moe_inter else d, if (i == 1) d else c.moe_inter, 1);
        for (c.engram.layers[0..c.engram.n]) |id| if (l == id) {
            x.en = try m.bank(l, "b.eng_wkv", "engram.wkv", @as(usize, c.engram.cols()) * c.engram.head_dim, 5 * d, 1);
            x.qk = try m.dense(try m.name(l, "engram.q_weight"), &.{ 4, d });
            const k = try m.dense(try m.name(l, "engram.k_weight"), &.{ 4, d });
            for (x.qk, k) |*v, u| v.* *= u;
        };
        x.router = try m.weight(l, "r.weight", try m.name(l, "ffn.gate.weight"), &.{ c.experts, d });
        x.bias = try m.dense(try m.name(l, "ffn.gate.bias"), &.{c.experts});
        x.groups = try m.experts(l, budget);
        x.expert_base_f16 = @splat(null);
        x.expert_gids = &.{};
        x.expert_gids_gpu = null;
        x.expert_all_pinned = false;
        x.router_f32 = &.{};
        x.router_f32_gpu = null;
        x.bias_gpu = null;
        if (m.ctx != null and m.executing()) {
            // Pin bias on GPU.
            const b_bytes = x.bias.len * @sizeOf(f32);
            if (b_bytes > 0) {
                const b_buf = try m.allocPinnedMetal(b_bytes);
                @memcpy(b_buf.bytes()[0..b_bytes], std.mem.sliceAsBytes(x.bias));
                x.bias_gpu = .{ .buffer = b_buf, .offset = 0 };
            }
            // When router is frozen (not in trainable groups), pre-convert base router weight once into GPU F32.
            if (x.router.param == null and x.router.group == null) {
                const r_len = @as(usize, c.experts) * d;
                const r_bytes = r_len * @sizeOf(f32);
                const r_buf = try m.allocPinnedMetal(r_bytes);
                const r_f32 = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(r_buf.bytes()[0..r_bytes])));
                for (r_f32, 0..) |*dst, idx| dst.* = x.router.t.at(idx);
                x.router_f32 = r_f32;
                x.router_f32_gpu = .{ .buffer = r_buf, .offset = 0 };
            }
            // Check if all rate groups of this layer are GPU-pinned; if so, pack contiguous F16 scale bases
            // and per-expert group IDs into Metal buffers for single-CB multi-group GPU execution!
            var all_pinned = x.groups.len > 0 and x.groups.len <= 32;
            for (x.groups) |g| {
                for (g.banks) |b| if (b.codes == null or b.codes.?.gpu == null) {
                    all_pinned = false;
                };
            }
            if (all_pinned) {
                const gids_bytes = @as(usize, c.experts) * @sizeOf(u32);
                const gids_buf = try m.allocPinnedMetal(gids_bytes);
                const gids = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(gids_buf.bytes()[0..gids_bytes])));
                for (x.groups, 0..) |g, gi| {
                    @memset(gids[g.first .. g.first + g.n], @intCast(gi));
                }
                x.expert_gids = gids;
                x.expert_gids_gpu = .{ .buffer = gids_buf, .offset = 0 };

                const widths = [6]usize{ d, c.moe_inter, d, c.moe_inter, c.moe_inter, d };
                for (0..6) |si| {
                    const bank_idx = si / 2;
                    const is_sv = (si % 2) == 1;
                    const w = widths[si];
                    const total_bytes = @as(usize, c.experts) * w * @sizeOf(u16);
                    const s_buf = try m.allocPinnedMetal(total_bytes);
                    const dst_bytes = s_buf.bytes()[0..total_bytes];
                    for (x.groups) |g| {
                        const wt = if (is_sv) g.banks[bank_idx].sv.t else g.banks[bank_idx].su.t;
                        const raw = wt.raw.?;
                        const off = g.first * w * @sizeOf(u16);
                        @memcpy(dst_bytes[off..][0..raw.len], raw);
                    }
                    x.expert_base_f16[si] = .{ .buffer = s_buf, .offset = 0 };
                }
                x.expert_all_pinned = true;
            }
        }
        return x;
    }
    fn destroy(m: *Model) void {
        for (m.tables.items) |*t| {
            t.cache = null;
            t.close();
        }
        for (m.row_caches.items) |rc| {
            rc.deinit();
            m.a.destroy(rc);
        }
        for (m.shards.items) |s| s.file.close(m.io);
        m.ops.clearArenas();
        m.ops.deinit();
        if (m.ctx) |ctx| {
            if (m.scratch_arena) |a_| a_.deinit();
            if (m.layer_arena) |a_| a_.deinit();
            if (m.batch_arena) |a_| a_.deinit();
            for (m.metal_bufs.items) |entry| ctx.releaseTracked(entry.buf, entry.cap);
            if (m.owns_ctx) ctx.deinit();
        }
        m.arena.deinit();
        m.a.destroy(m);
    }
};

pub fn open(a: A, io: std.Io, cfg: *const types.TuneConfig) !types.ArchAdapter {
    return openWithCtx(a, io, cfg, null);
}

fn openWithCtx(a: A, io: std.Io, cfg: *const types.TuneConfig, shared_ctx: ?*metal.Ctx) !types.ArchAdapter {
    var dir = try std.Io.Dir.cwd().openDir(io, cfg.pack_dir, .{});
    defer dir.close(io);
    const raw = try dir.readFileAlloc(io, "config.json", a, .limited(4 << 20));
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const root = parsed.value.object;
    const text = root.get("text_config") orelse return error.InvalidConfig;
    if (text != .object) return error.InvalidConfig;
    if (root.get("model_type")) |ty| if (ty != .string or !eq(ty.string, "deepseek_v41")) return error.InvalidConfig;
    // parseText is a fixture helper backed by std.testing.allocator.
    const c = if (@import("build_options").test_seams) try host.dsv41_config.parseText(raw) else try host.dsv41_config.parse(text.object, root);
    const expert_tile_order: format.TileOrder = if (root.contains("expert_quant"))
        (try exl3.parseExpertQuant(root)).tile_order
    else
        .pack;
    for (0..c.layers) |l| {
        if (c.ratios[l] == 0) continue;
        if (c.ratios[l] != c.ratios[c.latest(l, Config.isKvSource)] or c.ratios[l] != c.ratios[c.latest(l, Config.isIndexSource)] or c.ratios[l] != c.ratios[c.latest(l, Config.isOwner)]) return error.IndexShapeMismatch;
    }
    const m = try a.create(Model);
    m.* = .{ .a = a, .arena = Arena.init(a), .io = io, .c = c, .expert_tile_order = expert_tile_order, .mode = cfg.mode, .mask = cfg.groups, .ops = undefined };
    const ma = m.alloc();
    {
        errdefer {
            m.arena.deinit();
            a.destroy(m);
        }
        if (!cfg.force_cpu and m.executing() and !metal.noGpuBackend()) {
            if (shared_ctx) |ctx| {
                m.ctx = ctx;
                m.owns_ctx = false;
            } else {
                const ctx = try ma.create(metal.Ctx);
                ctx.* = try metal.Ctx.init(a);
                m.ctx = ctx;
                m.owns_ctx = true;
            }
        }
        errdefer if (m.ctx) |ctx| if (m.owns_ctx) ctx.deinit();
        m.ops = try Ops.init(a, m.ctx);
    }
    errdefer m.destroy();
    if (m.ctx) |ctx| {
        const ws = queryGpuWorkingSet(ctx);
        m.gpu_working_set_bytes = ws;
        m.nax_max_rows = if (ws >= 48 << 30) 24576 else 8192;
        m.slice_target_rows = if (ws >= 48 << 30) 14000 else 8192;
        const slab_bytes: usize = if (c.dim <= 512) 4 << 20 else if (ws >= 48 << 30) 256 << 20 else 64 << 20;
        const scratch_slab: usize = if (c.dim <= 512) 4 << 20 else 32 << 20;
        const la = try ma.create(metal.UnifiedArena);
        la.* = metal.UnifiedArena.init(ctx, slab_bytes);
        m.layer_arena = la;
        const ba = try ma.create(metal.UnifiedArena);
        ba.* = metal.UnifiedArena.init(ctx, slab_bytes);
        m.batch_arena = ba;
        const sa = try ma.create(metal.UnifiedArena);
        sa.* = metal.UnifiedArena.init(ctx, scratch_slab);
        m.scratch_arena = sa;
        m.ops.registerArena(la);
        m.ops.registerArena(ba);
        m.ops.registerArena(sa);
    }
    m.index = try indexFiles(m, dir, false);
    try m.validateRoutedTileOrder();
    if (cfg.mode != .write) {
        var source = try std.Io.Dir.cwd().openDir(io, cfg.source_dir, .{});
        defer source.close(io);
        const teacher = try indexFiles(m, source, true);
        const head = teacher.get("head.weight") orelse return error.MissingTeacherHead;
        try head.check("BF16", &.{ c.vocab, c.dim });
        const Sha = std.crypto.hash.sha2.Sha256;
        if (m.executing()) {
            const bytes: []u8 = if (m.ctx != null and head.len > 0) blk: {
                const buf = try m.allocPinnedMetal(head.len);
                m.teacher_gpu = .{ .buffer = buf, .offset = 0 };
                break :blk buf.bytes()[0..head.len];
            } else std.mem.sliceAsBytes(try ma.alloc(u16, head.len / 2));
            m.teacher = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(bytes)));
            if (comptime @import("builtin").os.tag == .macos) {
                _ = std.c.fcntl(head.shard.file.handle, std.c.F.NOCACHE, @as(c_int, 1));
            }
            defer if (comptime @import("builtin").os.tag == .macos) {
                _ = std.c.fcntl(head.shard.file.handle, std.c.F.NOCACHE, @as(c_int, 0));
            };
            try pack.readAllChunked(head.shard.file, io, bytes, head.offset, pack.read_chunk);
            Sha.hash(bytes, &m.sha, .{});
        } else {
            var hash = Sha.init(.{});
            const buf = try a.alloc(u8, @min(head.len, 1 << 20));
            defer a.free(buf);
            var off: usize = 0;
            while (off < head.len) : (off += buf.len) {
                const chunk = buf[0..@min(buf.len, head.len - off)];
                try pack.readAllChunked(head.shard.file, io, chunk, head.offset + off, pack.read_chunk);
                hash.update(chunk);
            }
            hash.final(&m.sha);
        }
    }
    m.embed = try m.tensor("embed.weight");
    if (m.index.contains("embed.scales") or m.index.contains("embed.biases")) {
        const s = try m.tensor("embed.scales");
        const b = try m.tensor("embed.biases");
        if (s.shape.len != 2 or m.embed.shape.len != 2 or s.shape[1] == 0 or c.dim % s.shape[1] != 0) return error.ShapeMismatch;
        switch (c.dim / s.shape[1]) {
            32, 64, 128 => {},
            else => return error.ShapeMismatch,
        }
        m.bits = (try std.math.mul(usize, m.embed.shape[1], 32)) / c.dim;
        if (m.bits != 4 and m.bits != 8) return error.ShapeMismatch;
        try m.embed.check("U32", &.{ c.vocab, c.dim * m.bits / 32 });
        try s.check("BF16", &.{ c.vocab, s.shape[1] });
        try b.check("BF16", s.shape);
        if (m.executing()) _ = try s.pinMetal(m);
        if (m.executing()) _ = try b.pinMetal(m);
        m.scales = s;
        m.biases = b;
    } else try m.embed.check("BF16", &.{ c.vocab, c.dim });
    if (m.executing()) _ = try m.embed.pinMetal(m);
    const e = c.engram;
    if (e.n != 0 and m.executing()) {
        if (e.pad_id >= c.vocab) return error.InvalidConfig;
        m.token_map = try eng.loadTokenMap(ma, cfg.pack_dir, c.vocab, e.compressed_vocab);
        m.hash = try eng.Hash.init(e, m.token_map[e.pad_id]);
        try m.tables.ensureTotalCapacity(ma, e.n);
        const use_rc = c.dim > 512 and m.gpu_working_set_bytes >= 48 << 30;
        if (use_rc) try m.row_caches.ensureTotalCapacity(ma, e.n);
        for (0..e.n) |i| {
            var tbl = try eng.openTable(a, cfg.pack_dir, e.layers[i], e.rows[i], e.head_dim);
            errdefer tbl.close();
            if (use_rc) {
                const rc = try a.create(eng.RowCache);
                errdefer a.destroy(rc);
                // 512K rows/table (~1.3 GiB for 2 tables) caches 100% of 100w-300w rows -> 0.04s warm embed.
                rc.* = try eng.RowCache.init(a, @min(eng.cache_rows, 524_288), tbl.w_row, tbl.sdim);
                tbl.cache = rc;
                m.row_caches.appendAssumeCapacity(rc);
            }
            m.tables.appendAssumeCapacity(tbl);
        }
    }
    var budget: usize = if (!m.executing()) 0 else if (cfg.resident_codes_gb) |gb| blk: {
        if (!(gb >= 0 and gb < 0x1p34)) return error.InvalidBudget;
        break :blk @intFromFloat(gb * GiB);
    } else if (m.ctx != null) m.gpu_working_set_bytes -| 60 * GiB else 0;
    const keep_len = @as(usize, c.layers) * c.experts;
    if (m.ctx != null and m.executing() and keep_len > 0) {
        const k_bytes = keep_len * @sizeOf(f32);
        const k_buf = try m.allocPinnedMetal(k_bytes);
        m.keep = std.mem.bytesAsSlice(f32, @as([]align(4) u8, @alignCast(k_buf.bytes()[0..k_bytes])));
        m.keep_gpu = .{ .buffer = k_buf, .offset = 0 };
    } else {
        m.keep = try ma.alloc(f32, keep_len);
    }
    @memset(m.keep, 1);
    m.layers = try ma.alloc(Layer, c.layers);
    for (m.layers, 0..) |*layer, l| layer.* = try m.loadLayer(l, &budget);
    m.final = try m.weight(c.layers, "n.final", "norm.weight", &.{c.dim});
    m.head = try m.bank(c.layers, "b.head", "head", c.dim, c.vocab, 1);
    if (m.head.codes != null and m.executing()) {
        if (m.ctx != null) {
            const byte_len = m.head.input * m.head.output * @sizeOf(f16);
            const buf = try m.allocPinnedMetal(byte_len);
            const codes = try m.head.codesSpec(m, ma, 0, 1);
            try m.ops.decodeCodesIntoBound(codes, .{ .buffer = buf, .offset = 0 });
            m.head.cached = std.mem.bytesAsSlice(f16, @as([]align(2) u8, @alignCast(buf.bytes()[0..byte_len])));
            m.head.cached_gpu = .{ .buffer = buf, .offset = 0 };
        } else {
            m.head.cached = try m.head.decode(m, ma, 0, 1);
        }
    }
    return .{ .ptr = m, .vtable = &vtable };
}

const V = struct {
    x: []f32 = &.{},
    g: []f32 = &.{},
    fn sub(v: V, start: usize, n: usize) V {
        return .{ .x = v.x[start..][0..n], .g = if (v.g.len == 0) &.{} else v.g[start..][0..n] };
    }
    fn row(v: V, i: usize, d: usize) V {
        return v.sub(i * d, d);
    }
    fn make(a: A, n: usize, grad: bool) !V {
        return .{ .x = try zeros(a, n), .g = if (grad) try zeros(a, n) else &.{} };
    }
    fn copy(v: V, a: A) !V {
        return .{ .x = try a.dupe(f32, v.x) };
    }
};
fn axpy(y: []f32, x: []const f32, s: f32) void {
    for (y, x) |*v, u| v.* += u * s;
}
fn dot(x: []const f32, y: []const f32) f32 {
    var sum: f32 = 0;
    for (x, y) |v, u| sum += v * u;
    return sum;
}
fn scale(x: []f32, s: f32) void {
    for (x) |*v| v.* *= s;
}
fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}
fn softmax(x: []f32) void {
    const max = std.mem.max(f32, x);
    var sum: f32 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - max);
        sum += v.*;
    }
    scale(x, 1 / sum);
}

// Each replay owns one short-lived tape. Expert sub-tapes are consumed one at a time.
const Pull = struct { ctx: *anyopaque, run: *const fn (*anyopaque, *Tape) anyerror!void };
const Tape = struct {
    a: A,
    m: *Model,
    p: []const Buf,
    grads: ?[]Buf = null,
    pulls: std.ArrayList(Pull) = .empty,
    fn record(t: *Tape, op: anytype) !void {
        if (t.grads == null) return;
        const T = @TypeOf(op);
        const ctx = try t.a.create(T);
        ctx.* = op;
        try t.pulls.append(t.a, .{ .ctx = ctx, .run = struct {
            fn run(ptr: *anyopaque, tape: *Tape) !void {
                const data: *T = @ptrCast(@alignCast(ptr));
                try data.back(tape);
            }
        }.run });
    }
    fn reverse(t: *Tape) !void {
        while (t.pulls.pop()) |p| try p.run(p.ctx, t);
    }
    fn make(t: *Tape, n: usize) !V {
        const x = try t.a.alloc(f32, n);
        try t.m.ops.zeroF32(x);
        const g: []f32 = if (t.grads != null) blk: {
            const gb = try t.a.alloc(f32, n);
            try t.m.ops.zeroF32(gb);
            break :blk gb;
        } else &.{};
        return .{ .x = x, .g = g };
    }
    fn makeOut(t: *Tape, n: usize) !V {
        const g: []f32 = if (t.grads != null) blk: {
            const gb = try t.a.alloc(f32, n);
            try t.m.ops.zeroF32(gb);
            break :blk gb;
        } else &.{};
        return .{ .x = try t.a.alloc(f32, n), .g = g };
    }
    /// Like `makeOut`, but leaves `g` uninitialized for single-consumer tensors whose
    /// sole backward writer overwrites `g` directly (saves 512 MiB `zeroF32` + RMW per tensor).
    fn makeOutRaw(t: *Tape, n: usize) !V {
        const g: []f32 = if (t.grads != null) try t.a.alloc(f32, n) else &.{};
        return .{ .x = try t.a.alloc(f32, n), .g = g };
    }
    fn act(t: *Tape, v: V) !V {
        if (t.m.smooth) return v;
        const t0 = t.m.prof.now(t.m.io);
        try t.m.ops.roundBf16(v.x);
        t.m.prof.add(t.m.io, t0, &t.m.prof.roundb);
        return v;
    }
    fn read(t: *Tape, w: Weight, start: usize, n: usize) !V {
        const v = try t.makeOut(n);
        for (v.x, 0..) |*x, i| x.* = w.value(t.m, t.p, start + i);
        if (w.param != null or w.group != null) try t.record(Leaf{ .w = w, .start = start, .v = v });
        return v;
    }
    fn norm(t: *Tape, x: V, w: Weight) !V {
        const t0 = t.m.prof.now(t.m.io);
        const d = w.t.shape[0];
        const weight = try t.read(w, 0, d);
        const y = try t.makeOut(x.x.len);
        const inv = try t.a.alloc(f32, x.x.len / d);
        try t.m.ops.rmsNormFwdOpt(x.x, weight.x, y.x, inv, inv.len, d, t.m.c.eps, !t.m.smooth);
        try t.record(Norm{ .x = x, .w = weight, .y = y, .inv = inv });
        t.m.prof.add(t.m.io, t0, &t.m.prof.norm_fwd);
        return y;
    }
    fn project(t: *Tape, x: V, b: Bank) !V {
        return t.projectOpt(x, b, false, true, false);
    }
    fn projectAct(t: *Tape, x: V, b: Bank) !V {
        return t.projectOpt(x, b, !t.m.smooth, true, false);
    }
    fn projectOpt(t: *Tape, x: V, b: Bank, round_bf16: bool, add_dx: bool, raw_y_grad: bool) !V {
        if (b.codes != null or b.groups == 1) return t.linearOpt(x, b, 0, b.groups, round_bf16, add_dx, raw_y_grad);
        const n = x.x.len / (b.groups * b.input);
        const y = try t.make(n * b.groups * b.output);
        for (0..b.groups) |g| {
            const part = try t.make(n * b.input);
            for (0..n) |r| @memcpy(part.row(r, b.input).x, x.row(r * b.groups + g, b.input).x);
            try t.record(Interleave{ .full = x, .part = part, .d = b.input, .groups = b.groups, .g = g, .gather = true });
            const out = try t.linearOpt(part, b, g, 1, false, true, false);
            for (0..n) |r| @memcpy(y.row(r * b.groups + g, b.output).x, out.row(r, b.output).x);
            try t.record(Interleave{ .full = y, .part = out, .d = b.output, .groups = b.groups, .g = g, .gather = false });
        }
        return if (round_bf16) try t.act(y) else y;
    }
    fn linear(t: *Tape, x: V, b: Bank, g: usize, groups: usize) !V {
        return t.linearOpt(x, b, g, groups, false, true, false);
    }
    fn linearOpt(t: *Tape, x: V, b: Bank, g: usize, groups: usize, round_bf16: bool, add_dx: bool, raw_y_grad: bool) !V {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.linear_fwd);
        const n = x.x.len / b.input;
        const y = if (raw_y_grad) try t.makeOutRaw(n * b.output) else try t.makeOut(n * b.output);
        if (b.codes == null) {
            const w = b.dense[g * b.input * b.output ..][0 .. b.input * b.output];
            try t.m.ops.gemmF32(x.x, w, y.x, n, b.output, b.input, false, true, false);
            if (round_bf16) try t.m.ops.roundBf16(y.x);
            try t.record(Dense{ .x = x, .y = y, .w = w, .d = b.input, .add_dx = add_dx });
        } else {
            const su = try t.read(b.su, g * b.input, groups * b.input);
            const sv = try t.read(b.sv, g * b.output, groups * b.output);
            const z = if (t.grads != null) try t.a.alloc(f32, y.x.len) else null;
            const rows = n / groups;
            if (!b.full_precision and !t.m.smooth and b.cached == null) {
                var tmp = Arena.init(t.m.a);
                defer tmp.deinit();
                const codes = try b.codesSpec(t.m, tmp.allocator(), g, groups);
                try t.m.ops.stqLinearCodesFwdOpt(x.x, codes, su.x, sv.x, y.x, z, rows, groups, b.input, b.output, round_bf16);
                if (z) |saved| try t.record(LinearCodes{ .x = x, .su = su, .sv = sv, .y = y, .z = saved, .bank = b, .g = g, .groups = groups, .add_dx = add_dx });
            } else {
                var tmp = Arena.init(t.m.a);
                defer tmp.deinit();
                const a = if (z != null) t.a else tmp.allocator();
                const inner = try b.decode(t.m, a, g, groups);
                var wide: ?[]f32 = null;
                if (b.full_precision or t.m.smooth) {
                    wide = try a.alloc(f32, inner.len);
                    for (wide.?, inner) |*v, u| v.* = u;
                    try t.m.ops.stqGroupedLinearFwd(x.x, wide.?, su.x, sv.x, y.x, z, rows, groups, b.input, b.output);
                    if (round_bf16) try t.m.ops.roundBf16(y.x);
                } else {
                    try t.m.ops.stqGroupedLinearF16FwdOpt(x.x, inner, su.x, sv.x, y.x, z, rows, groups, b.input, b.output, round_bf16);
                }
                if (z) |saved| try t.record(Linear{ .x = x, .su = su, .sv = sv, .y = y, .z = saved, .inner = inner, .wide = wide, .groups = groups, .add_dx = add_dx });
            }
        }
        return y;
    }
    fn swiglu(t: *Tape, gate: V, up: V) !V {
        const y = try t.makeOut(gate.x.len);
        try t.m.ops.clampedSwigluFwd(gate.x, up.x, y.x, t.m.c.swiglu_limit);
        try t.record(Swi{ .gate = gate, .up = up, .y = y });
        return y;
    }
    fn swigluAct(t: *Tape, gate: V, up: V) !V {
        const y = try t.makeOut(gate.x.len);
        try t.m.ops.clampedSwigluFwdOpt(gate.x, up.x, y.x, t.m.c.swiglu_limit, !t.m.smooth);
        try t.record(Swi{ .gate = gate, .up = up, .y = y });
        return y;
    }
};
const Leaf = struct {
    w: Weight,
    start: usize,
    v: V,
    fn back(op: Leaf, t: *Tape) !void {
        const w = op.w;
        for (op.v.g, op.start..) |g, i| {
            if (w.group) |idx| t.grads.?[idx].data[w.gi] += g * w.unfolded(t.m, t.p, i);
            if (w.param) |idx| {
                const b = if (t.m.specs.items[idx].group == .router) 1 else w.t.at(i);
                const k = if (w.group) |j| t.p[j].data[w.gi] else 1;
                t.grads.?[idx].data[w.offset + i] += g * b * k * w.coverage(t.m, i);
            }
        }
    }
};
const Norm = struct {
    x: V,
    w: V,
    y: V,
    inv: []f32,
    fn back(o: Norm, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.norm_bwd);
        try t.m.ops.rmsNormBwdOpt(o.x.x, o.w.x, o.inv, o.y.g, o.x.g, o.w.g, o.inv.len, o.w.x.len, true);
    }
};
const Interleave = struct {
    full: V,
    part: V,
    d: usize,
    groups: usize,
    g: usize,
    gather: bool,
    fn back(o: Interleave, _: *Tape) !void {
        for (0..o.part.x.len / o.d) |r| {
            const f = o.full.row(r * o.groups + o.g, o.d).g;
            const p = o.part.row(r, o.d).g;
            if (o.gather) axpy(f, p, 1) else axpy(p, f, 1);
        }
    }
};
const Dense = struct {
    x: V,
    y: V,
    w: []const f32,
    d: usize,
    add_dx: bool = true,
    fn back(o: Dense, t: *Tape) !void {
        try t.m.ops.gemmF32(o.y.g, o.w, o.x.g, o.x.x.len / o.d, o.d, o.w.len / o.d, false, false, o.add_dx);
    }
};
const Linear = struct {
    x: V,
    su: V,
    sv: V,
    y: V,
    z: []f32,
    inner: []f16,
    wide: ?[]f32,
    groups: usize,
    add_dx: bool = true,
    fn back(o: Linear, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.linear_bwd);
        const rows = o.x.x.len / o.su.x.len;
        const d = o.su.x.len / o.groups;
        const n = o.sv.x.len / o.groups;
        if (o.wide) |wide| {
            try t.m.ops.stqGroupedLinearBwdOpt(o.x.x, o.z, wide, o.su.x, o.sv.x, o.y.g, o.x.g, o.su.g, o.sv.g, rows, o.groups, d, n, o.add_dx);
        } else {
            try t.m.ops.stqGroupedLinearF16BwdOpt(o.x.x, o.z, o.inner, o.su.x, o.sv.x, o.y.g, o.x.g, o.su.g, o.sv.g, rows, o.groups, d, n, o.add_dx);
        }
    }
};
const LinearCodes = struct {
    x: V,
    su: V,
    sv: V,
    y: V,
    z: []f32,
    bank: Bank,
    g: usize,
    groups: usize,
    add_dx: bool = true,
    fn back(o: LinearCodes, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.linear_bwd);
        var tmp = Arena.init(t.m.a);
        defer tmp.deinit();
        const sa = if (t.m.scratch_arena) |u| blk: {
            u.reset();
            break :blk u.allocator();
        } else tmp.allocator();
        defer if (t.m.scratch_arena) |u| u.reset();
        const codes = try o.bank.codesSpec(t.m, sa, o.g, o.groups);
        const rows = o.x.x.len / o.su.x.len;
        const d = o.su.x.len / o.groups;
        const n = o.sv.x.len / o.groups;
        try t.m.ops.stqLinearCodesBwdOpt(o.x.x, o.z, codes, o.su.x, o.sv.x, o.y.g, o.x.g, o.su.g, o.sv.g, rows, o.groups, d, n, o.add_dx);
    }
};
const Swi = struct {
    gate: V,
    up: V,
    y: V,
    fn back(o: Swi, t: *Tape) !void {
        try t.m.ops.clampedSwigluBwd(o.gate.x, o.up.x, o.y.g, o.gate.g, o.up.g, t.m.c.swiglu_limit);
    }
};

const Stream = struct { x: V, pre: V };
const Collapse = struct {
    s: Stream,
    y: V,
    fn run(t: *Tape, s: Stream) !V {
        const t0 = t.m.prof.now(t.m.io);
        const d = t.m.c.dim;
        const rows = s.pre.x.len / 4;
        const y = try t.makeOut(rows * d);
        try t.m.ops.collapseFwd(s.x.x, s.pre.x, y.x, rows, d, !t.m.smooth);
        try t.record(Collapse{ .s = s, .y = y });
        t.m.prof.add(t.m.io, t0, &t.m.prof.collapse_fwd);
        return y;
    }
    fn back(o: Collapse, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.collapse_bwd);
        const d = t.m.c.dim;
        try t.m.ops.collapseBwd(o.s.x.x, o.s.pre.x, o.y.g, o.s.x.g, o.s.pre.g, o.s.pre.x.len / 4, d);
    }
};
const Expand = struct {
    x: V,
    y: V,
    mix: V,
    out: V,
    fn run(t: *Tape, x: V, y: V, mix: V) !V {
        const t0 = t.m.prof.now(t.m.io);
        const d = t.m.c.dim;
        const rows = y.x.len / d;
        const out = try t.makeOut(x.x.len);
        try t.m.ops.expandFwd(x.x, y.x, mix.x, out.x, rows, d, !t.m.smooth);
        try t.record(Expand{ .x = x, .y = y, .mix = mix, .out = out });
        t.m.prof.add(t.m.io, t0, &t.m.prof.expand_fwd);
        return out;
    }
    fn back(o: Expand, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.expand_bwd);
        const d = t.m.c.dim;
        try t.m.ops.expandBwd(o.x.x, o.y.x, o.mix.x, o.out.g, o.x.g, o.y.g, o.mix.g, o.y.x.len / d, d);
    }
};

// Four streams are guaranteed by Config.parse. Recompute the small Sinkhorn history per row.
const Mix = struct {
    x: V,
    sc: V,
    base: V,
    projected: V,
    y: V,
    pre: V,
    fn run(t: *Tape, x: V, h: HC) !Mix {
        const d = 4 * t.m.c.dim;
        const n = x.x.len / d;
        const projected = try t.project(x, .{ .dense = h.matrix, .input = d, .output = 24, .groups = 1 });
        const o = Mix{ .x = x, .sc = try t.read(h.scale, 0, 3), .base = try t.read(h.base, 0, 24), .projected = projected, .y = try t.makeOut(n * 24), .pre = try t.makeOut(n * 4) };
        const t0 = t.m.prof.now(t.m.io);
        try t.m.ops.mixFwd(o.x.x, o.projected.x, o.sc.x, o.base.x, o.y.x, o.pre.x, n, d, t.m.c.hc_iters, t.m.c.eps, t.m.c.hc_eps);
        t.m.prof.add(t.m.io, t0, &t.m.prof.mix_fwd);
        try t.record(o);
        return o;
    }
    fn back(o: Mix, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.mix_bwd);
        const d = 4 * t.m.c.dim;
        const n = o.pre.x.len / 4;
        try t.m.ops.mixBwd(o.x.x, o.projected.x, o.sc.x, o.base.x, o.y.x, o.pre.x, o.y.g, o.pre.g, o.x.g, o.projected.g, o.sc.g, o.base.g, n, d, t.m.c.hc_iters, t.m.c.eps, t.m.c.hc_eps);
    }
};

const Gate = struct {
    x: V,
    kv: V,
    y: V,
    qk: []const f32,
    fn run(t: *Tape, x: V, l: Layer, rows: []f32) !V {
        const input = V{ .x = rows, .g = if (t.grads != null) try zeros(t.a, rows.len) else &.{} };
        const o = Gate{ .x = x, .kv = try t.act(try t.project(input, l.en.?)), .y = try t.makeOut(x.x.len), .qk = l.qk };
        const t0 = t.m.prof.now(t.m.io);
        const d = t.m.c.dim;
        try t.m.ops.gateFwd(o.x.x, o.kv.x, o.qk, o.y.x, o.x.x.len / (4 * d), d, t.m.c.eps, !t.m.smooth);
        t.m.prof.add(t.m.io, t0, &t.m.prof.gate_fwd);
        try t.record(o);
        return o.y;
    }
    fn back(o: Gate, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.gate_bwd);
        const d = t.m.c.dim;
        try t.m.ops.gateBwd(o.x.x, o.kv.x, o.qk, o.y.g, o.x.g, o.kv.g, o.x.x.len / (4 * d), d, t.m.c.eps);
    }
    fn apply(o: Gate, c: Config, reverse: bool) void {
        const d: usize = c.dim;
        for (0..o.x.x.len / d) |i| {
            const x = o.x.row(i, d);
            const y = o.y.row(i, d);
            const k = o.kv.row(i / 4 * 5 + i % 4, d);
            const v = o.kv.row(i / 4 * 5 + 4, d);
            const w = o.qk[i % 4 * d ..][0..d];
            const a = 1 / @sqrt(dot(x.x, x.x) / fl(d) + c.eps);
            const b = 1 / @sqrt(dot(k.x, k.x) / fl(d) + c.eps);
            const s = a * b / @sqrt(fl(d));
            var z: f32 = 0;
            for (x.x, k.x, w) |u, h, f| z += u * h * f;
            z *= s;
            const mag = @sqrt(@max(@abs(z), 1e-6));
            const gate = sigmoid(if (z < 0) -mag else mag);
            if (!reverse) {
                @memcpy(y.x, x.x);
                axpy(y.x, v.x, gate);
                continue;
            }
            axpy(x.g, y.g, 1);
            axpy(v.g, y.g, gate);
            if (@abs(z) <= 1e-6) continue;
            // The signed square root is increasing on both sides of zero.
            const dz = dot(y.g, v.x) * gate * (1 - gate) * 0.5 / mag;
            for (0..d) |j| {
                x.g[j] += dz * (s * w[j] * k.x[j] - z * a * a * x.x[j] / fl(d));
                k.g[j] += dz * (s * w[j] * x.x[j] - z * b * b * k.x[j] / fl(d));
            }
        }
    }
};

const Rope = struct {
    x: V,
    y: V,
    cs: []const f32,
    sn: []const f32,
    heads: usize,
    d: usize,
    inverse: bool,
    add_dx: bool = true,
    fn run(t: *Tape, b: *Batch, x: V, heads: usize, d: usize, len: usize, stride: usize, inverse: bool, compressed: bool) !V {
        return runOpt(t, b, x, heads, d, len, stride, inverse, compressed, true, false);
    }
    fn runOpt(t: *Tape, b: *Batch, x: V, heads: usize, d: usize, len: usize, stride: usize, inverse: bool, compressed: bool, add_dx: bool, raw_y_grad: bool) !V {
        const t0 = t.m.prof.now(t.m.io);
        const tbl = try b.ropeTables(t.m.c, len, stride, compressed);
        const y = if (raw_y_grad) try t.makeOutRaw(x.x.len) else try t.makeOut(x.x.len);
        const o = Rope{ .x = x, .y = y, .cs = tbl.cs, .sn = tbl.sn, .heads = heads, .d = d, .inverse = inverse, .add_dx = add_dx };
        try t.m.ops.ropeRotateOut(o.x.x, o.y.x, o.cs, o.sn, o.heads, o.d, t.m.c.rope_dim, o.inverse, o.inverse and !t.m.smooth, !t.m.smooth);
        try t.record(o);
        t.m.prof.add(t.m.io, t0, &t.m.prof.rope_fwd);
        return o.y;
    }
    fn back(o: Rope, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.rope_bwd);
        if (o.add_dx) {
            try t.m.ops.ropeBwdAdd(o.y.g, o.x.g, o.cs, o.sn, o.heads, o.d, t.m.c.rope_dim, o.inverse);
        } else {
            try t.m.ops.ropeRotateOut(o.y.g, o.x.g, o.cs, o.sn, o.heads, o.d, t.m.c.rope_dim, !o.inverse, false, false);
        }
    }
};
const RopeInPlace = struct {
    x: V,
    cs: []const f32,
    sn: []const f32,
    heads: usize,
    d: usize,
    inverse: bool,
    fn run(t: *Tape, b: *Batch, x: V, heads: usize, d: usize, len: usize, stride: usize, inverse: bool, compressed: bool) !V {
        const t0 = t.m.prof.now(t.m.io);
        const tbl = try b.ropeTables(t.m.c, len, stride, compressed);
        try t.m.ops.ropeRotateOpt(x.x, tbl.cs, tbl.sn, heads, d, t.m.c.rope_dim, inverse, !t.m.smooth);
        try t.record(RopeInPlace{ .x = x, .cs = tbl.cs, .sn = tbl.sn, .heads = heads, .d = d, .inverse = inverse });
        t.m.prof.add(t.m.io, t0, &t.m.prof.rope_fwd);
        return x;
    }
    fn back(o: RopeInPlace, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t0, &t.m.prof.rope_bwd);
        try t.m.ops.ropeRotateOpt(o.x.g, o.cs, o.sn, o.heads, o.d, t.m.c.rope_dim, !o.inverse, false);
    }
};
const Compress = struct {
    kv: V,
    gate: V,
    y: V,
    len: usize,
    ratio: usize,
    fn run(t: *Tape, x: V, l: Layer, len: usize, ratio: usize) !V {
        const kv = try t.project(x, l.ckv);
        if (ratio == 1) return t.norm(try t.act(kv), l.cn);
        const d = t.m.c.head_dim;
        const o = Compress{ .kv = kv, .gate = try t.project(x, l.cgate), .y = try t.make(kv.x.len / d / len * (len / ratio) * d), .len = len, .ratio = ratio };
        o.apply(d, false);
        try t.record(o);
        return t.norm(try t.act(o.y), l.cn);
    }
    fn back(o: Compress, t: *Tape) !void {
        o.apply(t.m.c.head_dim, true);
    }
    fn apply(o: Compress, d: usize, reverse: bool) void {
        const n = o.len / o.ratio;
        var buf: [128]f32 = undefined;
        const p = buf[0..o.ratio];
        for (0..o.y.x.len / d) |r| for (0..d) |j| {
            const idx = (r / n * o.len + r % n * o.ratio) * d + j;
            for (p, 0..) |*v, i| v.* = o.gate.x[idx + i * d];
            softmax(p);
            var sum: f32 = 0;
            for (p, 0..) |v, i| sum += v * o.kv.x[idx + i * d];
            if (!reverse) {
                o.y.x[r * d + j] = sum;
                continue;
            }
            for (p, 0..) |v, i| {
                const k = idx + i * d;
                const g = o.y.g[r * d + j] * v;
                o.kv.g[k] += g;
                o.gate.g[k] += g * (o.kv.x[k] - sum);
            }
        };
    }
};
const Saved = struct {
    input: Stream = .{ .x = .{}, .pre = .{} },
    stream_bf16: []u16 = &.{},
    moe: []f32 = &.{},
    moe_bf16: []u16 = &.{},
    rows: []f32 = &.{},
    ckv: V = .{},
    sel: []i32 = &.{},
};
const RopeCacheEntry = struct { len: usize, stride: usize, compressed: bool, cs: []f32, sn: []f32 };
const Batch = struct {
    a: A,
    cpu_a: A,
    len: usize,
    saved: []Saved,
    keys: []f32 = &.{},
    cand: []bool = &.{},
    counts: ?[]u64 = null,
    training: bool = false,
    rope_cache: [8]RopeCacheEntry = undefined,
    rope_cache_len: usize = 0,

    fn ropeTables(b: *Batch, c: Config, len: usize, stride: usize, compressed: bool) !RopeCacheEntry {
        for (b.rope_cache[0..b.rope_cache_len]) |e| {
            if (e.len == len and e.stride == stride and e.compressed == compressed) return e;
        }
        const base = if (compressed) c.compress_rope_theta else c.rope_theta;
        const rd: f64 = @floatFromInt(c.rope_dim);
        const orig: f64 = @floatFromInt(c.yarn_orig);
        const pairs = c.rope_dim / 2;
        const cs = try b.a.alloc(f32, len * pairs);
        const sn = try b.a.alloc(f32, cs.len);
        for (0..pairs) |j| {
            const jf: f64 = @floatFromInt(j);
            var freq = std.math.pow(f64, base, -2 * jf / rd);
            if (compressed and orig > 0) {
                const lo = @max(0, @floor(rd * @log(orig / (c.beta_fast * 2 * std.math.pi)) / (2 * @log(base))));
                const hi = @min(rd - 1, @ceil(rd * @log(orig / (c.beta_slow * 2 * std.math.pi)) / (2 * @log(base))));
                const ramp = std.math.clamp((jf - lo) / @max(hi - lo, 1e-3), 0, 1);
                freq *= 1 - ramp + ramp / c.yarn_factor;
            }
            for (0..len) |r| {
                const angle: f32 = @floatCast(freq * @as(f64, @floatFromInt(r * stride)));
                cs[r * pairs + j] = @cos(angle);
                sn[r * pairs + j] = @sin(angle);
            }
        }
        const entry = RopeCacheEntry{ .len = len, .stride = stride, .compressed = compressed, .cs = cs, .sn = sn };
        if (b.rope_cache_len < b.rope_cache.len) {
            b.rope_cache[b.rope_cache_len] = entry;
            b.rope_cache_len += 1;
        }
        return entry;
    }
};
const Rank = struct {
    scores: []const f32,
    fn less(r: Rank, a: usize, b: usize) bool {
        return r.scores[a] > r.scores[b] or (r.scores[a] == r.scores[b] and a < b);
    }
    // Partition around the kth id. Bound adversarial partitions by falling back to pdqsort.
    fn partition(r: Rank, ids: []usize, k: usize) void {
        for (ids, 0..) |*v, i| v.* = i;
        if (k == 0 or k >= ids.len) return;
        var lo: usize = 0;
        var hi = ids.len;
        var budget = ids.len * 4;
        while (hi - lo > 16 and hi - lo <= budget) {
            budget -= hi - lo;
            const mid = lo + (hi - lo) / 2;
            const pivot = ids[mid];
            std.mem.swap(usize, &ids[mid], &ids[hi - 1]);
            var split = lo;
            for (lo..hi - 1) |j| {
                if (r.less(ids[j], pivot)) {
                    std.mem.swap(usize, &ids[split], &ids[j]);
                    split += 1;
                }
            }
            std.mem.swap(usize, &ids[split], &ids[hi - 1]);
            if (split == k - 1) return;
            if (split < k) lo = split + 1 else hi = split;
        }
        std.mem.sortUnstable(usize, ids[lo..hi], r, less);
    }
    fn top(scores: []const f32, ids: []usize, k: usize) void {
        const rank = Rank{ .scores = scores };
        rank.partition(ids, k);
        std.mem.sortUnstable(usize, ids[0..@min(k, ids.len)], rank, less);
    }
};

const Selection = struct {
    scores: []const f32,
    sel: []i32,
    source: []bool,
    ids: []usize,
    maxima: []f32,
    workers: usize,
    start: usize,
    len: usize,
    ratio: usize,
    width: usize,
    keep: usize,

    fn run(job: *Selection, worker: usize) void {
        const n = job.len / job.ratio;
        const rows = job.scores.len / n;
        const k = job.sel.len / rows;
        const blocks = (n - 1) / job.width + 1;
        const ids = job.ids[worker * n ..][0..n];
        var i = worker;
        while (i < rows) : (i += job.workers) {
            const limit = ((job.start + i) % job.len + 1) / job.ratio;
            if (limit == 0) continue;
            const scores = job.scores[i * n ..][0..limit];
            if (job.source.len != 0) {
                const nb = (limit - 1) / job.width + 1;
                const bs = job.maxima[worker * blocks ..][0..nb];
                @memset(bs, -std.math.inf(f32));
                for (scores, 0..) |s, j| bs[j / job.width] = @max(bs[j / job.width], s);
                bs[nb - 1] = std.math.inf(f32);
                const rank = Rank{ .scores = bs };
                rank.partition(ids[0..nb], job.keep);
                for (ids[0..@min(nb, job.keep)]) |j| job.source[(job.start + i) * blocks + j] = true;
            }
            const rank = Rank{ .scores = scores };
            const count = @min(k, limit);
            if (count == 0) continue;
            // Scan in key order, including masked slots in the rank before padding.
            var last: usize = undefined;
            if (count < limit) {
                rank.partition(ids[0..limit], count);
                last = ids[count - 1];
            }
            var u: usize = 0;
            for (scores, 0..) |s, j| {
                if (count < limit and rank.less(last, j)) continue;
                if (std.math.isFinite(s)) job.sel[i * k + u] = @intCast(j);
                u += 1;
                if (u == count) break;
            }
        }
    }
};

// Index keys, block masks and final selections are detached from the training graph.
fn select(t: *Tape, b: *Batch, l: usize, x: V, qr: V, lat: V) !void {
    const t0 = t.m.prof.now(t.m.io);
    defer t.m.prof.add(t.m.io, t0, &t.m.prof.select);
    const c = t.m.c;
    const layer = t.m.layers[l];
    const r: usize = c.ratios[l];
    const n = b.len / r;
    if (n == 0) return;
    const d: usize = c.index_head_dim;
    const h: usize = c.index_heads;
    const rows = x.x.len / c.dim;
    if (c.isOwner(l)) {
        const key = try t.norm(try t.projectAct(lat, layer.ik), layer.ikn);
        const k = try RopeInPlace.run(t, b, key, 1, d, n, r, false, true);
        try t.m.ops.fp4Round(k.x, 32, false);
        b.keys = try b.a.dupe(f32, k.x);
    }
    if (b.keys.len != rows / b.len * n * d) return error.IndexShapeMismatch;
    const qi = try RopeInPlace.run(t, b, try t.projectAct(qr, layer.iq), h, d, b.len, 1, false, true);
    try t.m.ops.fp4Round(qi.x, 32, false);
    const w = try t.projectAct(x, layer.ip);
    const scale_ = 1 / @sqrt(fl(d * h));
    const k = @min(n, c.index_topk);
    const sel = try b.a.alloc(i32, rows * k);
    @memset(sel, -1);
    b.saved[l].sel = sel;
    const source = c.cand_source >= 0 and l == c.cand_source;
    const use = c.cand_source >= 0 and l > c.cand_source;
    const width: usize = @max(1, c.cand_block_size);
    const blocks = (n + width - 1) / width;
    if (source) {
        b.cand = try b.a.alloc(bool, rows * blocks);
        @memset(b.cand, false);
    }
    if (use and b.cand.len != rows * blocks) return error.IndexShapeMismatch;
    const cap = @min(rows, @max(1, (128 << 20) / @sizeOf(f32) / n));
    var scores_tmp = Arena.init(t.m.a);
    defer scores_tmp.deinit();
    const sa = if (t.m.scratch_arena) |u| blk: {
        u.reset();
        break :blk u.allocator();
    } else scores_tmp.allocator();
    defer if (t.m.scratch_arena) |u| u.reset();
    const scores = try sa.alloc(f32, cap * n);
    const workers = if (rows >= 256) @min(16, std.Thread.getCpuCount() catch 4) else 1;
    const ids = try t.a.alloc(usize, workers * n);
    const maxima = try t.a.alloc(f32, if (source) workers * blocks else 0);
    const pool = if (workers > 1) try Pool.init(t.m.a, workers - 1) else null;
    defer if (pool) |p| p.deinit();
    var start: usize = 0;
    while (start < rows) : (start += cap) {
        const end = @min(rows, start + cap);
        const chunk = scores[0 .. (end - start) * n];
        const mask = if (use) b.cand[start * blocks .. end * blocks] else &.{};
        try t.m.ops.dsaIndexScores(.{
            .seq_len = b.len,
            .heads = h,
            .dim = d,
            .ratio = r,
            .block_width = width,
            .scale = scale_,
            .row_offset = start,
        }, qi.x[start * h * d .. end * h * d], b.keys, w.x[start * h .. end * h], mask, chunk);
        var job = Selection{
            .scores = chunk,
            .sel = sel[start * k .. end * k],
            .source = if (source) b.cand else &.{},
            .ids = ids,
            .maxima = maxima,
            .workers = workers,
            .start = start,
            .len = b.len,
            .ratio = r,
            .width = width,
            .keep = c.cand_blocks,
        };
        if (pool) |p| p.run(workers, &job, Selection.run) else job.run(0);
    }
}

const Attention = struct {
    input: tune.Mqa,
    grad: tune.MqaGrad,
    y: V,
    lse: []f32,

    fn run(t: *Tape, q: V, kv: V, ckv: V, sink: V, sel: []const i32, len: usize) !V {
        const c = t.m.c;
        const o = Attention{
            .input = .{ .q = q.x, .kv = kv.x, .ckv = ckv.x, .sink = sink.x, .sel = sel, .dim = c.head_dim, .seq_len = len, .window = c.window },
            .grad = .{ .dq = q.g, .dkv = kv.g, .dckv = ckv.g, .dsink = sink.g },
            .y = try t.makeOutRaw(q.x.len),
            .lse = try t.a.alloc(f32, q.x.len / c.head_dim),
        };
        const t0 = t.m.prof.now(t.m.io);
        try t.m.ops.sparseMqaAttnFwd(o.input, o.y.x, o.lse);
        t.m.prof.add(t.m.io, t0, &t.m.prof.attn_fwd);
        try t.record(o);
        return o.y;
    }
    fn back(o: Attention, t: *Tape) !void {
        const t0 = t.m.prof.now(t.m.io);
        try t.m.ops.sparseMqaAttnBwd(o.input, o.y.x, o.y.g, o.lse, o.grad);
        t.m.prof.add(t.m.io, t0, &t.m.prof.attn_bwd);
    }
};
fn attention(t: *Tape, b: *Batch, l: usize, x: V) !V {
    const layer = t.m.layers[l];
    const c = t.m.c;
    const r = c.ratios[l];
    const d = c.head_dim;
    const qr = try t.norm(try t.projectAct(x, layer.qa), layer.qn);
    const q = try RopeInPlace.run(t, b, try t.projectAct(qr, layer.qb), c.heads, d, b.len, 1, false, r != 0);
    const kv = try RopeInPlace.run(t, b, try t.norm(try t.projectAct(x, layer.kv), layer.kn), 1, d, b.len, 1, false, r != 0);
    if (!t.m.smooth) try t.m.ops.fp8Round(kv.x, 32);
    var ckv: V = .{};
    var sel: []i32 = &.{};
    if (r != 0 and b.len >= r) {
        const src = c.latest(l, Config.isKvSource);
        const saved = &b.saved[src];
        var lat: V = .{};
        if (src == l) {
            lat = try Compress.run(t, x, layer, b.len, r);
            ckv = try Rope.run(t, b, lat, 1, d, b.len / r, r, false, true);
            if (!t.m.smooth) try t.m.ops.fp4Round(ckv.x, 16, true);
            if (t.grads == null) saved.ckv = try ckv.copy(b.a) else if (saved.ckv.g.len != 0) {
                try t.m.ops.axpyF32(ckv.g, saved.ckv.g, 1);
                saved.ckv.g = &.{};
            }
        } else {
            if (t.grads != null and saved.ckv.g.len == 0) saved.ckv.g = try zeros(b.a, saved.ckv.x.len);
            ckv = saved.ckv;
        }
        if (t.grads == null and c.isIndexSource(l)) try select(t, b, l, x, qr, lat);
        sel = b.saved[c.latest(l, Config.isIndexSource)].sel;
    }
    const sink = try t.read(layer.sink, 0, c.heads);
    const out = try Attention.run(t, q, kv, ckv, sink, sel, b.len);
    const oa_direct = layer.oa.codes != null or layer.oa.groups == 1;
    const ob_direct = layer.ob.codes != null or layer.ob.groups == 1;
    const rotated = try Rope.runOpt(t, b, out, c.heads, d, b.len, 1, true, r != 0, false, oa_direct);
    if (!t.m.smooth) try t.m.ops.fp8Round(rotated.x, 32);
    const oa_out = try t.projectOpt(rotated, layer.oa, !t.m.smooth, !oa_direct, ob_direct);
    return try t.projectOpt(oa_out, layer.ob, !t.m.smooth, !ob_direct, false);
}

const ExpertScale = struct {
    w: Weight,
    offset: usize,
    fold: tune.Fold,
    v: V,

    fn read(t: *Tape, w: Weight, first: usize, count: usize) !V {
        const offset = first * w.width;
        const base = try t.a.alloc(f32, count * w.width);
        for (base, offset..) |*v, i| v.* = w.t.at(i);
        const ids = try t.a.alloc(u32, count);
        @memset(ids, if (w.group != null) @intCast(w.gi) else 0);
        const start = w.unit * t.m.c.experts + w.first + first;
        const fold = tune.Fold{
            .base = base,
            .delta = if (w.param) |p| t.p[p].data[w.offset + offset ..][0..base.len] else null,
            .scales = if (w.group) |p| t.p[p].data else &.{1},
            .keep = t.m.keep[start..][0..count],
            .ids = ids,
        };
        const v = try t.make(base.len);
        try t.m.ops.foldGroupScales(fold, v.x);
        if (w.param != null or w.group != null) try t.record(ExpertScale{ .w = w, .offset = w.offset + offset, .fold = fold, .v = v });
        return v;
    }

    fn back(o: ExpertScale, t: *Tape) !void {
        const dd = try t.a.alloc(f32, if (o.w.param != null) o.v.g.len else 0);
        const ds = try t.a.alloc(f32, o.fold.scales.len);
        try t.m.ops.expertGradFold(o.fold, o.v.g, dd, ds);
        if (o.w.param) |p| axpy(t.grads.?[p].data[o.offset..][0..dd.len], dd, 1);
        if (o.w.group) |p| axpy(t.grads.?[p].data, ds, 1);
    }
};

const ExpertLinear = struct {
    starts: []const u32,
    inner: []f16,
    x: V,
    y: V,
    su: V,
    sv: V,
    z: []f32,

    fn run(t: *Tape, x: V, b: Bank, first: usize, starts: []const u32) !V {
        const count = starts.len - 1;
        if (count == 1) return t.linear(x, b, first, 1);
        const su = try ExpertScale.read(t, b.su, first, count);
        const sv = try ExpertScale.read(t, b.sv, first, count);
        const y = try t.make(@as(usize, starts[count]) * b.output);
        const o = ExpertLinear{ .starts = starts, .inner = try b.decode(t.m, t.a, first, count), .su = su, .sv = sv, .x = x, .y = y, .z = if (t.grads != null) try t.a.alloc(f32, y.x.len) else y.x };
        try o.multiply(t, false);
        try t.record(o);
        return y;
    }

    fn back(o: ExpertLinear, t: *Tape) !void {
        try o.multiply(t, true);
    }

    fn multiply(o: ExpertLinear, t: *Tape, reverse: bool) !void {
        const left = if (reverse) o.sv else o.su;
        const right = if (reverse) o.su else o.sv;
        const src = if (reverse) o.y.g else o.x.x;
        const count = o.starts.len - 1;
        const k = left.x.len / count;
        const n = right.x.len / count;
        const rows = src.len / k;
        var tmp = Arena.init(t.m.a);
        defer tmp.deinit();
        const a = tmp.allocator();
        const buf = try a.alloc(f32, src.len);
        for (0..count) |e| for (o.starts[e]..o.starts[e + 1]) |r| {
            for (0..k) |j| {
                const i = r * k + j;
                buf[i] = src[i] * left.x[e * k + j];
                if (reverse) left.g[e * k + j] += src[i] * o.z[i];
            }
        };
        try t.m.ops.hadamard128(buf, rows, k);
        const narrow = try a.alloc(f16, src.len);
        for (narrow, buf) |*v, x| v.* = @floatCast(x);
        const z = if (reverse) try a.alloc(f32, rows * n) else o.z;
        try t.m.ops.groupedGemmF16(narrow, o.inner, o.starts, z, k, n, reverse);
        for (z) |*v| v.* = half(v.*);
        try t.m.ops.hadamard128(z, rows, n);
        for (0..count) |e| for (o.starts[e]..o.starts[e + 1]) |r| {
            for (0..n) |j| {
                const i = r * n + j;
                const v = z[i] * right.x[e * n + j];
                if (reverse) {
                    right.g[e * n + j] += z[i] * o.x.x[i];
                    o.x.g[i] += v;
                } else o.y.x[i] = v;
            }
        };
    }
};

const Routed = struct {
    x: V,
    y: V,
    w: V,
    ids: []u32,
    router: V,
    router_bound: ?tune.Bound = null,
    router_trainable: bool = true,
    logits: []f32,
    scores: []f32,
    layer: usize,
    fn run(t: *Tape, b: *Batch, l: usize, x: V) !V {
        const layer = t.m.layers[l];
        const c = t.m.c;
        const n = x.x.len / c.dim;
        const e: usize = c.experts;
        const k: usize = c.top_k;
        const router_trainable = layer.router.param != null or layer.router.group != null;
        const router_v: V = if (!router_trainable and layer.router_f32.len == e * c.dim)
            .{ .x = layer.router_f32 }
        else
            try t.read(layer.router, 0, e * c.dim);
        const router_b: ?tune.Bound = if (!router_trainable) layer.router_f32_gpu else null;
        const o = Routed{
            .x = x,
            .y = try t.make(x.x.len),
            .w = try t.makeOut(n * k),
            .ids = try t.a.alloc(u32, n * k),
            .logits = try t.a.alloc(f32, n * e),
            .router = router_v,
            .router_bound = router_b,
            .router_trainable = router_trainable,
            .scores = try t.a.alloc(f32, n * k),
            .layer = l,
        };
        const t_r0 = t.m.prof.now(t.m.io);
        try t.m.ops.routerGemmFwd(x.x, o.router.x, o.router_bound, layer.bias, layer.bias_gpu, o.logits, o.ids, o.scores, o.w.x, n, c.dim, e, k, c.route_scale);
        if (t.grads == null) if (b.counts) |counts| {
            for (o.ids) |id| counts[l * e + id] += 1;
        };
        t.m.prof.add(t.m.io, t_r0, &t.m.prof.router_fwd);
        if (t.grads == null) try o.experts(t, false);
        try t.record(o);
        const shared = layer.shared;
        const mid = try t.swigluAct(try t.project(x, shared[0]), try t.project(x, shared[2]));
        const y = try t.projectAct(mid, shared[1]);
        if (t.grads == null) {
            try t.m.ops.axpyF32(o.y.x, y.x, 1);
            _ = try t.act(o.y);
            if (b.training) {
                if (t.m.smooth) {
                    b.saved[l].moe = try b.a.dupe(f32, o.y.x);
                } else {
                    b.saved[l].moe_bf16 = try b.cpu_a.alloc(u16, o.y.x.len);
                    try t.m.ops.bf16Pack(o.y.x, b.saved[l].moe_bf16);
                }
            }
        } else {
            if (t.m.smooth) {
                try t.m.ops.copyF32(b.saved[l].moe, o.y.x);
            } else {
                try t.m.ops.bf16Unpack(b.saved[l].moe_bf16, o.y.x);
            }
            try t.record(Add{ .src = y, .dst = o.y });
        }
        return o.y;
    }
    const Add = struct {
        src: V,
        dst: V,
        fn back(o: Add, t: *Tape) !void {
            try t.m.ops.axpyF32(o.src.g, o.dst.g, 1);
        }
    };
    fn back(o: Routed, t: *Tape) !void {
        try o.experts(t, true);
        const t_r0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t_r0, &t.m.prof.router_bwd);
        const c = t.m.c;
        const k: usize = c.top_k;
        const n = o.x.x.len / c.dim;
        const e: usize = c.experts;
        const d_router: ?[]f32 = if (o.router_trainable) o.router.g else null;
        try t.m.ops.routerGemmBwd(o.x.x, o.router.x, o.router_bound, o.logits, o.ids, o.scores, o.w.x, o.w.g, o.x.g, d_router, n, c.dim, e, k, c.route_scale);
    }
    fn foldExpertScaleHost(m: *Model, p: []const Buf, w: Weight, expert_ids: []const u32, out: []f32) !void {
        const width = w.width;
        const scale_val: f32 = if (w.group) |gp| p[gp].data[w.gi] else 1.0;
        const delta_full: ?[]const f32 = if (w.param) |pp| p[pp].data else null;
        const keep_base = w.unit * m.c.experts + w.first;
        for (expert_ids, 0..) |le, slot| {
            const kept = delta_full != null and m.keep[keep_base + le] != 0;
            const src_off = @as(usize, le) * width;
            const dst_off = slot * width;
            for (0..width) |j| {
                const b = w.t.at(src_off + j);
                const u = if (kept) b * (1.0 + delta_full.?[w.offset + src_off + j]) else b;
                const h: f16 = @floatCast(u * scale_val);
                if (!std.math.isFinite(b) or !std.math.isFinite(h)) return error.FoldNonFinite;
                if ((b == 0) != (h == 0) or (b != 0 and (b > 0) != (h > 0))) return error.FoldSignOrZeroCorrupt;
                out[dst_off + j] = h;
            }
        }
    }

    fn gradExpertScaleHost(m: *Model, p: []const Buf, grads: []Buf, w: Weight, expert_ids: []const u32, grad: []const f32) void {
        const width = w.width;
        const scale_val: f32 = if (w.group) |gp| p[gp].data[w.gi] else 1.0;
        const delta_full: ?[]const f32 = if (w.param) |pp| p[pp].data else null;
        const d_param_full: ?[]f32 = if (w.param) |pp| grads[pp].data else null;
        const keep_base = w.unit * m.c.experts + w.first;
        var ds_acc: f32 = 0;
        for (expert_ids, 0..) |le, slot| {
            const k_cov = m.keep[keep_base + le];
            const kept = delta_full != null and k_cov != 0;
            const src_off = @as(usize, le) * width;
            const dst_off = slot * width;
            var e_sum: f32 = 0;
            for (0..width) |j| {
                const b = w.t.at(src_off + j);
                const g_val = grad[dst_off + j];
                if (w.group != null) {
                    const u = if (kept) b * (1.0 + delta_full.?[w.offset + src_off + j]) else b;
                    e_sum += g_val * u;
                }
                if (d_param_full) |dp| {
                    dp[w.offset + src_off + j] += g_val * scale_val * b * k_cov;
                }
            }
            ds_acc += e_sum;
        }
        if (w.group) |gp| grads[gp].data[w.gi] += ds_acc;
    }

    fn experts(o: Routed, t: *Tape, reverse: bool) !void {
        const t_e0 = t.m.prof.now(t.m.io);
        defer t.m.prof.add(t.m.io, t_e0, if (reverse) &t.m.prof.experts_bwd else &t.m.prof.experts_fwd);
        const c = t.m.c;
        const d: usize = c.dim;
        const h: usize = c.moe_inter;
        const k: usize = c.top_k;
        const n_tokens = o.x.x.len / d;
        const slots = try t.a.alloc(usize, o.ids.len);
        const offsets = try t.a.alloc(usize, @as(usize, c.experts) + 1);
        @memset(offsets, 0);
        for (o.ids) |id| offsets[id] += 1;
        for (1..offsets.len) |i| offsets[i] += offsets[i - 1];
        var pos = o.ids.len;
        while (pos != 0) {
            pos -= 1;
            const id = o.ids[pos];
            offsets[id] -= 1;
            slots[offsets[id]] = pos;
        }
        if (t.m.smooth) {
            // Smooth continuous path for finite-difference verification.
            for (t.m.layers[o.layer].groups) |group| {
                var first = group.first;
                while (first < group.first + group.n) : (first += 1) {
                    if (offsets[first] == offsets[first + 1]) continue;
                    var start = offsets[first];
                    while (start < offsets[first + 1]) : (start += 4096) {
                        const stop = @min(start + 4096, offsets[first + 1]);
                        const idx = slots[start..stop];
                        var seg: [2]u32 = .{ 0, @intCast(idx.len) };
                        const e = first - group.first;
                        var tmp = Arena.init(t.m.a);
                        defer tmp.deinit();
                        var sub = Tape{ .a = tmp.allocator(), .m = t.m, .p = t.p, .grads = if (reverse) t.grads else null };
                        const sel = try sub.a.alloc(i32, idx.len);
                        for (sel, idx) |*v, slot| v.* = @intCast(slot / k);
                        const x = try sub.make(idx.len * d);
                        try t.m.ops.gatherRows(o.x.x, sel, x.x, d);
                        const mid = try sub.swiglu(try ExpertLinear.run(&sub, x, group.banks[0], e, &seg), try ExpertLinear.run(&sub, x, group.banks[1], e, &seg));
                        const weighted = try sub.make(mid.x.len);
                        for (idx, 0..) |slot, i| axpy(weighted.row(i, h).x, mid.row(i, h).x, o.w.x[slot]);
                        const boundary = sub.pulls.items.len;
                        const y = try ExpertLinear.run(&sub, weighted, group.banks[2], e, &seg);
                        if (!reverse) {
                            try t.m.ops.scatterAddRows(y.x, sel, o.y.x, d);
                            continue;
                        }
                        try t.m.ops.gatherRows(o.y.g, sel, y.g, d);
                        while (sub.pulls.items.len > boundary) {
                            const p = sub.pulls.pop().?;
                            try p.run(p.ctx, &sub);
                        }
                        for (idx, 0..) |slot, i| {
                            const v = mid.row(i, h);
                            const g = weighted.row(i, h).g;
                            o.w.g[slot] += dot(g, v.x);
                            axpy(v.g, g, o.w.x[slot]);
                        }
                        try sub.reverse();
                        try t.m.ops.scatterAddRows(x.g, sel, o.x.g, d);
                    }
                }
            }
            return;
        }

        // Fast fused path: resolve layer-level x / y / dy / dx ZERO-COPY from UnifiedArena
        // (falling back to one-time pooled staging only if outside arena), and coalesce active
        // experts across empty gaps up to 16 active experts per fused Metal Batch!
        const act_bytes = o.x.x.len * @sizeOf(f32);
        var x_bound: ?tune.Bound = null;
        var y_bound: ?tune.Bound = null;
        var dy_bound: ?tune.Bound = null;
        var dx_bound: ?tune.Bound = null;
        var x_gpu: ?metal.PoolEntry = null;
        var y_gpu: ?metal.PoolEntry = null;
        var dy_gpu: ?metal.PoolEntry = null;
        var dx_gpu: ?metal.PoolEntry = null;
        defer {
            if (t.m.ctx) |ctx| {
                if (dx_gpu) |e| ctx.releasePooled(e);
                if (dy_gpu) |e| ctx.releasePooled(e);
                if (y_gpu) |e| ctx.releasePooled(e);
                if (x_gpu) |e| ctx.releasePooled(e);
            }
        }
        if (t.m.ctx) |ctx| {
            if (t.m.ops.lookupBound(std.mem.sliceAsBytes(o.x.x).ptr, act_bytes)) |b_| {
                x_bound = b_;
            } else {
                x_gpu = try ctx.acquirePooled(act_bytes);
                @memcpy(x_gpu.?.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(o.x.x));
                x_bound = .{ .buffer = x_gpu.?.buf, .offset = 0 };
            }
            if (!reverse) {
                if (t.m.ops.lookupBound(std.mem.sliceAsBytes(o.y.x).ptr, act_bytes)) |b_| {
                    y_bound = b_;
                } else {
                    y_gpu = try ctx.acquirePooled(act_bytes);
                    @memcpy(y_gpu.?.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(o.y.x));
                    y_bound = .{ .buffer = y_gpu.?.buf, .offset = 0 };
                }
            } else {
                if (t.m.ops.lookupBound(std.mem.sliceAsBytes(o.y.g).ptr, act_bytes)) |b_| {
                    dy_bound = b_;
                } else {
                    dy_gpu = try ctx.acquirePooled(act_bytes);
                    @memcpy(dy_gpu.?.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(o.y.g));
                    dy_bound = .{ .buffer = dy_gpu.?.buf, .offset = 0 };
                }
                if (t.m.ops.lookupBound(std.mem.sliceAsBytes(o.x.g).ptr, act_bytes)) |b_| {
                    dx_bound = b_;
                } else {
                    dx_gpu = try ctx.acquirePooled(act_bytes);
                    @memcpy(dx_gpu.?.buf.bytes()[0..act_bytes], std.mem.sliceAsBytes(o.x.g));
                    dx_bound = .{ .buffer = dx_gpu.?.buf, .offset = 0 };
                }
            }
        }

        const use_nax = if (t.m.ctx) |ctx| tune_nax.available(ctx) else false;
        const layer_ref = t.m.layers[o.layer];
        const nax_max_rows = t.m.nax_max_rows;
        const slice_target_rows = t.m.slice_target_rows;

        // Ultra-fast multi-group NAX path: partitions rate groups into <= 14,000-row multi-group slices
        // (2 CBs/layer at 4096 tok, 4 CBs/layer at 8192 tok) so peak GPU scratch stays <= 1.88 GiB
        // (100% hot in BufferPool, zero evictions) with GPU scale fold/grad and concurrent NAX STQ!
        var max_single_group_rows: usize = 0;
        if (layer_ref.expert_all_pinned) {
            for (layer_ref.groups) |g| {
                const gr = offsets[g.first + g.n] - offsets[g.first];
                if (gr > max_single_group_rows) max_single_group_rows = gr;
            }
        }
        if (use_nax and layer_ref.expert_all_pinned and slots.len > 0 and max_single_group_rows <= nax_max_rows) {
            const g0 = layer_ref.groups[0];
            const keep_off = o.layer * @as(usize, c.experts);
            const widths = [6]usize{ d, h, d, h, h, d };
            const makeScaleSpec = struct {
                fn f(p_bufs: []const Buf, w: Weight, base_b: tune.Bound, first_e: usize, slice_e: usize, width: usize) tune.ExpertScaleSpec {
                    return .{
                        .base_f16 = .{ .buffer = base_b.buffer, .offset = base_b.offset + first_e * width * @sizeOf(u16) },
                        .delta = if (w.param) |pp| p_bufs[pp].data[first_e * width ..][0 .. slice_e * width] else null,
                        .group_scales = if (w.group) |gp| p_bufs[gp].data else null,
                    };
                }
            }.f;
            const makeGradSpec = struct {
                fn f(gb: []Buf, w: Weight, first_e: usize, slice_e: usize, width: usize) tune.ExpertScaleGradSpec {
                    return .{
                        .d_delta_accum = if (w.param) |pp| gb[pp].data[first_e * width ..][0 .. slice_e * width] else null,
                        .d_group_scales_accum = if (w.group) |gp| gb[gp].data else null,
                    };
                }
            }.f;

            const token_slot = try t.a.alloc(u32, n_tokens);
            @memset(token_slot, std.math.maxInt(u32));

            var gi_start: usize = 0;
            while (gi_start < layer_ref.groups.len) {
                var gi_end = gi_start + 1;
                var slice_rows = offsets[layer_ref.groups[gi_start].first + layer_ref.groups[gi_start].n] - offsets[layer_ref.groups[gi_start].first];
                while (gi_end < layer_ref.groups.len) {
                    const next_g = layer_ref.groups[gi_end];
                    const next_r = offsets[next_g.first + next_g.n] - offsets[next_g.first];
                    if (slice_rows > 0 and slice_rows + next_r > slice_target_rows) break;
                    slice_rows += next_r;
                    gi_end += 1;
                }
                const first_e = layer_ref.groups[gi_start].first;
                const last_g = layer_ref.groups[gi_end - 1];
                const slice_e = (last_g.first + last_g.n) - first_e;
                const row_start = offsets[first_e];
                const row_end = offsets[first_e + slice_e];
                const rows = row_end - row_start;
                gi_start = gi_end;
                if (rows == 0) continue;

                var tmp = Arena.init(t.m.a);
                defer tmp.deinit();
                const ta = if (t.m.scratch_arena) |u| blk: {
                    u.reset();
                    break :blk u.allocator();
                } else tmp.allocator();
                defer if (t.m.scratch_arena) |u| u.reset();

                const seg_u32 = try ta.alloc(u32, slice_e + 1);
                for (0..slice_e + 1) |i| seg_u32[i] = @intCast(offsets[first_e + i] - row_start);

                const slice_slots = slots[row_start..row_end];
                const sel = try ta.alloc(i32, rows);
                const rw = try ta.alloc(f32, rows);
                const active_buf = try ta.alloc(u32, @min(n_tokens, rows));
                const csr_starts_buf = try ta.alloc(u32, active_buf.len + 1);
                const csr_indices_buf = try ta.alloc(u32, rows);
                var n_active: usize = 0;
                for (sel, rw, slice_slots) |*s_out, *w_out, slot| {
                    const tok = slot / k;
                    s_out.* = @intCast(tok);
                    w_out.* = o.w.x[slot];
                    if (token_slot[tok] == std.math.maxInt(u32)) {
                        token_slot[tok] = @intCast(n_active);
                        active_buf[n_active] = @intCast(tok);
                        csr_starts_buf[n_active] = 0;
                        n_active += 1;
                    }
                    csr_starts_buf[token_slot[tok]] += 1;
                }
                for (1..n_active) |u| csr_starts_buf[u] += csr_starts_buf[u - 1];
                csr_starts_buf[n_active] = if (n_active > 0) csr_starts_buf[n_active - 1] else 0;
                var ri = rows;
                while (ri > 0) {
                    ri -= 1;
                    const u = token_slot[@intCast(sel[ri])];
                    csr_starts_buf[u] -= 1;
                    csr_indices_buf[csr_starts_buf[u]] = @intCast(ri);
                }
                for (active_buf[0..n_active]) |tok| token_slot[tok] = std.math.maxInt(u32);

                var grp_buf: [32]tune.LayerExpertGroup = undefined;
                var grp_cnt: usize = 0;
                for (layer_ref.groups) |g| {
                    if (g.first < first_e or g.first >= first_e + slice_e) continue;
                    grp_buf[grp_cnt] = .{
                        .first_expert = @intCast(g.first - first_e),
                        .n_experts = @intCast(g.n),
                        .gate = try g.banks[0].codesSpec(t.m, ta, 0, g.n),
                        .up = try g.banks[1].codesSpec(t.m, ta, 0, g.n),
                        .down = try g.banks[2].codesSpec(t.m, ta, 0, g.n),
                    };
                    grp_cnt += 1;
                }
                const gids_b: ?tune.Bound = if (layer_ref.expert_gids_gpu) |gb| .{
                    .buffer = gb.buffer,
                    .offset = gb.offset + first_e * @sizeOf(u32),
                } else null;
                const keep_b: ?tune.Bound = if (t.m.keep_gpu) |kb| .{
                    .buffer = kb.buffer,
                    .offset = kb.offset + (keep_off + first_e) * @sizeOf(f32),
                } else null;
                const lp = tune.LayerExpertsParams{
                    .experts = slice_e,
                    .in_dim = d,
                    .inter_dim = h,
                    .swiglu_limit = c.swiglu_limit,
                    .groups = grp_buf[0..grp_cnt],
                    .group_ids = layer_ref.expert_gids[first_e..][0..slice_e],
                    .group_ids_bound = gids_b,
                    .keep = t.m.keep[keep_off + first_e ..][0..slice_e],
                    .keep_bound = keep_b,
                    .su_gate = makeScaleSpec(t.p, g0.banks[0].su, layer_ref.expert_base_f16[0].?, first_e, slice_e, widths[0]),
                    .sv_gate = makeScaleSpec(t.p, g0.banks[0].sv, layer_ref.expert_base_f16[1].?, first_e, slice_e, widths[1]),
                    .su_up = makeScaleSpec(t.p, g0.banks[1].su, layer_ref.expert_base_f16[2].?, first_e, slice_e, widths[2]),
                    .sv_up = makeScaleSpec(t.p, g0.banks[1].sv, layer_ref.expert_base_f16[3].?, first_e, slice_e, widths[3]),
                    .su_down = makeScaleSpec(t.p, g0.banks[2].su, layer_ref.expert_base_f16[4].?, first_e, slice_e, widths[4]),
                    .sv_down = makeScaleSpec(t.p, g0.banks[2].sv, layer_ref.expert_base_f16[5].?, first_e, slice_e, widths[5]),
                };
                const io_spec = tune.RaggedMlpIO{
                    .x_full = x_bound.?,
                    .y_full = if (!reverse) y_bound.? else x_bound.?,
                    .dy_full = if (reverse) dy_bound else null,
                    .dx_full = if (reverse) dx_bound else null,
                    .sel = sel,
                    .active_tokens = active_buf[0..n_active],
                    .csr_starts = csr_starts_buf[0 .. n_active + 1],
                    .csr_indices = csr_indices_buf[0..rows],
                };
                t.m.prof.experts_chunks += 1;
                if (!reverse) {
                    try t.m.ops.stqLayerExpertsFwd(rw, seg_u32, lp, io_spec);
                } else {
                    const d_rw = try ta.alloc(f32, rows);
                    const g_bufs = t.grads.?;
                    const lgrads = tune.LayerExpertsGrads{
                        .d_route_w_out = d_rw,
                        .su_gate = makeGradSpec(g_bufs, g0.banks[0].su, first_e, slice_e, widths[0]),
                        .sv_gate = makeGradSpec(g_bufs, g0.banks[0].sv, first_e, slice_e, widths[1]),
                        .su_up = makeGradSpec(g_bufs, g0.banks[1].su, first_e, slice_e, widths[2]),
                        .sv_up = makeGradSpec(g_bufs, g0.banks[1].sv, first_e, slice_e, widths[3]),
                        .su_down = makeGradSpec(g_bufs, g0.banks[2].su, first_e, slice_e, widths[4]),
                        .sv_down = makeGradSpec(g_bufs, g0.banks[2].sv, first_e, slice_e, widths[5]),
                    };
                    try t.m.ops.stqLayerExpertsBwd(rw, seg_u32, lp, lgrads, io_spec);
                    for (slice_slots, d_rw) |slot, dw| o.w.g[slot] += dw;
                }
            }
            if (!reverse) {
                if (y_gpu) |yg| @memcpy(std.mem.sliceAsBytes(o.y.x), yg.buf.bytes()[0..act_bytes]);
            } else {
                if (dx_gpu) |dxg| @memcpy(std.mem.sliceAsBytes(o.x.g), dxg.buf.bytes()[0..act_bytes]);
            }
            return;
        }

        const max_e_cap: usize = if (use_nax) @max(c.experts, 16) else 16;
        const max_rows_cap: usize = if (use_nax) nax_max_rows else 4096;
        const token_slot = try t.a.alloc(u32, n_tokens);
        @memset(token_slot, std.math.maxInt(u32));
        const active_buf = try t.a.alloc(u32, @min(n_tokens, max_rows_cap));
        const csr_starts_buf = try t.a.alloc(u32, active_buf.len + 1);
        const csr_indices_buf = try t.a.alloc(u32, max_rows_cap);
        const active_experts = try t.a.alloc(u32, c.experts);
        const seg = try t.a.alloc(u32, max_e_cap + 1);

        for (t.m.layers[o.layer].groups) |group| {
            const pinned = group.banks[0].codes != null and group.banks[0].codes.?.gpu != null and
                group.banks[1].codes != null and group.banks[1].codes.?.gpu != null and
                group.banks[2].codes != null and group.banks[2].codes.?.gpu != null;
            const max_chunk_experts: usize = if (use_nax and pinned) group.n else 16;
            const max_chunk_rows: usize = if (use_nax and pinned) nax_max_rows else 4096;
            var n_act_e: usize = 0;
            for (0..group.n) |le| {
                const ge = group.first + le;
                if (offsets[ge] < offsets[ge + 1]) {
                    active_experts[n_act_e] = @intCast(le);
                    n_act_e += 1;
                }
            }
            var ci: usize = 0;
            while (ci < n_act_e) {
                const first_ge = group.first + active_experts[ci];
                var cj = ci + 1;
                while (cj < n_act_e and cj - ci < max_chunk_experts) {
                    const next_ge = group.first + active_experts[cj];
                    if (offsets[next_ge + 1] - offsets[first_ge] > max_chunk_rows) break;
                    cj += 1;
                }
                const chunk_e = active_experts[ci..cj];
                const count = chunk_e.len;
                const last_ge = group.first + chunk_e[count - 1];
                const chunk_start = offsets[first_ge];
                const chunk_end = offsets[last_ge + 1];

                var start = chunk_start;
                while (start < chunk_end) : (start += max_chunk_rows) {
                    const stop = @min(start + max_chunk_rows, chunk_end);
                    const idx = slots[start..stop];
                    const rows = idx.len;
                    const starts = seg[0 .. count + 1];
                    starts[0] = 0;
                    if (count == 1) {
                        starts[1] = @intCast(rows);
                    } else {
                        for (chunk_e, 0..) |le, u| {
                            starts[u + 1] = @intCast(offsets[group.first + le + 1] - start);
                        }
                    }

                    var tmp = Arena.init(t.m.a);
                    defer tmp.deinit();
                    const ta = if (t.m.scratch_arena) |u| blk: {
                        u.reset();
                        break :blk u.allocator();
                    } else tmp.allocator();
                    defer if (t.m.scratch_arena) |u| u.reset();

                    const sel = try ta.alloc(i32, rows);
                    const rw = try ta.alloc(f32, rows);
                    for (sel, rw, idx) |*s_out, *w_out, slot| {
                        s_out.* = @intCast(slot / k);
                        w_out.* = o.w.x[slot];
                    }

                    const su_gate = try ta.alloc(f32, count * d);
                    const sv_gate = try ta.alloc(f32, count * h);
                    const su_up = try ta.alloc(f32, count * d);
                    const sv_up = try ta.alloc(f32, count * h);
                    const su_down = try ta.alloc(f32, count * h);
                    const sv_down = try ta.alloc(f32, count * d);
                    try foldExpertScaleHost(t.m, t.p, group.banks[0].su, chunk_e, su_gate);
                    try foldExpertScaleHost(t.m, t.p, group.banks[0].sv, chunk_e, sv_gate);
                    try foldExpertScaleHost(t.m, t.p, group.banks[1].su, chunk_e, su_up);
                    try foldExpertScaleHost(t.m, t.p, group.banks[1].sv, chunk_e, sv_up);
                    try foldExpertScaleHost(t.m, t.p, group.banks[2].su, chunk_e, su_down);
                    try foldExpertScaleHost(t.m, t.p, group.banks[2].sv, chunk_e, sv_down);

                    const banks = tune.RaggedMlpBanks{
                        .gate = try group.banks[0].codesSpecIndexed(t.m, ta, chunk_e),
                        .up = try group.banks[1].codesSpecIndexed(t.m, ta, chunk_e),
                        .down = try group.banks[2].codesSpecIndexed(t.m, ta, chunk_e),
                        .su_gate = su_gate,
                        .sv_gate = sv_gate,
                        .su_up = su_up,
                        .sv_up = sv_up,
                        .su_down = su_down,
                        .sv_down = sv_down,
                        .in_dim = d,
                        .inter_dim = h,
                        .swiglu_limit = c.swiglu_limit,
                    };

                    var gpu_io: ?tune.RaggedMlpIO = null;
                    var n_active: usize = 0;
                    if (t.m.ctx != null) {
                        for (sel) |id| {
                            const tok: usize = @intCast(id);
                            if (token_slot[tok] == std.math.maxInt(u32)) {
                                token_slot[tok] = @intCast(n_active);
                                active_buf[n_active] = @intCast(tok);
                                csr_starts_buf[n_active] = 0;
                                n_active += 1;
                            }
                            csr_starts_buf[token_slot[tok]] += 1;
                        }
                        for (1..n_active) |u| csr_starts_buf[u] += csr_starts_buf[u - 1];
                        csr_starts_buf[n_active] = if (n_active > 0) csr_starts_buf[n_active - 1] else 0;
                        var ri = rows;
                        while (ri > 0) {
                            ri -= 1;
                            const u = token_slot[@intCast(sel[ri])];
                            csr_starts_buf[u] -= 1;
                            csr_indices_buf[csr_starts_buf[u]] = @intCast(ri);
                        }
                        gpu_io = .{
                            .x_full = x_bound.?,
                            .y_full = if (!reverse) y_bound.? else x_bound.?,
                            .dy_full = if (reverse) dy_bound else null,
                            .dx_full = if (reverse) dx_bound else null,
                            .sel = sel,
                            .active_tokens = active_buf[0..n_active],
                            .csr_starts = csr_starts_buf[0 .. n_active + 1],
                            .csr_indices = csr_indices_buf[0..rows],
                        };
                    }
                    defer if (t.m.ctx != null) {
                        for (active_buf[0..n_active]) |tok| token_slot[tok] = std.math.maxInt(u32);
                    };

                    if (!reverse) {
                        t.m.prof.experts_chunks += 1;
                        if (gpu_io != null) {
                            try t.m.ops.stqRaggedMlpFwd(&.{}, rw, starts, banks, &.{}, gpu_io);
                        } else {
                            const x_rows = try ta.alloc(f32, rows * d);
                            const y_rows = try ta.alloc(f32, rows * d);
                            try t.m.ops.gatherRows(o.x.x, sel, x_rows, d);
                            try t.m.ops.stqRaggedMlpFwd(x_rows, rw, starts, banks, y_rows, null);
                            try t.m.ops.scatterAddRows(y_rows, sel, o.y.x, d);
                        }
                        continue;
                    }

                    const d_su_gate = try zeros(ta, count * d);
                    const d_sv_gate = try zeros(ta, count * h);
                    const d_su_up = try zeros(ta, count * d);
                    const d_sv_up = try zeros(ta, count * h);
                    const d_su_down = try zeros(ta, count * h);
                    const d_sv_down = try zeros(ta, count * d);
                    const d_rw = try ta.alloc(f32, rows);
                    const mlp_grads = tune.RaggedMlpGrads{
                        .d_route_w_out = d_rw,
                        .d_su_gate = d_su_gate,
                        .d_sv_gate = d_sv_gate,
                        .d_su_up = d_su_up,
                        .d_sv_up = d_sv_up,
                        .d_su_down = d_su_down,
                        .d_sv_down = d_sv_down,
                    };
                    t.m.prof.experts_chunks += 1;
                    if (gpu_io != null) {
                        try t.m.ops.stqRaggedMlpBwd(&.{}, rw, starts, banks, &.{}, &.{}, mlp_grads, gpu_io);
                    } else {
                        const x_rows = try ta.alloc(f32, rows * d);
                        const dy_rows = try ta.alloc(f32, rows * d);
                        const dx_rows = try ta.alloc(f32, rows * d);
                        try t.m.ops.gatherRows(o.x.x, sel, x_rows, d);
                        try t.m.ops.gatherRows(o.y.g, sel, dy_rows, d);
                        try t.m.ops.stqRaggedMlpBwd(x_rows, rw, starts, banks, dy_rows, dx_rows, mlp_grads, null);
                        try t.m.ops.scatterAddRows(dx_rows, sel, o.x.g, d);
                    }
                    for (idx, d_rw) |slot, dw| o.w.g[slot] += dw;
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[0].su, chunk_e, d_su_gate);
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[0].sv, chunk_e, d_sv_gate);
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[1].su, chunk_e, d_su_up);
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[1].sv, chunk_e, d_sv_up);
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[2].su, chunk_e, d_su_down);
                    gradExpertScaleHost(t.m, t.p, t.grads.?, group.banks[2].sv, chunk_e, d_sv_down);
                }
                ci = cj;
            }
        }
        if (t.m.ctx != null) {
            if (!reverse) {
                if (y_gpu) |yg| @memcpy(std.mem.sliceAsBytes(o.y.x), yg.buf.bytes()[0..act_bytes]);
            } else {
                if (dx_gpu) |dxg| @memcpy(std.mem.sliceAsBytes(o.x.g), dxg.buf.bytes()[0..act_bytes]);
            }
        }
    }
};
fn block(t: *Tape, b: *Batch, l: usize, s: Stream) !Stream {
    const layer = t.m.layers[l];
    const x = if (layer.en != null) try Gate.run(t, s.x, layer, b.saved[l].rows) else s.x;
    const a = try Mix.run(t, x, layer.hc[0]);
    const input = try t.norm(try Collapse.run(t, .{ .x = x, .pre = s.pre }), layer.norms[0]);
    const h = try Expand.run(t, x, try attention(t, b, l, input), a.y);
    const f = try Mix.run(t, h, layer.hc[1]);
    const n = try t.norm(try Collapse.run(t, .{ .x = h, .pre = a.pre }), layer.norms[1]);
    return .{ .x = try Expand.run(t, h, try Routed.run(t, b, l, n), f.y), .pre = f.pre };
}
fn embed(m: *Model, b: *Batch, ids: []const u32) !Stream {
    const d: usize = m.c.dim;
    const s = Stream{
        .x = .{ .x = try b.a.alloc(f32, ids.len * 4 * d) },
        .pre = .{ .x = try b.a.alloc(f32, ids.len * 4) },
    };
    for (ids) |id| if (id >= m.c.vocab) return error.InvalidToken;
    const w_bound: ?tune.Bound = if (m.embed.gpu) |buf| .{ .buffer = buf, .offset = 0 } else null;
    if (m.scales) |sc| {
        const sc_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(sc.raw.?)));
        const bi_u16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(m.biases.raw.?)));
        const sc_bound: ?tune.Bound = if (sc.gpu) |buf| .{ .buffer = buf, .offset = 0 } else null;
        const bi_bound: ?tune.Bound = if (m.biases.gpu) |buf| .{ .buffer = buf, .offset = 0 } else null;
        try m.ops.embedLookup(ids, m.embed.raw.?, w_bound, sc_u16, sc_bound, bi_u16, bi_bound, s.x.x, s.pre.x, d, m.bits, sc.shape[1]);
    } else {
        try m.ops.embedLookup(ids, m.embed.raw.?, w_bound, null, null, null, null, s.x.x, s.pre.x, d, 0, 0);
    }
    const e = m.c.engram;
    if (e.n != 0 and m.executing()) {
        const cols: usize = m.hash.cols();
        const stride = cols * e.n;
        const hashes = try b.a.alloc(u32, ids.len * stride);
        const tokens = try b.a.alloc(u32, ids.len);
        for (tokens, ids) |*v, id| v.* = m.token_map[id];
        for (0..ids.len / b.len) |i| m.hash.rows(&.{}, tokens[i * b.len ..][0..b.len], hashes[i * b.len * stride ..][0 .. b.len * stride]);
        const indices = try b.a.alloc(u32, ids.len * cols);
        for (m.tables.items, 0..) |*table, i| {
            for (0..ids.len) |j| @memcpy(indices[j * cols ..][0..cols], hashes[j * stride + i * cols ..][0..cols]);
            const raw = try table.read(m.a, indices);
            defer raw.deinit(m.a);
            const rows = try b.a.alloc(f32, indices.len * e.head_dim);
            if (raw.w.len != rows.len or raw.s.len != rows.len / 32) return error.ShapeMismatch;
            try m.ops.engramDequantFp8(raw.w, raw.s, rows);
            b.saved[e.layers[i]].rows = rows;
        }
    }
    return s;
}

fn headLoss(m: *Model, p: []const Buf, s: Stream, batch: types.BatchView, chunk: usize, grads: ?[]Buf) !f64 {
    const d: usize = m.c.dim;
    const vocab: usize = m.c.vocab;
    const n = batch.tokens.len;
    const fused_stq_head = m.head.codes != null and !m.head.full_precision and !m.smooth and m.head.cached != null;
    const step = if (fused_stq_head and vocab >= 32768) @min(chunk, @as(usize, 512)) else chunk;
    var sum: f64 = 0;
    var start: usize = 0;
    while (start < n) : (start += @min(step, n - start)) {
        var tmp = Arena.init(m.a);
        defer tmp.deinit();
        const ta = if (m.layer_arena) |la| blk: {
            la.reset();
            break :blk la.allocator();
        } else tmp.allocator();
        defer if (m.layer_arena) |la| la.reset();
        var t = Tape{ .m = m, .a = ta, .p = p, .grads = grads };
        const len = @min(step, n - start);
        const stream = Stream{ .x = s.x.sub(start * 4 * d, len * 4 * d), .pre = s.pre.sub(start * 4, len * 4) };
        const x = try t.norm(try Collapse.run(&t, stream), m.final);
        const top = try t.a.alloc(f32, len * d);
        try m.ops.bf16Unpack(batch.teacher_top_bf16[start * d ..][0 .. len * d], top);
        if (fused_stq_head) {
            const su = try t.read(m.head.su, 0, d);
            const sv = try t.read(m.head.sv, 0, vocab);
            const head_grads: ?tune.HeadKlGrads = if (grads != null) .{
                .dx_out = x.g,
                .d_suh_accum = su.g,
                .d_svh_accum = sv.g,
            } else null;
            sum += try m.ops.stqHeadKlStep(
                x.x,
                m.head.cached.?,
                m.head.cached_gpu,
                su.x,
                sv.x,
                top,
                m.teacher,
                m.teacher_gpu,
                len,
                d,
                vocab,
                fl(n),
                @floatFromInt(n),
                head_grads,
            );
            if (grads != null) try t.reverse();
        } else {
            const y = try t.project(x, m.head);
            const target = try t.a.alloc(f32, len * vocab);
            try m.ops.gemmBf16ToF32Bound(top, m.teacher, m.teacher_gpu, target, len, vocab, d, true);
            sum += try m.ops.klLossAndDLogits(y.x, target, len, vocab, fl(n), @floatFromInt(n));
            if (grads != null) {
                @memcpy(y.g, y.x);
                try t.reverse();
            }
        }
    }
    return sum;
}
fn validate(m: *Model, p: []const Buf) !void {
    if (p.len != m.specs.items.len) return error.ShapeMismatch;
    for (p, m.specs.items) |v, s| if (v.data.len != s.numel) return error.ShapeMismatch;
}
fn unscale(m: *Model, grads: []Buf, unit: usize, denom: f64) void {
    for (m.specs.items, grads) |s, g| if (s.unit_idx == unit) {
        if (!std.math.isFinite(denom) or denom == 0) {
            @memset(g.data, std.math.nan(f32));
        } else for (g.data) |*v| v.* = @floatCast(@as(f64, v.*) / denom);
    };
}
fn elapsed(io: std.Io, then: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(then.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;
}
fn runBatch(m: *Model, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, grads: ?[]Buf, counts: ?[]u64) !types.GradStepResult {
    if (!m.executing()) return error.InvalidMode;
    const n = batch.tokens.len;
    const d: usize = m.c.dim;
    if (chunk == 0 or n == 0 or batch.seq_len == 0 or batch.hidden_dim != d or try std.math.mul(usize, batch.batch_size, batch.seq_len) != n or try std.math.mul(usize, n, d) != batch.teacher_top_bf16.len) return error.InvalidBatch;
    try validate(m, p);
    if (grads) |g| {
        try validate(m, g);
        for (g) |v| @memset(v.data, 0);
    }
    var arena = Arena.init(m.a);
    defer arena.deinit();
    const a = if (m.batch_arena) |ba| blk: {
        ba.reset();
        break :blk ba.allocator();
    } else arena.allocator();
    defer {
        if (m.batch_arena) |ba| ba.trimTo(512 << 20);
        if (m.layer_arena) |la| la.trimTo(1024 << 20);
        if (m.scratch_arena) |sa| sa.trimTo(128 << 20);
    }
    var b = Batch{ .a = a, .cpu_a = arena.allocator(), .saved = try a.alloc(Saved, m.c.layers), .len = batch.seq_len, .counts = counts, .training = grads != null };
    @memset(b.saved, .{});
    m.codes_wait_s = 0;
    m.prof = .{ .enabled = std.c.getenv("SUSHI_TUNE_PROFILE") != null };
    var stage: types.StageTimes = .{};
    var then = std.Io.Timestamp.now(m.io, .awake);
    var s = try embed(m, &b, batch.tokens);
    m.prof.add(m.io, then, &m.prof.embed);
    for (b.saved, 0..) |*checkpoint, l| {
        var tmp = Arena.init(m.a);
        defer tmp.deinit();
        const ta = if (m.layer_arena) |la| blk: {
            la.reset();
            break :blk la.allocator();
        } else tmp.allocator();
        defer if (m.layer_arena) |la| la.reset();
        var t = Tape{ .a = ta, .m = m, .p = p };
        if (b.training) {
            checkpoint.input.pre = try s.pre.copy(a);
            if (m.smooth) checkpoint.input.x = try s.x.copy(a) else {
                checkpoint.stream_bf16 = try b.cpu_a.alloc(u16, s.x.x.len);
                try m.ops.bf16Pack(s.x.x, checkpoint.stream_bf16);
            }
        }
        const next = try block(&t, &b, l, s);
        try m.ops.copyF32(next.x.x, s.x.x);
        @memcpy(s.pre.x, next.pre.x);
    }
    stage.forward_s = elapsed(m.io, then);
    then = std.Io.Timestamp.now(m.io, .awake);
    if (grads != null) {
        s.x.g = try a.alloc(f32, s.x.x.len);
        try m.ops.zeroF32(s.x.g);
        s.pre.g = try zeros(a, s.pre.x.len);
    }
    const loss = try headLoss(m, p, s, batch, chunk, grads);
    if (!std.math.isFinite(loss)) return error.NonFiniteLoss;
    stage.head_s = elapsed(m.io, then);
    m.prof.head = stage.head_s;
    then = std.Io.Timestamp.now(m.io, .awake);
    if (grads) |g| {
        var divisor: f64 = @floatFromInt(n);
        unscale(m, g, m.c.layers, divisor);
        var l: usize = m.c.layers;
        while (l > 0) {
            l -= 1;
            const ratio = m.ops.rescaledCotangent(s.x.g, target);
            divisor *= @as(f64, ratio);
            try m.ops.scaleF32(s.pre.g, ratio);
            for (b.saved[0 .. l + 1]) |saved| if (saved.ckv.g.len > 0) try m.ops.scaleF32(saved.ckv.g, ratio);
            var tmp = Arena.init(m.a);
            defer tmp.deinit();
            const ta = if (m.layer_arena) |la| blk: {
                la.reset();
                break :blk la.allocator();
            } else tmp.allocator();
            defer if (m.layer_arena) |la| la.reset();
            var t = Tape{ .a = ta, .m = m, .p = p, .grads = g };
            var input = b.saved[l].input;
            if (!m.smooth) {
                input.x = .{ .x = s.x.x };
                try m.ops.bf16Unpack(b.saved[l].stream_bf16, input.x.x);
            }
            input.x.g = try t.a.alloc(f32, input.x.x.len);
            try m.ops.zeroF32(input.x.g);
            input.pre.g = try zeros(t.a, input.pre.x.len);
            const out = try block(&t, &b, l, input);
            try m.ops.copyF32(s.x.g, out.x.g);
            @memcpy(out.pre.g, s.pre.g);
            try t.reverse();
            unscale(m, g, l, divisor);
            try m.ops.copyF32(input.x.g, s.x.g);
            @memcpy(s.pre.g, input.pre.g);
        }
        stage.backward_s = elapsed(m.io, then);
    }
    stage.codes_wait_s = m.codes_wait_s;
    m.prof.dump(stage);
    return .{ .mean_kl = loss / @as(f64, @floatFromInt(n)), .n_tokens = n, .stage = stage };
}

fn model(ptr: *anyopaque) *Model {
    return @ptrCast(@alignCast(ptr));
}
fn deinit(ptr: *anyopaque) void {
    model(ptr).destroy();
}
fn hiddenDim(ptr: *anyopaque) usize {
    return model(ptr).c.dim;
}
fn numLayers(ptr: *anyopaque) usize {
    return model(ptr).c.layers;
}
fn numExperts(ptr: *anyopaque) usize {
    return model(ptr).c.experts;
}
fn numUnits(ptr: *anyopaque) usize {
    return numLayers(ptr) + 1;
}
fn paramSpecs(ptr: *anyopaque) []const types.ParamSpec {
    return model(ptr).specs.items;
}
fn teacherHeadSha256(ptr: *anyopaque) [32]u8 {
    return model(ptr).sha;
}
fn initParams(ptr: *anyopaque, a: A) ![]Buf {
    const specs = paramSpecs(ptr);
    const p = try a.alloc(Buf, specs.len);
    var n: usize = 0;
    errdefer {
        for (p[0..n]) |v| a.free(v.data);
        a.free(p);
    }
    for (p, specs) |*v, s| {
        v.data = try a.alloc(f32, s.numel);
        @memset(v.data, if (s.kind == .abs_f32_group_scale) 1 else 0);
        n += 1;
    }
    return p;
}
fn setCoverageWeights(ptr: *anyopaque, weights: []const f32) !void {
    const m = model(ptr);
    if (weights.len != m.keep.len) return error.ShapeMismatch;
    for (weights) |v| if (!(v >= 0 and v <= 1)) return error.InvalidCoverage;
    @memcpy(m.keep, weights);
}
fn evaluate(m: *Model, p: []const Buf, plan: types.PlanRef, idx: []const usize, chunk: usize, counts: ?[]u64, result: *types.EvalResult) !void {
    var batch = try plan.loadBatch(plan.ptr, m.a, idx);
    defer batch.deinit(m.a);
    const step = try runBatch(m, p, batch.view, chunk, 0, null, counts);
    result.kl_sum += step.mean_kl * @as(f64, @floatFromInt(step.n_tokens));
    result.n_tokens += step.n_tokens;
}
fn coveragePass(ptr: *anyopaque, plan: types.PlanRef, idx: []const usize, limit: usize, chunk: usize) !types.CoverageResult {
    const m = model(ptr);
    const p = try initParams(ptr, m.a);
    defer types.freeParamBufs(m.a, p);
    const counts = try m.a.alloc(u64, m.keep.len);
    errdefer m.a.free(counts);
    @memset(counts, 0);
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    var i: usize = 0;
    while (i < idx.len) {
        if (idx[i] >= plan.windowCount(plan.ptr)) return error.InvalidWindow;
        const n = plan.windowTokens(plan.ptr, idx[i]);
        if (n == 0) return error.InvalidWindow;
        var end = i + 1;
        while (end < idx.len and end - i < limit / n and idx[end] < plan.windowCount(plan.ptr) and plan.windowTokens(plan.ptr, idx[end]) == n) end += 1;
        try evaluate(m, p, plan, idx[i..end], chunk, counts, &result);
        i = end;
    }
    return .{ .counts = counts, .n_layers = m.c.layers, .n_experts = m.c.experts, .train_kl = result.mean(), .tokens_evaluated = result.n_tokens };
}
fn evalLoss(ptr: *anyopaque, p: []const Buf, plan: types.PlanRef, batches: []const []const usize, chunk: usize) !types.EvalResult {
    var result = types.EvalResult{ .kl_sum = 0, .n_tokens = 0 };
    for (batches) |idx| try evaluate(model(ptr), p, plan, idx, chunk, null, &result);
    return result;
}
fn forwardLossAndGrads(ptr: *anyopaque, p: []const Buf, batch: types.BatchView, chunk: usize, target: f32, g: []Buf) !types.GradStepResult {
    return runBatch(model(ptr), p, batch, chunk, target, g, null);
}
fn buildStoredPatches(ptr: *anyopaque, a: A, p: []const Buf) ![]types.OwnedPatch {
    const m = model(ptr);
    try validate(m, p);
    for (p) |v| for (v.data) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteParameter;
    };
    var patches: std.ArrayList(types.OwnedPatch) = .empty;
    errdefer {
        for (patches.items) |*patch| patch.deinit(a);
        patches.deinit(a);
    }
    if (m.mode == .preflight) return error.InvalidMode;
    for (m.weights.items) |w| {
        const t = w.t;
        const dt: Bytes = if (eq(t.dt, "F16")) "F16" else if (eq(t.dt, "BF16")) "BF16" else if (eq(t.dt, "F32")) "F32" else return error.DtypeMismatch;
        const n = try size(t.shape);
        if (t.shape.len > 4 or t.len != n * @as(usize, if (eq(dt, "F32")) 4 else 2)) return error.ShapeMismatch;
        const bytes = try a.alloc(u8, t.len);
        errdefer a.free(bytes);
        for (0..n) |i| {
            const v = w.value(m, p, i);
            if (!std.math.isFinite(v)) return error.NonFiniteParameter;
            if (w.group != null) try Ops.checkFold(&.{t.at(i)}, &.{v});
            if (eq(dt, "F32")) std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, bytes[i * 2 ..][0..2], if (eq(dt, "F16")) format.f32ToF16Bits(v) else pack.bf16FromF32(v), .little);
        }
        if (eq(bytes, t.raw.?)) {
            a.free(bytes);
            continue;
        }
        var shape: [4]usize = @splat(0);
        @memcpy(shape[0..t.shape.len], t.shape);
        try patches.ensureUnusedCapacity(a, 1);
        patches.appendAssumeCapacity(.{ .tensor_name = try a.dupe(u8, t.name), .dtype = dt, .shape = shape, .ndim = @intCast(t.shape.len), .bytes = bytes });
    }
    return patches.toOwnedSlice(a);
}
fn preflight(ptr: *anyopaque, _: A, plan: types.PlanRef, val: usize) !types.PreflightInfo {
    const m = model(ptr);
    const n = plan.windowCount(plan.ptr);
    if (n <= val) return error.InvalidSplit;
    for (0..n) |i| if (plan.windowTokens(plan.ptr, i) == 0) return error.InvalidWindow;
    var bytes: u64 = 0;
    for (m.shards.items) |s| if (s.tuned) {
        bytes += s.len;
    };
    return .{ .n_layers = m.c.layers, .hidden_dim = m.c.dim, .tuned_tensors_in_pack = m.weights.items.len, .shards_rewritten_bytes = bytes };
}
const vtable = types.ArchVTable{
    .deinit = deinit,
    .hiddenDim = hiddenDim,
    .numLayers = numLayers,
    .numExperts = numExperts,
    .numUnits = numUnits,
    .paramSpecs = paramSpecs,
    .initParams = initParams,
    .setCoverageWeights = setCoverageWeights,
    .coveragePass = coveragePass,
    .evalLoss = evalLoss,
    .forwardLossAndGrads = forwardLossAndGrads,
    .buildStoredPatches = buildStoredPatches,
    .preflight = preflight,
    .teacherHeadSha256 = teacherHeadSha256,
};
const pack = @import("../core/pack.zig");
const A = std.mem.Allocator;
const fmt = std.fmt.allocPrint;
const testing = std.testing;
const projections = [_][]const u8{ "gate", "up", "down" };

const Tiny = struct {
    a: A,
    sb: pack.ShardBuilder,
    shared: bool = false,
    smaller_second: bool = false,
    expert_tile_order: ?[]const u8 = "pair_major",
    shard_tile_order: ?[]const u8 = "pair_major",
    expert_pack_order: bool = false,
    mix_expert_order: bool = false,
    entries: std.ArrayList(pack.IndexEntry) = .empty,
    rng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(42),
    fn add(t: *Tiny, name: []const u8, dt: []const u8, shape: []const usize, base: f32, spread: f32) !void {
        var n: usize = 1;
        for (shape) |d| n *= d;
        const data = try t.a.alloc(f32, n);
        for (data) |*v| v.* = base + spread * (2 * t.rng.random().float(f32) - 1);
        if (std.mem.endsWith(u8, name, "gate.bias")) @memcpy(data, &[_]f32{ 3, 3, -3, -3 });
        const short = try t.a.alloc(u16, n);
        for (short, data) |*s, v| s.* = if (std.mem.eql(u8, dt, "F16")) @bitCast(@as(f16, @floatCast(v))) else pack.bf16FromF32(v);
        if (std.mem.eql(u8, dt, "U16")) t.rng.random().bytes(std.mem.sliceAsBytes(short));
        try t.sb.add(name, dt, shape, if (eq(dt, "F32") or eq(dt, "U32")) std.mem.sliceAsBytes(data) else std.mem.sliceAsBytes(short));
        try t.entries.ensureUnusedCapacity(t.a, 1);
        t.entries.appendAssumeCapacity(.{ .tensor = try t.a.dupe(u8, name), .file = try t.a.dupe(u8, "tiny.safetensors") });
    }
    fn bank(t: *Tiny, name: []const u8, expert: bool) !void {
        const words: usize = if (t.smaller_second and std.mem.startsWith(u8, name, "model.layers.1.")) 48 else 64;
        const use_pack_expert = t.expert_pack_order or (t.mix_expert_order and std.mem.eql(u8, name, "model.layers.1.mlp.switch_mlp.down_proj.g1"));
        if (expert and !use_pack_expert) {
            try t.add(try fmt(t.a, "{s}.trellis_pm", .{name}), "U16", &.{ 2, 4, 8, 2, words }, 0, 0);
        } else if (expert) {
            try t.add(try fmt(t.a, "{s}.trellis", .{name}), "U16", &.{ 2, 8, 8, words }, 0, 0);
        } else {
            try t.add(try fmt(t.a, "{s}.trellis", .{name}), "U16", &.{ 8, 8, 64 }, 0, 0);
        }
        for ([_][]const u8{ "suh", "svh" }) |s| try t.add(try fmt(t.a, "{s}.{s}", .{ name, s }), "F16", if (expert) &.{ 2, 128 } else &.{128}, 0.25, 0.04);
    }
    fn write(t: *Tiny, dir: std.Io.Dir) !void {
        const a = t.a;
        const io = testing.io;
        const trunk_quant =
            \\{"format":"stq","k":4,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb"}
        ;
        const expert_quant = if (t.expert_tile_order) |to|
            try fmt(a, "{{\"format\":\"stq\",\"k\":4,\"codebook\":\"pair1\",\"window\":16,\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\",\"tile_order\":\"{s}\"}}", .{to})
        else
            trunk_quant;
        const json =
            \\{"text_config":{"vocab_size":64,"hidden_size":128,"num_hidden_layers":2,"num_attention_heads":4,"head_dim":32,
            \\"qk_rope_head_dim":16,"q_lora_rank":128,"o_lora_rank":64,"o_groups":2,"sliding_window":2,"rms_norm_eps":0.00001,
            \\"max_position_embeddings":128,"n_routed_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":128,
            \\"swiglu_limit":10,"routed_scaling_factor":1.4,"rope_theta":10000,"compress_rope_theta":10000,
            \\"rope_scaling":{"rope_type":"yarn","factor":2,"beta_fast":32,"beta_slow":1,"original_max_position_embeddings":64},
            \\"scoring_func":"sqrtsoftplus","topk_method":"noaux_tc","hidden_act":"silu","n_shared_experts":1,"num_key_value_heads":1,
            \\"compress_ratios":[0,2],"kv_source_layer_ids":[1],"index_source_layer_ids":[1],"index_n_heads":2,"index_head_dim":32,
            \\"index_topk":2,"hc_mult":4,"hc_sinkhorn_iters":4,"hc_eps":0.000001},
        ;
        const config = try fmt(a, "{s}\"expert_quant\":{s},\"trunk_quant\":{s}}}", .{ json, expert_quant, trunk_quant });
        const shared_config =
            \\"compress_ratios":[1,1],"kv_source_layer_ids":[0],"index_source_layer_ids":[0,1],"candidate_source_layer_id":0,"candidate_topk_blocks":1,"candidate_block_size":2
        ;
        try dir.writeFile(io, .{ .sub_path = "config.json", .data = if (t.shared) try std.mem.replaceOwned(u8, a, config,
            \\"compress_ratios":[0,2],"kv_source_layer_ids":[1],"index_source_layer_ids":[1]
        , shared_config) else config });
        if (t.shared) {
            try t.add("embed.weight", "U32", &.{ 64, 16 }, 0, 1);
            try t.add("embed.scales", "BF16", &.{ 64, 4 }, 0.08, 0.01);
            try t.add("embed.biases", "BF16", &.{ 64, 4 }, -0.6, 0.02);
        } else try t.add("embed.weight", "BF16", &.{ 64, 128 }, 0, 0.6);
        try t.add("head.weight", "BF16", &.{ 64, 128 }, 0, 0.12);
        try t.add("norm.weight", "BF16", &.{128}, 1, 0.1);
        for (0..2) |l| {
            const p = try fmt(a, "layers.{d}.", .{l});
            for ([_][]const u8{ "attn", "ffn" }) |k| {
                try t.add(try fmt(a, "{s}{s}_norm.weight", .{ p, k }), "BF16", &.{128}, 1, 0.1);
                const hc = try fmt(a, "{s}hc_{s}_", .{ p, k });
                try t.add(try fmt(a, "{s}fn", .{hc}), "F32", &.{ 24, 512 }, 0, 0.04);
                try t.add(try fmt(a, "{s}scale", .{hc}), "F32", &.{3}, 0.5, 0.1);
                try t.add(try fmt(a, "{s}base", .{hc}), "F32", &.{24}, 0, 0.5);
            }
            try t.add(try fmt(a, "{s}attn.attn_sink", .{p}), "F32", &.{4}, 0.5, 0.1);
            try t.add(try fmt(a, "{s}ffn.gate.weight", .{p}), "F32", &.{ 4, 128 }, 0, 0.08);
            try t.add(try fmt(a, "{s}ffn.gate.bias", .{p}), "F32", &.{4}, 0, 0);
            for ([_][]const u8{ "q_norm", "kv_norm", "compressor.norm", "indexer.k_norm" }, 0..) |k, i| {
                if (i >= 2 and l == 0 and !t.shared) continue;
                try t.add(try fmt(a, "{s}attn.{s}.weight", .{ p, k }), "BF16", &.{if (i == 0) 128 else 32}, 1, 0.1);
            }
            for ([_][]const u8{ "wq_a", "wq_b", "wo_b" }) |k| try t.bank(try fmt(a, "{s}attn.{s}", .{ p, k }), false);
            for ([_][]const u8{ "wkv", "wo_a", "compressor.wkv", "compressor.wgate", "indexer.wk", "indexer.wq_b", "indexer.weights_proj" }, 0..) |k, i| {
                if (i >= 2 and l == 0 and !t.shared) continue;
                try t.add(try fmt(a, "{s}attn.{s}.weight", .{ p, k }), "BF16", &.{ switch (i) {
                    1 => 128,
                    5 => 64,
                    6 => 2,
                    else => 32,
                }, switch (i) {
                    1 => 64,
                    4 => 32,
                    else => 128,
                } }, 0, 0.11);
            }
            for (1..4) |i| try t.bank(try fmt(a, "{s}ffn.shared_experts.w{d}", .{ p, i }), false);
            for (projections) |k| for (0..2) |i| try t.bank(try fmt(a, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}", .{ l, k, i }), true);
        }
        try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = try pack.buildIndex(a, t.entries.items, t.sb.size()) });
        if (t.shard_tile_order) |to| {
            try t.sb.flush(io, dir, "tiny.safetensors", &.{.{ "tile_order", to }});
        } else {
            try t.sb.flush(io, dir, "tiny.safetensors", &.{});
        }
    }
    fn count(_: *const anyopaque) usize {
        return 2;
    }
    fn length(_: *const anyopaque, _: usize) usize {
        return 5;
    }
    fn load(_: *const anyopaque, a: A, idx: []const usize) !types.OwnedBatch {
        const ids = try a.alloc(u32, idx.len * 5);
        errdefer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i % 5 + 2);
        const top = try a.alloc(u16, ids.len * 128);
        for (top, 0..) |*v, i| v.* = pack.bf16FromF32(@sin(@as(f32, @floatFromInt(i))));
        return .{ .view = .{ .tokens = ids, .teacher_top_bf16 = top, .hidden_dim = 128, .seq_len = 5, .batch_size = idx.len }, .tokens_owned = ids, .top_owned = top };
    }
};

// A one-row grouped projection and two one-token expert segments have the same layout.
fn checkGrouped(m: *Model, params: []Buf, grads: []Buf) !void {
    var arena = Arena.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bank = m.layers[0].groups[1].banks[2];
    const reference = try initParams(m, a);
    var grouped = Tape{ .a = a, .m = m, .p = params, .grads = reference };
    var routed = Tape{ .a = a, .m = m, .p = params, .grads = grads };
    const x = try grouped.make(2 * bank.input);
    for (x.x, 0..) |*v, i| v.* = @sin(fl(i));
    const other = V{ .x = x.x, .g = try zeros(a, x.x.len) };
    const y = try grouped.project(x, bank);
    const z = try ExpertLinear.run(&routed, other, bank, 0, &.{ 0, 1, 2 });
    try testing.expectEqualSlices(f32, y.x, z.x);
    @memset(y.g, 1);
    @memset(z.g, 1);
    try grouped.reverse();
    try routed.reverse();
    try testing.expectEqualSlices(f32, x.g, other.g);
    for ([_]usize{ bank.su.param.?, bank.sv.param.?, bank.sv.group.? }) |i| {
        for (reference[i].data, grads[i].data) |u, v| try testing.expectApproxEqAbs(u, v, 1e-5);
    }
}

test "tune_host: DSv4.1 checkpointed KL, routing, finite differences and stored folds" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const adapter = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .resident_codes_gb = 0.0001, .groups = try types.GroupMask.parse("ebnhgr") });
    defer adapter.deinit();
    const m = model(adapter.ptr);
    try testing.expect(m.layers[0].groups[0].banks[0].codes.?.raw != null);
    try testing.expect(m.layers[1].groups[0].banks[0].codes.?.raw == null);
    const plan = types.PlanRef{ .ptr = &td, .loadBatch = Tiny.load, .windowCount = Tiny.count, .windowTokens = Tiny.length };
    var batch = try Tiny.load(&td, a, &.{0});
    defer batch.deinit(a);
    var cov = try adapter.coveragePass(plan, &.{0}, 5, 3);
    defer cov.deinit(a);
    try testing.expectEqualSlices(u64, &.{ 5, 5, 0, 0, 5, 5, 0, 0 }, cov.counts);
    const params = try adapter.initParams(a);
    defer types.freeParamBufs(a, params);
    const grads = try adapter.initParams(a);
    defer types.freeParamBufs(a, grads);
    try checkGrouped(m, params, grads);
    const result = try adapter.forwardLossAndGrads(params, batch.view, 3, 64, grads);
    try testing.expectApproxEqAbs(cov.train_kl, result.mean_kl, 1e-6);
    try testing.expect(result.mean_kl > 0);
    const whole = try adapter.evalLoss(params, plan, &.{&.{0}}, 5);
    try testing.expectApproxEqAbs(result.mean_kl, whole.mean(), 1e-6);
    const unchanged = try adapter.buildStoredPatches(a, params);
    defer types.freeOwnedPatches(a, unchanged);
    try testing.expectEqual(0, unchanged.len);
    m.smooth = true;
    const continuous = try adapter.initParams(a);
    defer types.freeParamBufs(a, continuous);
    _ = try adapter.forwardLossAndGrads(params, batch.view, 3, 64, continuous);
    const fd_keys = [_][]const u8{ "e.down.svh", "b.shared_w2.svh", "n.final", "h.ffn.base", "g.down", "r.weight", "s.sink", "n.c_norm", "h.attn.scale", "b.wq_a.suh" };
    const FdWork = struct {
        dir: []const u8,
        td: *testing.TmpDir,
        specs: []const types.ParamSpec,
        continuous: []const Buf,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),
        err: ?anyerror = null,
        mu: std.c.pthread_mutex_t = .{},

        fn run(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok) {
                _ = std.c.pthread_mutex_lock(&self.mu);
                if (self.err == null) self.err = error.MemoryLeakDetected;
                _ = std.c.pthread_mutex_unlock(&self.mu);
            };
            const wa = gpa.allocator();
            const groups = types.GroupMask.parse("ebnhgr") catch unreachable;
            const local_ad = open(wa, testing.io, &.{ .pack_dir = self.dir, .source_dir = self.dir, .force_cpu = true, .resident_codes_gb = 0.0001, .groups = groups }) catch |e| {
                _ = std.c.pthread_mutex_lock(&self.mu);
                if (self.err == null) self.err = e;
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            };
            defer local_ad.deinit();
            model(local_ad.ptr).smooth = true;
            const local_params = local_ad.initParams(wa) catch |e| {
                _ = std.c.pthread_mutex_lock(&self.mu);
                if (self.err == null) self.err = e;
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            };
            defer types.freeParamBufs(wa, local_params);
            const local_plan = types.PlanRef{ .ptr = self.td, .loadBatch = Tiny.load, .windowCount = Tiny.count, .windowTokens = Tiny.length };
            while (true) {
                const ki = self.next.fetchAdd(1, .monotonic);
                if (ki >= fd_keys.len) return;
                const key = fd_keys[ki];
                var found = false;
                for (self.specs, local_params, self.continuous) |spec, param, grad| {
                    if (spec.unit_idx == 0 or !std.mem.eql(u8, spec.key, key)) continue;
                    found = true;
                    const g = @sqrt(dot(grad.data, grad.data));
                    if (!(g > 1e-7)) {
                        _ = std.c.pthread_mutex_lock(&self.mu);
                        if (self.err == null) self.err = error.TestUnexpectedResult;
                        _ = std.c.pthread_mutex_unlock(&self.mu);
                        return;
                    }
                    const old: f32 = if (spec.group == .group_scales) 1 else 0;
                    const step: f32 = switch (spec.group) {
                        .router => 0.01,
                        else => 0.04,
                    };
                    axpy(param.data, grad.data, step / g);
                    const plus = local_ad.evalLoss(local_params, local_plan, &.{&.{0}}, 3) catch |e| {
                        _ = std.c.pthread_mutex_lock(&self.mu);
                        if (self.err == null) self.err = e;
                        _ = std.c.pthread_mutex_unlock(&self.mu);
                        return;
                    };
                    @memset(param.data, old);
                    axpy(param.data, grad.data, -step / g);
                    const minus = local_ad.evalLoss(local_params, local_plan, &.{&.{0}}, 3) catch |e| {
                        _ = std.c.pthread_mutex_lock(&self.mu);
                        if (self.err == null) self.err = e;
                        _ = std.c.pthread_mutex_unlock(&self.mu);
                        return;
                    };
                    @memset(param.data, old);
                    testing.expectApproxEqRel(@as(f64, g), (plus.mean() - minus.mean()) / (2 * step), 0.015) catch {
                        std.debug.print("gradient mismatch in {s}\n", .{key});
                        self.failed.store(true, .release);
                    };
                    break;
                }
                if (!found) {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = error.MissingParameter;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                }
            }
        }
    };
    var fd_work = FdWork{ .dir = dir, .td = &td, .specs = adapter.paramSpecs(), .continuous = continuous };
    const n_fd_workers: usize = @min(fd_keys.len, 5);
    var fd_threads: [5]std.Thread = undefined;
    var fd_spawned: usize = 0;
    for (0..n_fd_workers - 1) |_| {
        fd_threads[fd_spawned] = std.Thread.spawn(.{}, FdWork.run, .{&fd_work}) catch break;
        fd_spawned += 1;
    }
    fd_work.run();
    for (fd_threads[0..fd_spawned]) |th| th.join();
    if (fd_work.err) |e| return e;
    try testing.expect(!fd_work.failed.load(.acquire));
    m.smooth = false;
    const info = try adapter.preflight(a, plan, 1);
    try testing.expect(info.shards_rewritten_bytes > 0);
    try adapter.setCoverageWeights(&.{ 1, 1, 1, 1, 0.5, 0, 1, 1 });
    const soft = try adapter.initParams(a);
    defer types.freeParamBufs(a, soft);
    _ = try adapter.forwardLossAndGrads(params, batch.view, 3, 64, soft);
    for (adapter.paramSpecs(), grads, soft) |spec, baseline, weighted| {
        for (baseline.data, weighted.data, 0..) |u, v, i| {
            const factor: f32 = if (spec.group == .experts and spec.unit_idx == 1) m.keep[4 + i / spec.shape[1]] else 1;
            try testing.expectApproxEqAbs(u * factor, v, 1e-6);
        }
    }
    for (adapter.paramSpecs(), params) |s, p| if (s.group == .group_scales) {
        p.data[0] = 1.125;
    };
    const patches = try adapter.buildStoredPatches(a, params);
    defer types.freeOwnedPatches(a, patches);
    try testing.expectEqual(6, patches.len);
    for (patches) |p| {
        try testing.expect(std.mem.endsWith(u8, p.tensor_name, ".g0.svh"));
        try testing.expectEqualStrings("F16", p.dtype);
        try testing.expectEqual(512, p.bytes.len);
    }

    for (adapter.paramSpecs(), params) |spec, param| if (spec.group == .group_scales) {
        param.data[0] = 0;
        try expectError(error.FoldSignOrZeroCorrupt, adapter.buildStoredPatches(a, params));
        param.data[0] = std.math.nan(f32);
        try expectError(error.NonFiniteParameter, adapter.buildStoredPatches(a, params));
        break;
    };
}

test "tune_host: ratio-one shared KV cotangents survive rescaling and candidate selection" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var arena = Arena.init(a);
    defer arena.deinit();
    var tiny = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()), .shared = true };
    try tiny.write(td.dir);
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const adapter = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .groups = try types.GroupMask.parse("n") });
    defer adapter.deinit();
    const plan = types.PlanRef{ .ptr = &td, .loadBatch = Tiny.load, .windowCount = Tiny.count, .windowTokens = Tiny.length };
    var batch = try Tiny.load(&td, a, &.{ 0, 1 });
    defer batch.deinit(a);
    const p = try adapter.initParams(a);
    defer types.freeParamBufs(a, p);
    const g = try adapter.initParams(a);
    defer types.freeParamBufs(a, g);
    const ref = try adapter.initParams(a);
    defer types.freeParamBufs(a, ref);
    model(adapter.ptr).smooth = true;
    _ = try adapter.forwardLossAndGrads(p, batch.view, 5, 64, g);
    _ = try adapter.forwardLossAndGrads(p, batch.view, 5, 0, ref);
    for (adapter.paramSpecs(), p, g, ref) |spec, param, grad, baseline| {
        if (!eq(spec.key, "n.c_norm")) continue;
        try testing.expectEqual(0, spec.unit_idx);
        try testing.expectEqualSlices(f32, baseline.data, grad.data);
        const norm = @sqrt(dot(grad.data, grad.data));
        try testing.expect(norm > 1e-6);
        const step: f32 = 0.01;
        axpy(param.data, grad.data, step / norm);
        const plus = try adapter.evalLoss(p, plan, &.{&.{ 0, 1 }}, 5);
        axpy(param.data, grad.data, -2 * step / norm);
        const minus = try adapter.evalLoss(p, plan, &.{&.{ 0, 1 }}, 5);
        try testing.expectApproxEqRel(@as(f64, norm), (plus.mean() - minus.mean()) / (2 * step), 0.01);
        break;
    } else return error.MissingParameter;
}

test "tune_host: signed Engram gate derivative on both sides of zero" {
    var arena = Arena.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = Config{ .dim = 2, .eps = 1e-5 };
    const gate = Gate{ .x = try V.make(a, 8, true), .kv = try V.make(a, 10, true), .y = try V.make(a, 8, true), .qk = &.{ 1, 1, 1, 1, 1, 1, 1, 1 } };
    for (0..4) |i| {
        @memcpy(gate.x.row(i, 2).x, &[_]f32{ 1, 0 });
        @memcpy(gate.kv.row(i, 2).x, &[_]f32{ if (i % 2 == 0) -1 else 1, 1 });
    }
    @memcpy(gate.kv.row(4, 2).x, &[_]f32{ 1, 0 });
    @memset(gate.y.g, 1);
    gate.apply(c, true);
    for (0..2) |i| {
        const k = &gate.kv.x[2 * i];
        const old = k.*;
        k.* = old + 0.002;
        gate.apply(c, false);
        const plus = gate.y.x[2 * i];
        k.* = old - 0.002;
        gate.apply(c, false);
        const minus = gate.y.x[2 * i];
        k.* = old;
        try testing.expect(gate.kv.g[2 * i] > 0);
        try testing.expectApproxEqAbs(gate.kv.g[2 * i], (plus - minus) / 0.004, 0.0001);
    }
}

test "tune_host: DSv4.1 unscale preserves wide divisors and isolates invalid units" {
    var m: Model = undefined;
    var specs: [2]types.ParamSpec = undefined;
    specs[0].unit_idx = 0;
    specs[1].unit_idx = 1;
    m.specs = .empty;
    m.specs.items = &specs;
    var values = [_]f32{ 0x1p100, 7 };
    var grads = [_]Buf{ .{ .data = values[0..1] }, .{ .data = values[1..] } };
    for ([_]f64{ 0x1p140, std.math.inf(f64), 0 }, 0..) |denom, i| {
        values[0] = 0x1p100;
        unscale(&m, &grads, 0, denom);
        if (i == 0) try testing.expectEqual(@as(f32, 0x1p-40), values[0]) else try testing.expect(std.math.isNan(values[0]));
        try testing.expectEqual(@as(f32, 7), values[1]);
    }
}

test "tune_host: DSv4.1 write without source and preflight without residency" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    var arena = Arena.init(a);
    defer arena.deinit();
    var tiny = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()), .smaller_second = true };
    try tiny.write(td.dir);
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const pre = try open(a, testing.io, &.{ .mode = .preflight, .pack_dir = dir, .source_dir = dir, .resident_codes_gb = 140 });
    defer pre.deinit();
    const run = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .resident_codes_gb = 0.00008 });
    defer run.deinit();
    try testing.expect(model(run.ptr).layers[0].groups[0].banks[0].codes.?.raw == null);
    try testing.expect(model(run.ptr).layers[1].groups[0].banks[0].codes.?.raw != null);
    try testing.expectEqual(run.teacherHeadSha256(), pre.teacherHeadSha256());
    try testing.expectEqual(64 * 128 * 2, std.mem.sliceAsBytes(model(run.ptr).teacher).len);
    const writer = try open(a, testing.io, &.{ .mode = .write, .pack_dir = dir, .source_dir = "", .resident_codes_gb = 140 });
    defer writer.deinit();
    for ([_]types.ArchAdapter{ pre, writer }) |adapter| {
        const m = model(adapter.ptr);
        try testing.expect(m.ctx == null and m.teacher.len == 0 and m.layers[0].bias.len == 0);
        var pinned: usize = 0;
        var tensors = m.index.valueIterator();
        while (tensors.next()) |t| if (t.*.raw) |bytes| {
            pinned += bytes.len;
        };
        var expected: usize = 0;
        if (adapter.ptr == writer.ptr) for (m.weights.items) |w| {
            expected += w.t.len;
        };
        try testing.expectEqual(expected, pinned);
    }
    const params = try writer.initParams(a);
    defer types.freeParamBufs(a, params);
    params[0].data[0] = 0.5;
    const patches = try writer.buildStoredPatches(a, params);
    defer types.freeOwnedPatches(a, patches);
    try testing.expectEqual(1, patches.len);
}

test "tune_host: partial rank preserves score order and lower index ties" {
    var scores: [257]f32 = undefined;
    var ids: [scores.len]usize = undefined;
    var ref: [scores.len]usize = undefined;
    for (&scores, &ref, 0..) |*s, *id, i| {
        s.* = if (i % 5 == 0) -std.math.inf(f32) else fl(i * 17 % 13);
        id.* = i;
    }
    std.mem.sortUnstable(usize, &ref, Rank{ .scores = &scores }, Rank.less);
    for ([_]usize{ 1, 3, 64, 201, 256, 257 }) |k| {
        Rank.top(&scores, &ids, k);
        try std.testing.expectEqualSlices(usize, ref[0..k], ids[0..k]);
    }
}

test "tune_host: parallel selection across a batch boundary with partial blocks" {
    const pool = try Pool.init(std.testing.allocator, 1);
    defer pool.deinit();
    const n = 37;
    const start = n - 2;
    const rows = 5;
    var scores: [rows * n]f32 = undefined;
    for (&scores, 0..) |*v, i| v.* = fl(i % n % 5);
    var sel: [rows * 3]i32 = @splat(-1);
    var cand: [2 * n * 5]bool = @splat(false);
    var ids: [2 * n]usize = undefined;
    var maxima: [10]f32 = undefined;
    var job = Selection{
        .scores = &scores,
        .sel = &sel,
        .source = &cand,
        .ids = &ids,
        .maxima = &maxima,
        .workers = 2,
        .start = start,
        .len = n,
        .ratio = 1,
        .width = 8,
        .keep = 2,
    };
    pool.run(2, &job, Selection.run);
    try std.testing.expectEqualSlices(i32, &.{ 4, 9, 14, 4, 9, 14, 0, -1, -1, 0, 1, -1, 0, 1, 2 }, &sel);
    try std.testing.expectEqualSlices(bool, &.{ true, false, false, false, true }, cand[start * 5 ..][0..5]);
    try std.testing.expectEqualSlices(bool, &.{ true, false, false, false, false }, cand[n * 5 ..][0..5]);
    job.source = &.{};
    @memset(&sel, -1);
    for (scores[0..n], 0..) |*s, j| if (j != 9 and j != 14) {
        s.* = -std.math.inf(f32);
    };
    pool.run(2, &job, Selection.run);
    try std.testing.expectEqualSlices(i32, &.{ -1, 9, 14 }, sel[0..3]);
}

test "tune_host: DSv4.1 routed-code tile_order and shard stamp validation" {
    const a = testing.allocator;

    // 1. Valid pair_major routed pack with pack-order dense trunk opens cleanly.
    {
        var td = testing.tmpDir(.{});
        defer td.cleanup();
        {
            var arena = Arena.init(a);
            defer arena.deinit();
            var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
            try t.write(td.dir);
        }
        var buf: [1024]u8 = undefined;
        const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
        const ad = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .mode = .preflight });
        defer ad.deinit();
        const m = model(ad.ptr);
        try testing.expectEqual(format.TileOrder.pair_major, m.expert_tile_order);
        try testing.expectEqual(format.TileOrder.pair_major, m.layers[0].groups[0].banks[0].order);
        try testing.expectEqual(format.TileOrder.pack, m.layers[0].qa.order);
    }

    // 2. Reject missing/mismatched/mixed layout stamps and tensor suffixes cleanly.
    const Fault = struct {
        expert_tile_order: ?[]const u8 = "pair_major",
        shard_tile_order: ?[]const u8 = "pair_major",
        expert_pack_order: bool = false,
        mix_expert_order: bool = false,
        want: anyerror,
    };
    const cases = [_]Fault{
        .{ .shard_tile_order = null, .want = error.TrellisShardStampMismatch },
        .{ .shard_tile_order = "pack", .want = error.TrellisShardStampMismatch },
        .{ .mix_expert_order = true, .want = error.TrellisTileOrderMixed },
        .{ .expert_pack_order = true, .want = error.TrellisTileOrderMismatch },
        .{ .expert_tile_order = null, .shard_tile_order = null, .want = error.TrellisTileOrderMismatch },
        .{ .expert_tile_order = "rowmajor", .want = error.TrellisTileOrderUnsupported },
        .{ .expert_tile_order = null, .expert_pack_order = true, .shard_tile_order = "pair_major", .want = error.TrellisShardStampMismatch },
    };
    const FaultJob = struct {
        tc: Fault,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const wa = gpa.allocator();
            var td = testing.tmpDir(.{});
            defer td.cleanup();
            {
                var arena = Arena.init(wa);
                defer arena.deinit();
                var t = Tiny{
                    .a = arena.allocator(),
                    .sb = pack.ShardBuilder.init(arena.allocator()),
                    .expert_tile_order = self.tc.expert_tile_order,
                    .shard_tile_order = self.tc.shard_tile_order,
                    .expert_pack_order = self.tc.expert_pack_order,
                    .mix_expert_order = self.tc.mix_expert_order,
                };
                t.write(td.dir) catch |e| {
                    self.err = e;
                    return;
                };
            }
            var buf: [1024]u8 = undefined;
            const len = td.dir.realPath(testing.io, &buf) catch |e| {
                self.err = e;
                return;
            };
            const dir = buf[0..len];
            expectError(self.tc.want, open(wa, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .mode = .preflight })) catch |e| {
                self.err = e;
            };
        }
    };
    var jobs: [cases.len]FaultJob = undefined;
    for (&jobs, cases) |*j, tc| j.* = .{ .tc = tc };
    var threads: [cases.len - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..cases.len) |i| {
        threads[spawned] = std.Thread.spawn(.{}, FaultJob.run, .{&jobs[i]}) catch {
            jobs[i].run();
            continue;
        };
        spawned += 1;
    }
    jobs[0].run();
    for (threads[0..spawned]) |th| th.join();
    for (&jobs) |*j| if (j.err) |e| return e;
}

test "tune_host: DSv4.1 force_cpu never queries Metal device" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = Arena.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const before_queries = test_metal_ws_queries.load(.monotonic);
    const ad = try open(a, testing.io, &.{
        .pack_dir = dir,
        .source_dir = dir,
        .force_cpu = true,
        .groups = try types.GroupMask.parse("ebnhgr"),
    });
    defer ad.deinit();
    const m = model(ad.ptr);
    try testing.expect(m.ctx == null);
    try testing.expectEqual(@as(usize, 0), m.gpu_working_set_bytes);
    try testing.expectEqual(@as(usize, 8192), m.nax_max_rows);
    try testing.expectEqual(@as(usize, 8192), m.slice_target_rows);

    const p = try ad.initParams(a);
    defer types.freeParamBufs(a, p);
    const g = try ad.initParams(a);
    defer types.freeParamBufs(a, g);
    const plan = types.PlanRef{ .ptr = &td, .loadBatch = Tiny.load, .windowCount = Tiny.count, .windowTokens = Tiny.length };
    var batch = try Tiny.load(&td, a, &.{0});
    defer batch.deinit(a);

    _ = try ad.evalLoss(p, plan, &.{&.{0}}, 5);
    _ = try ad.forwardLossAndGrads(p, batch.view, 3, 64, g);
    try testing.expectEqual(@as(usize, 0), queryGpuWorkingSet(null));
    try testing.expectEqual(before_queries, test_metal_ws_queries.load(.monotonic));
}

test "tune_gpu: DSv4.1 CPU vs GPU forward and backward parity" {
    const a = testing.allocator;
    var td = testing.tmpDir(.{});
    defer td.cleanup();
    {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var t = Tiny{ .a = arena.allocator(), .sb = pack.ShardBuilder.init(arena.allocator()) };
        try t.write(td.dir);
    }
    var buf: [1024]u8 = undefined;
    const dir = buf[0..try td.dir.realPath(testing.io, &buf)];
    const plan = types.PlanRef{ .ptr = &td, .loadBatch = Tiny.load, .windowCount = Tiny.count, .windowTokens = Tiny.length };
    var batch = try Tiny.load(&td, a, &.{0});
    defer batch.deinit(a);

    // Exercise production `open()` owned-Ctx init/deinit path before reusing shared `metal.default()` below.
    if (!metal.noGpuBackend()) {
        const owned_ad = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = false, .resident_codes_gb = 1.0, .groups = try types.GroupMask.parse("n") });
        defer owned_ad.deinit();
        const owned_m = model(owned_ad.ptr);
        try testing.expect(owned_m.ctx != null);
        try testing.expect(owned_m.owns_ctx);
    }
    const shared_ctx = if (!metal.noGpuBackend()) try metal.default() else null;

    for ([_][]const u8{ "ebn", "ebnhgr" }) |grp_str| {
        const groups = try types.GroupMask.parse(grp_str);
        const cpu_ad = try open(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = true, .resident_codes_gb = 1.0, .groups = groups });
        defer cpu_ad.deinit();
        const gpu_ad = try openWithCtx(a, testing.io, &.{ .pack_dir = dir, .source_dir = dir, .force_cpu = false, .resident_codes_gb = 1.0, .groups = groups }, shared_ctx);
        defer gpu_ad.deinit();

        const cpu_p = try cpu_ad.initParams(a);
        defer types.freeParamBufs(a, cpu_p);
        const gpu_p = try gpu_ad.initParams(a);
        defer types.freeParamBufs(a, gpu_p);
        const cpu_g = try cpu_ad.initParams(a);
        defer types.freeParamBufs(a, cpu_g);
        const gpu_g = try gpu_ad.initParams(a);
        defer types.freeParamBufs(a, gpu_g);

        const CpuRun = struct {
            ad: types.ArchAdapter,
            p: []const Buf,
            g: []Buf,
            batch_view: types.BatchView,
            plan: types.PlanRef,
            step: types.GradStepResult = undefined,
            ev: types.EvalResult = undefined,
            err: ?anyerror = null,

            fn run(self: *@This()) void {
                self.step = self.ad.forwardLossAndGrads(self.p, self.batch_view, 3, 64, self.g) catch |e| {
                    self.err = e;
                    return;
                };
                self.ev = self.ad.evalLoss(self.p, self.plan, &.{&.{0}}, 5) catch |e| {
                    self.err = e;
                    return;
                };
            }
        };
        var cpu_run = CpuRun{ .ad = cpu_ad, .p = cpu_p, .g = cpu_g, .batch_view = batch.view, .plan = plan };
        var cpu_th = std.Thread.spawn(.{}, CpuRun.run, .{&cpu_run}) catch null;
        defer if (cpu_th) |th| th.join();

        const r_gpu = try gpu_ad.forwardLossAndGrads(gpu_p, batch.view, 3, 64, gpu_g);
        const ev_gpu = try gpu_ad.evalLoss(gpu_p, plan, &.{&.{0}}, 5);
        if (cpu_th) |th| {
            th.join();
            cpu_th = null;
        } else {
            cpu_run.run();
        }
        if (cpu_run.err) |e| return e;
        const r_cpu = cpu_run.step;
        const ev_cpu = cpu_run.ev;
        try testing.expectApproxEqRel(r_cpu.mean_kl, r_gpu.mean_kl, 1e-3);
        try testing.expectApproxEqRel(ev_cpu.mean(), ev_gpu.mean(), 1e-3);

        for (cpu_ad.paramSpecs(), cpu_g, gpu_g) |spec, cg, gg| {
            var max_diff: f32 = 0;
            var max_mag: f32 = 0;
            for (cg.data, gg.data) |cv, gv| {
                max_diff = @max(max_diff, @abs(cv - gv));
                max_mag = @max(max_mag, @abs(cv));
            }
            const tol = @max(@as(f32, 5e-3), max_mag * 2e-2);
            if (max_diff > tol) {
                std.debug.print("[parity {s}] GRAD MISMATCH {s} (unit {d}): max_diff={d} max_mag={d}\n", .{ grp_str, spec.key, spec.unit_idx, max_diff, max_mag });
            }
            try testing.expect(max_diff <= tol);
        }
    }
}
