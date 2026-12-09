//! Inkling-2 STQ routed experts loader and softcapped MoE forward.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const log = @import("../log.zig");
const safetensors = @import("../safetensors.zig");
const exl3 = @import("sushi_exl3");
const owned_weights = @import("../owned_weights.zig");
const model_weights = @import("../model_weights.zig");

const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;

pub const Error = error{
    Inkling2ExpertCodebook,
    Inkling2ExpertWindow,
    Inkling2ExpertRate,
    Inkling2ExpertTileOrder,
    Inkling2ExpertMissing,
    Inkling2ExpertFormat,
};

fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off: std.c.off_t = std.math.cast(std.c.off_t, offset + done) orelse return error.SafetensorsCorrupt;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n <= 0) return error.SafetensorsCorrupt;
        done += @intCast(n);
    }
}

/// Los formatos de pack STQ que este loader acepta: el de Inkling-2-Small (pair1/w16/k2) y el de
/// Inkling-2-Mini 6bpw (spec1/w16/k6). Ambos son `pair_major`.
const AllowedFormat = struct {
    codebook_text: []const u8,
    codebook: exl3.format.Codebook,
    window_bits: i64,
    k: u32,
};

const allowed_formats = [_]AllowedFormat{
    .{ .codebook_text = "pair1", .codebook = .pair1, .window_bits = 16, .k = 2 },
    .{ .codebook_text = "spec1", .codebook = .spec1, .window_bits = 16, .k = 6 },
};

pub const PackFormat = struct {
    codebook: exl3.format.Codebook,
    window: exl3.format.Window,
    k: u32,

    pub fn decode(self: PackFormat) !exl3.format.Decode {
        return switch (self.codebook) {
            .pair1 => .{ .codebook = .pair1, .window = self.window },
            .spec1 => .{ .codebook = .spec1, .window = self.window, .table = exl3.codebook_tables.indexOf("spec1-w16") },
            else => error.Inkling2ExpertCodebook,
        };
    }
};

/// Valida los metadatos `codebook`/`window`/`k`/`tile_order` del header contra `allowed_formats`
/// y devuelve el formato; un pack fuera de la lista falla con `error.Inkling2ExpertFormat` por nombre.
fn checkPackFormat(hdr: *const safetensors.ParsedHeader) !PackFormat {
    const cb = hdr.metaValue("codebook") orelse {
        log.err("inkling2_experts: missing metadata 'codebook'\n", .{});
        return error.Inkling2ExpertCodebook;
    };
    const w = hdr.metaValue("window") orelse {
        log.err("inkling2_experts: missing metadata 'window'\n", .{});
        return error.Inkling2ExpertWindow;
    };
    const k = hdr.metaValue("k") orelse {
        log.err("inkling2_experts: missing metadata 'k'\n", .{});
        return error.Inkling2ExpertRate;
    };
    const to = hdr.metaValue("tile_order") orelse {
        log.err("inkling2_experts: missing metadata 'tile_order'\n", .{});
        return error.Inkling2ExpertTileOrder;
    };
    if (!std.mem.eql(u8, to, "pair_major")) {
        log.err("inkling2_experts: metadata 'tile_order' = '{s}', want 'pair_major'\n", .{to});
        return error.Inkling2ExpertTileOrder;
    }
    const k_num = std.fmt.parseInt(u32, k, 10) catch {
        log.err("inkling2_experts: metadata 'k' = '{s}', no es un número\n", .{k});
        return error.Inkling2ExpertRate;
    };
    for (allowed_formats) |af| {
        if (!std.mem.eql(u8, cb, af.codebook_text) or k_num != af.k) continue;
        const bits = std.fmt.parseInt(i64, w, 10) catch {
            log.err("inkling2_experts: metadata 'window' = '{s}', no es un ancho válido\n", .{w});
            return error.Inkling2ExpertWindow;
        };
        if (bits != af.window_bits) continue;
        const window = exl3.format.Window.fromBits(bits) orelse return error.Inkling2ExpertWindow;
        return .{ .codebook = af.codebook, .window = window, .k = af.k };
    }
    log.err("inkling2_experts: pack format codebook={s} window={s} k={s} tile_order={s} is not allowed\n", .{ cb, w, k, to });
    return error.Inkling2ExpertFormat;
}

/// El `Decode` que nombra el pack `pack_dir/layer-{L}.experts.stq.safetensors`, validado contra
/// los formatos permitidos.
pub fn packDecode(pack_dir: []const u8, layer: u32) !exl3.format.Decode {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const aa = arena.allocator();
    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    const fmt = try checkPackFormat(&hdr);
    return try fmt.decode();
}

/// Un miss de `LayerSlabCache.resolve`: experto `e` leído al slot `v`.
const Miss = struct { e: u32, v: usize };

/// Carga los `misses` en paralelo: hasta 8 hilos reparten el rango (cada hilo escribe slots
/// disjuntos de `self.ptrs`, sin data races); si `spawn` falla, el resto corre secuencial aquí.
const MissLoader = struct {
    cache: *LayerSlabCache,
    misses: []const Miss,
    n: usize,
    errs: [8]?anyerror = @splat(null),

    fn run(ctx: *@This(), w: usize) void {
        const lo = ctx.misses.len * w / ctx.n;
        const hi = ctx.misses.len * (w + 1) / ctx.n;
        for (ctx.misses[lo..hi]) |m| {
            for (0..9) |k| {
                const row = ctx.cache.ptrs[k][m.v * ctx.cache.strides[k] ..][0..ctx.cache.strides[k]];
                preadAll(ctx.cache.fd, row, ctx.cache.offsets[k] + @as(u64, m.e) * ctx.cache.strides[k]) catch |e| {
                    if (ctx.errs[w] == null) ctx.errs[w] = e;
                    return;
                };
            }
        }
    }
};

fn loadMisses(cache: *LayerSlabCache, misses: []const Miss) !void {
    if (misses.len < 2) {
        for (misses) |m| {
            for (0..9) |k| {
                const row = cache.ptrs[k][m.v * cache.strides[k] ..][0..cache.strides[k]];
                try preadAll(cache.fd, row, cache.offsets[k] + @as(u64, m.e) * cache.strides[k]);
            }
        }
        return;
    }
    const n = @min(misses.len, 8);
    var loader = MissLoader{ .cache = cache, .misses = misses, .n = n };
    var threads: [7]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    var w: usize = 1;
    while (w < n) : (w += 1) {
        threads[spawned] = std.Thread.spawn(.{}, MissLoader.run, .{ &loader, w }) catch break;
        spawned += 1;
    }
    loader.run(0);
    if (spawned + 1 < n) for (spawned + 1..n) |wi| loader.run(wi);
    for (loader.errs) |e| if (e) |err| return err;
}

/// Loads one layer's `pair_major` STQ expert pack from `pack_dir/layer-{L}.experts.stq.safetensors`.
pub fn loadLayerExperts(gpa: std.mem.Allocator, s: mlx.mlx_stream, pack_dir: []const u8, layer: u32) !exl3.Ragged {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    _ = try checkPackFormat(&hdr);

    const Ctx = struct {
        fd: std.c.fd_t,
        pos: u64,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            try preadAll(ctx.fd, dst, ctx.pos);
        }
    };
    var loaded: [9]Arr = @splat(.{});
    defer for (loaded) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
        for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
            const name = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.mlp.experts.{s}_proj.weight.{s}", .{ layer, proj, leaf });
            const entry = hdr.find(name) orelse {
                log.err("inkling2_experts: missing tensor '{s}'\n", .{name});
                return error.Inkling2ExpertMissing;
            };
            loaded[pi * 3 + li] = try safetensors.makeArrayFilled(gpa, entry.dtype, entry.shape, entry.nbytes, s, Ctx{
                .fd = fd,
                .pos = hdr.data_start + entry.offset,
            }, Ctx.fill);
        }
    }
    const bank: exl3.Bank = .{
        .gate = .{ .trellis = loaded[0], .suh = loaded[1], .svh = loaded[2] },
        .up = .{ .trellis = loaded[3], .suh = loaded[4], .svh = loaded[5] },
        .down = .{ .trellis = loaded[6], .suh = loaded[7], .svh = loaded[8] },
    };
    return owned_weights.raggedOwned(s, &.{bank}, .pair_major, null);
}

/// Como `loadLayerExperts` pero lee SOLO las filas de los expertos pedidos (eje 0 de cada uno de los
/// 9 tensores) con `pread` por experto. El `Ragged` devuelto tiene `experts.len` expertos, en el
/// orden dado. `experts` debe ser único; el llamador lo garantiza.
pub fn loadLayerExpertsSubset(
    gpa: std.mem.Allocator,
    s: mlx.mlx_stream,
    pack_dir: []const u8,
    layer: u32,
    experts: []const u32,
) !exl3.Ragged {
    if (experts.len == 0) return error.Inkling2ExpertMissing;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();
    const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    const hdr = try safetensors.readHeaderFd(aa, fd);
    _ = try checkPackFormat(&hdr);

    const Gather = struct {
        fd: std.c.fd_t,
        base: u64,
        stride: u64,
        list: []const u32,
        fn fill(ctx: @This(), dst: []u8) anyerror!void {
            for (ctx.list, 0..) |e, i| {
                const n: usize = @intCast(ctx.stride);
                const row = dst[i * n ..][0..n];
                const src = ctx.base + @as(u64, e) * ctx.stride;
                var done: usize = 0;
                while (done < n) {
                    const off: std.c.off_t = @intCast(src + done);
                    const r = std.c.pread(ctx.fd, row[done..].ptr, n - done, off);
                    if (r <= 0) return error.SafetensorsCorrupt;
                    done += @intCast(r);
                }
            }
        }
    };
    var loaded: [9]Arr = @splat(.{});
    defer for (loaded) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(a);
    };
    for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
        for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
            const name = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.mlp.experts.{s}_proj.weight.{s}", .{ layer, proj, leaf });
            const entry = hdr.find(name) orelse {
                log.err("inkling2_experts: missing tensor '{s}'\n", .{name});
                return error.Inkling2ExpertMissing;
            };
            const n_all: usize = @intCast(entry.shape[0]);
            if (n_all == 0) return error.Inkling2ExpertMissing;
            const stride = entry.nbytes / n_all;
            const S = c_int;
            const nshape = try aa.alloc(S, entry.shape.len);
            @memcpy(nshape, entry.shape);
            nshape[0] = @intCast(@as(usize, experts.len));
            loaded[pi * 3 + li] = try safetensors.makeArrayFilled(gpa, entry.dtype, nshape, stride * experts.len, s, Gather{
                .fd = fd,
                .base = hdr.data_start + entry.offset,
                .stride = stride,
                .list = experts,
            }, Gather.fill);
        }
    }
    const bank: exl3.Bank = .{
        .gate = .{ .trellis = loaded[0], .suh = loaded[1], .svh = loaded[2] },
        .up = .{ .trellis = loaded[3], .suh = loaded[4], .svh = loaded[5] },
        .down = .{ .trellis = loaded[6], .suh = loaded[7], .svh = loaded[8] },
    };
    return owned_weights.raggedOwned(s, &.{bank}, .pair_major, null);
}

/// El pack de expertos de una capa con descriptor de archivo persistente, slabs GPU preasignados y
/// LRU por experto: `resolve` solo hace `pread` de los expertos que faltan, directo a un slab que
/// la GPU ya tiene mapeado (sin buffers temporales ni copias extra por token). El fd y la metadata
/// del archivo (`codebook`/`window`/`k`/`tile_order`, shapes y strides de los 9 tensores) se
/// parsean una sola vez en `init`.
pub const LayerSlabCache = struct {
    gpa: std.mem.Allocator,
    /// Descriptor abierto en `init` y cerrado en `deinit`.
    fd: std.c.fd_t,
    /// Offset en el archivo y stride por experto (bytes) de cada uno de los 9 tensores, en el orden
    /// `part * 3 + pi` (igual que `owned_weights.raggedOwned`): `0..2` trellis de gate/up/down,
    /// `3..5` suh y `6..8` svh.
    offsets: [9]u64,
    strides: [9]usize,
    n_experts: u32,
    hidden: u32,
    inter: u32,
    rates: [3]u32,
    /// Slabs preasignados: `@min(requested_slots, n_experts)` expertos por capa.
    slots: u32,
    regions: [9]?*model_weights.MappedRegion,
    /// Punteros escribibles de cada region (tomados antes de `wrapOwned`; la region vive mientras
    /// viva el `Ragged`).
    ptrs: [9][*]u8,
    rb: exl3.Ragged,
    slot_of_expert: []i32,
    expert_of_slot: []i32,
    last_used: []u64,
    /// Scratch para los misses de la llamada actual a `resolve` (tamaño `slots`).
    miss_scratch: []Miss,
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, s: mlx.mlx_stream, pack_dir: []const u8, layer: u32, requested_slots: u32) !LayerSlabCache {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const aa = arena.allocator();
        const path_z = try std.fmt.allocPrintSentinel(aa, "{s}/layer-{d}.experts.stq.safetensors", .{ pack_dir, layer }, 0);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        var fd_live = true;
        errdefer if (fd_live) {
            _ = std.c.close(fd);
        };
        const hdr = try safetensors.readHeaderFd(aa, fd);
        _ = try checkPackFormat(&hdr);

        var offsets: [9]u64 = undefined;
        var strides: [9]usize = undefined;
        var grids: [3]exl3.group_layout.TileDims = undefined;
        var n_experts: u32 = 0;
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| {
            for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
                const name = try std.fmt.allocPrint(aa, "model.llm.layers.{d}.mlp.experts.{s}_proj.weight.{s}", .{ layer, proj, leaf });
                const entry = hdr.find(name) orelse {
                    log.err("inkling2_experts: missing tensor '{s}'\n", .{name});
                    return error.Inkling2ExpertMissing;
                };
                if (entry.shape.len < 2 or entry.shape[0] <= 0) return error.Inkling2ExpertMissing;
                const e: usize = @intCast(entry.shape[0]);
                if (li == 0) {
                    if (entry.dtype != .uint16 or entry.shape.len > 5) return error.BadExl3Shape;
                    var wide: [5]u64 = undefined;
                    for (entry.shape, 0..) |d, i| wide[i] = std.math.cast(u64, d) orelse return error.BadExl3Shape;
                    grids[pi] = exl3.group_layout.tileDims(.pair_major, wide[0..entry.shape.len]) orelse return error.BadExl3Shape;
                    if (pi == 0) n_experts = @intCast(e);
                } else {
                    if (entry.dtype != .float16 or entry.shape[1] <= 0) return error.BadExl3Shape;
                }
                if (e != n_experts) return error.BadExl3Shape;
                if (entry.nbytes % e != 0) return error.BadExl3Shape;
                offsets[li * 3 + pi] = @as(u64, @intCast(hdr.data_start)) + entry.offset;
                strides[li * 3 + pi] = entry.nbytes / e;
            }
        }
        const hidden: u32 = @intCast(grids[0].it * 16);
        const inter: u32 = @intCast(grids[0].ot * 16);
        var rates: [3]u32 = undefined;
        for (0..3) |pi| {
            rates[pi] = (exl3.format.kFromPackedDim(@intCast(grids[pi].n)) orelse return error.BadExl3Shape).n;
            const in: usize = if (pi == 2) inter else hidden;
            const out: usize = if (pi == 2) hidden else inter;
            if (strides[3 + pi] != in * 2 or strides[6 + pi] != out * 2) return error.BadExl3Shape;
        }
        const slots: u32 = @min(requested_slots, n_experts);
        var regions: [9]?*model_weights.MappedRegion = @splat(null);
        var regions_tracked = true;
        errdefer if (regions_tracked) for (regions) |r| if (r) |p| model_weights.destroyRegion(p);
        for (0..9) |k| regions[k] = try model_weights.ownedRegion(@as(usize, slots) * strides[k]);
        var ptrs: [9][*]u8 = undefined;
        for (0..9) |k| ptrs[k] = regions[k].?.ptr;
        const slot_of_expert = try gpa.alloc(i32, n_experts);
        @memset(slot_of_expert, -1);
        const expert_of_slot = gpa.alloc(i32, slots) catch |err| {
            gpa.free(slot_of_expert);
            return err;
        };
        @memset(expert_of_slot, -1);
        const last_used = gpa.alloc(u64, slots) catch |err| {
            gpa.free(slot_of_expert);
            gpa.free(expert_of_slot);
            return err;
        };
        @memset(last_used, 0);
        const miss_scratch = gpa.alloc(Miss, slots) catch |err| {
            gpa.free(slot_of_expert);
            gpa.free(expert_of_slot);
            gpa.free(last_used);
            return err;
        };
        var self: LayerSlabCache = .{
            .gpa = gpa,
            .fd = fd,
            .offsets = offsets,
            .strides = strides,
            .n_experts = n_experts,
            .hidden = hidden,
            .inter = inter,
            .rates = rates,
            .slots = slots,
            .regions = regions,
            .ptrs = ptrs,
            .rb = .{},
            .slot_of_expert = slot_of_expert,
            .expert_of_slot = expert_of_slot,
            .last_used = last_used,
            .miss_scratch = miss_scratch,
        };
        errdefer self.deinit();
        regions_tracked = false;
        fd_live = false;
        var arrays: [9]Arr = @splat(.{ .ctx = null });
        defer for (arrays) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (0..3) |pi| {
            const in: c_int = @intCast(if (pi == 2) inter else hidden);
            const out: c_int = @intCast(if (pi == 2) hidden else inter);
            const rc: c_int = @intCast(slots);
            arrays[pi] = try model_weights.wrapOwned(&self.regions[pi], &.{@intCast(@as(usize, slots) * strides[pi] / 2)}, .uint16);
            arrays[3 + pi] = try model_weights.wrapOwned(&self.regions[3 + pi], &.{ rc, in }, .float16);
            arrays[6 + pi] = try model_weights.wrapOwned(&self.regions[6 + pi], &.{ rc, out }, .float16);
        }
        self.rb = try exl3.Ragged.initPools(s, hidden, inter, &.{.{ .slots = slots, .rates = rates }}, arrays[0..3].*, arrays[3..6].*, arrays[6..9].*);
        self.rb.tile_major = true;
        return self;
    }

    /// Resuelve los expertos a los slots del cache: primero los hits (fijados con el `clock` actual,
    /// que nunca se desalojan), luego asigna los slots victima de los misses (en orden determinista)
    /// y carga todos los misses con `pread` paralelo (hasta 8 hilos) directo a sus slots.
    /// Precondicion: `experts.len <= slots`, `out_slots.len == experts.len` y elementos unicos
    /// `< n_experts`. Devuelve el `Ragged` de la capa.
    pub fn resolve(self: *LayerSlabCache, experts: []const u32, out_slots: []u32) !*const exl3.Ragged {
        std.debug.assert(experts.len <= self.slots and out_slots.len == experts.len);
        self.clock += 1;
        for (experts, out_slots) |e, *o| {
            const sl = self.slot_of_expert[e];
            if (sl >= 0) {
                const us: usize = @intCast(sl);
                self.last_used[us] = self.clock;
                o.* = @intCast(sl);
                self.hits += 1;
            }
        }
        var n_miss: usize = 0;
        for (experts, out_slots) |e, *o| {
            if (self.slot_of_expert[e] >= 0) continue;
            var victim: ?usize = null;
            for (self.expert_of_slot, 0..) |es, si| {
                if (es < 0) {
                    victim = si;
                    break;
                }
            }
            if (victim == null) {
                var best: usize = 0;
                for (1..self.last_used.len) |si| {
                    if (self.last_used[si] < self.last_used[best]) best = si;
                }
                victim = best;
            }
            const v = victim.?;
            if (self.expert_of_slot[v] >= 0) self.slot_of_expert[@intCast(self.expert_of_slot[v])] = -1;
            self.miss_scratch[n_miss] = .{ .e = e, .v = v };
            n_miss += 1;
            self.slot_of_expert[e] = @intCast(v);
            self.expert_of_slot[v] = @intCast(e);
            self.last_used[v] = self.clock;
            o.* = @intCast(v);
            self.misses += 1;
        }
        try loadMisses(self, self.miss_scratch[0..n_miss]);
        return &self.rb;
    }

    /// Fallback cuando `experts.len > slots` (prefill largo con muchos expertos unicos): reutiliza
    /// el fd y los offsets/strides del cache (sin `open` ni parseo JSON), aloja regiones del tamano
    /// exacto de `experts.len` y hace `pread` directo a ellas (sin `makeArrayFilled` ni la doble
    /// copia de `raggedOwned`).
    pub fn loadSubsetDirect(self: *const LayerSlabCache, _: std.mem.Allocator, s: mlx.mlx_stream, experts: []const u32) !exl3.Ragged {
        const n = experts.len;
        var regions: [9]?*model_weights.MappedRegion = @splat(null);
        errdefer for (regions) |r| if (r) |p| model_weights.destroyRegion(p);
        for (0..9) |k| regions[k] = try model_weights.ownedRegion(n * self.strides[k]);
        if (n < 2) {
            for (0..9) |k| {
                const dst = regions[k].?.ptr;
                for (experts, 0..) |e, i| {
                    try preadAll(self.fd, dst[i * self.strides[k] ..][0..self.strides[k]], self.offsets[k] + @as(u64, e) * self.strides[k]);
                }
            }
        } else {
            const SubLoader = struct {
                cache: *const LayerSlabCache,
                dsts: [9][*]u8,
                experts: []const u32,
                n: usize,
                errs: [8]?anyerror = @splat(null),

                fn run(ctx: *@This(), w: usize) void {
                    const lo = ctx.experts.len * w / ctx.n;
                    const hi = ctx.experts.len * (w + 1) / ctx.n;
                    for (lo..hi) |i| {
                        for (0..9) |k| {
                            preadAll(ctx.cache.fd, ctx.dsts[k][i * ctx.cache.strides[k] ..][0..ctx.cache.strides[k]], ctx.cache.offsets[k] + @as(u64, ctx.experts[i]) * ctx.cache.strides[k]) catch |e| {
                                if (ctx.errs[w] == null) ctx.errs[w] = e;
                                return;
                            };
                        }
                    }
                }
            };
            var dsts: [9][*]u8 = undefined;
            for (0..9) |k| dsts[k] = regions[k].?.ptr;
            const nw = @min(n, 8);
            var loader = SubLoader{ .cache = self, .dsts = dsts, .experts = experts, .n = nw };
            var threads: [7]std.Thread = undefined;
            var spawned: usize = 0;
            defer for (threads[0..spawned]) |th| th.join();
            var w: usize = 1;
            while (w < nw) : (w += 1) {
                threads[spawned] = std.Thread.spawn(.{}, SubLoader.run, .{ &loader, w }) catch break;
                spawned += 1;
            }
            loader.run(0);
            if (spawned + 1 < nw) for (spawned + 1..nw) |wi| loader.run(wi);
            for (loader.errs) |e| if (e) |err| return err;
        }
        var arrays: [9]Arr = @splat(.{ .ctx = null });
        defer for (arrays) |a| if (a.ctx != null) {
            _ = mlx.mlx_array_free(a);
        };
        for (0..3) |pi| {
            const in: c_int = @intCast(if (pi == 2) self.inter else self.hidden);
            const out: c_int = @intCast(if (pi == 2) self.hidden else self.inter);
            const rc: c_int = @intCast(n);
            arrays[pi] = try model_weights.wrapOwned(&regions[pi], &.{@intCast(n * self.strides[pi] / 2)}, .uint16);
            arrays[3 + pi] = try model_weights.wrapOwned(&regions[3 + pi], &.{ rc, in }, .float16);
            arrays[6 + pi] = try model_weights.wrapOwned(&regions[6 + pi], &.{ rc, out }, .float16);
        }
        var rb = try exl3.Ragged.initPools(s, self.hidden, self.inter, &.{.{ .slots = @intCast(n), .rates = self.rates }}, arrays[0..3].*, arrays[3..6].*, arrays[6..9].*);
        rb.tile_major = true;
        return rb;
    }

    pub fn deinit(self: *LayerSlabCache) void {
        self.rb.deinit();
        for (self.regions) |r| if (r) |p| model_weights.destroyRegion(p);
        self.gpa.free(self.slot_of_expert);
        self.gpa.free(self.expert_of_slot);
        self.gpa.free(self.last_used);
        self.gpa.free(self.miss_scratch);
        _ = std.c.close(self.fd);
    }
};

/// Runs Inkling-2's softcapped SwiGLU MoE (`gate_cap = 4`, `up_cap = 25`) over `x` `[T, hidden]`, returning `[T, hidden]` FP32.
pub fn routed(s: mlx.mlx_stream, rb: *const exl3.Ragged, x: Arr, picks: Arr, weights: Arr) !Arr {
    return routedDec(s, rb, x, picks, weights, .{ .codebook = .pair1, .window = .w16 });
}

/// Como `routed` pero con el `Decode` del pack (pair1/w16 para Small, spec1/w16 con su tabla para Mini).
pub fn routedDec(s: mlx.mlx_stream, rb: *const exl3.Ragged, x: Arr, picks: Arr, weights: Arr, dec: exl3.format.Decode) !Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const sh = mlx.getShape(picks);
    const t = sh[0];
    const k = sh[1];
    const flat = try o.reshape(try o.cast(picks, .uint32), &.{t * k});
    const scores = try o.reshape(try o.cast(weights, .float32), &.{t * k});
    const xb = try o.cast(x, .bfloat16);
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    defer exl3.kernels.setDecodeParams(.mul1);
    const y = if (@as(usize, @intCast(t)) <= exl3.kernels.DECODE_ROWS_MAX)
        try o.own(try exl3.rate_groups.moeDecodeSoftcapped(s, xb, rb, flat, scores, k, .float32, 4.0, 25.0))
    else
        try o.own(try exl3.rate_groups.moePrefillSoftcapped(s, xb, rb, flat, scores, k, 4.0, 25.0));
    return o.result(try o.reshape(try o.cast(y, .float32), &.{ t, mlx.getShape(x)[1] }));
}

fn projBatchPairMajor(
    srcs: []const f32,
    tr: []const u16,
    suh: []const u16,
    svh: []const u16,
    m: usize,
    in_f: usize,
    out_f: usize,
    n: u32,
    d: exl3.format.Decode,
    sc: []f32,
    dst: []f32,
) void {
    const Vec = @Vector(16, f32);
    for (0..m) |k| {
        const srow = srcs[k * in_f ..][0..in_f];
        const crow = sc[k * in_f ..][0..in_f];
        for (srow, suh, crow) |v, sb, *o| o.* = v * exl3.format.f16BitsToF32(sb);
        var b: usize = 0;
        while (b < in_f) : (b += exl3.format.HAD_DIM) exl3.format.hadamard128(crow[b..][0..exl3.format.HAD_DIM]);
    }
    @memset(dst[0 .. m * out_f], 0);
    var tile_u16: [exl3.format.TILE_VALUES]u16 = undefined;
    var tile_f: [16]Vec = undefined;
    const it = in_f / 16;
    const ot = out_f / 16;
    for (0..it) |tk| for (0..ot) |tn| {
        const tile_idx = ((tn / 2) * it + tk) * 2 + (tn % 2);
        exl3.format.decodeTile(tr[tile_idx * n ..][0..n], .{ .n = n }, d, &tile_u16);
        for (0..16) |r| {
            var row_v: [16]f32 = undefined;
            for (0..16) |c| row_v[c] = exl3.format.f16BitsToF32(tile_u16[r * 16 + c]);
            tile_f[r] = row_v;
        }
        for (0..m) |k| {
            const crow = sc[k * in_f + tk * 16 ..][0..16];
            const dptr = dst[k * out_f + tn * 16 ..][0..16];
            var acc: Vec = dptr.*;
            for (0..16) |r| {
                const sv: Vec = @splat(crow[r]);
                acc += sv * tile_f[r];
            }
            dptr.* = acc;
        }
    };
    for (0..m) |k| {
        const drow = dst[k * out_f ..][0..out_f];
        var o: usize = 0;
        while (o < out_f) : (o += exl3.format.HAD_DIM) exl3.format.hadamard128(drow[o..][0..exl3.format.HAD_DIM]);
        for (drow, svh) |*v, sb| v.* *= exl3.format.f16BitsToF32(sb);
    }
}

fn relRms(got: []const f32, want: []const f32) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (got, want) |g, w| {
        const d = @as(f64, g) - @as(f64, w);
        num += d * d;
        den += @as(f64, w) * @as(f64, w);
    }
    return if (den == 0) 0 else @sqrt(num / den);
}

fn hostTruthPairMajor(
    alloc: std.mem.Allocator,
    rb: *const exl3.Ragged,
    xf: []const f32,
    picks: []const u32,
    weights: []const f32,
    rows: usize,
    topk: usize,
    dec: exl3.format.Decode,
) ![]f32 {
    const hf: usize = @intCast(rb.hidden);
    const idf: usize = @intCast(rb.inter);
    const n_exp: usize = rb.experts;
    const out = try alloc.alloc(f32, rows * hf);
    errdefer alloc.free(out);
    @memset(out, 0);

    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    @memset(counts, 0);
    for (picks) |e| counts[e] += 1;
    const offsets = try alloc.alloc(usize, n_exp + 1);
    defer alloc.free(offsets);
    var cur: usize = 0;
    var active_n: usize = 0;
    for (counts, 0..) |c, e| {
        offsets[e] = cur;
        cur += c;
        if (c > 0) active_n += 1;
    }
    offsets[n_exp] = cur;
    const active = try alloc.alloc(u32, active_n);
    defer alloc.free(active);
    const fill = try alloc.alloc(usize, n_exp);
    defer alloc.free(fill);
    @memcpy(fill, offsets[0..n_exp]);
    var ai: usize = 0;
    for (counts, 0..) |c, e| if (c > 0) {
        active[ai] = @intCast(e);
        ai += 1;
    };
    const grouped = try alloc.alloc(usize, picks.len);
    defer alloc.free(grouped);
    for (picks, 0..) |e, si| {
        grouped[fill[e]] = si;
        fill[e] += 1;
    }
    const slot_dy = try alloc.alloc(f32, picks.len * hf);
    defer alloc.free(slot_dy);

    const Ctx = struct {
        tr: [3][]const u16,
        suh: [3][]const u16,
        svh: [3][]const u16,
        xf: []const f32,
        offsets: []const usize,
        grouped: []const usize,
        active: []const u32,
        slot_dy: []f32,
        hf: usize,
        idf: usize,
        topk: usize,
        n: u32,
        dec: exl3.format.Decode,
        next: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

        fn work(self: *@This()) void {
            const pa = std.heap.page_allocator;
            const tiles = (self.hf / 16) * (self.idf / 16);
            var max_m: usize = 0;
            for (self.active) |e| max_m = @max(max_m, self.offsets[e + 1] - self.offsets[e]);
            const x_buf = pa.alloc(f32, max_m * self.hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(x_buf);
            const sc_buf = pa.alloc(f32, max_m * @max(self.hf, self.idf)) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(sc_buf);
            const gy_buf = pa.alloc(f32, max_m * self.idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(gy_buf);
            const uy_buf = pa.alloc(f32, max_m * self.idf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(uy_buf);
            const dy_buf = pa.alloc(f32, max_m * self.hf) catch {
                self.err.store(true, .release);
                return;
            };
            defer pa.free(dy_buf);
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.active.len) break;
                const e = self.active[idx];
                const slots = self.grouped[self.offsets[e]..self.offsets[e + 1]];
                const m = slots.len;
                for (slots, 0..) |si, k| @memcpy(x_buf[k * self.hf ..][0..self.hf], self.xf[(si / self.topk) * self.hf ..][0..self.hf]);
                projBatchPairMajor(x_buf, self.tr[0][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[0][e * self.hf ..][0..self.hf], self.svh[0][e * self.idf ..][0..self.idf], m, self.hf, self.idf, self.n, self.dec, sc_buf, gy_buf);
                projBatchPairMajor(x_buf, self.tr[1][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[1][e * self.hf ..][0..self.hf], self.svh[1][e * self.idf ..][0..self.idf], m, self.hf, self.idf, self.n, self.dec, sc_buf, uy_buf);
                for (gy_buf[0 .. m * self.idf], uy_buf[0 .. m * self.idf]) |*gv, uv| {
                    const g = gv.*;
                    gv.* = (4.0 * std.math.tanh(g / 4.0)) * (1.0 / (1.0 + @exp(-g))) * (25.0 * std.math.tanh(uv / 25.0));
                }
                projBatchPairMajor(gy_buf, self.tr[2][e * tiles * self.n ..][0 .. tiles * self.n], self.suh[2][e * self.idf ..][0..self.idf], self.svh[2][e * self.hf ..][0..self.hf], m, self.idf, self.hf, self.n, self.dec, sc_buf, dy_buf);
                for (slots, 0..) |si, k| @memcpy(self.slot_dy[si * self.hf ..][0..self.hf], dy_buf[k * self.hf ..][0..self.hf]);
            }
        }
    };
    var ctx: Ctx = .{
        .tr = .{ u16Slice(rb.trellis[0]), u16Slice(rb.trellis[1]), u16Slice(rb.trellis[2]) },
        .suh = .{ u16Slice(rb.suh[0]), u16Slice(rb.suh[1]), u16Slice(rb.suh[2]) },
        .svh = .{ u16Slice(rb.svh[0]), u16Slice(rb.svh[1]), u16Slice(rb.svh[2]) },
        .xf = xf,
        .offsets = offsets,
        .grouped = grouped,
        .active = active,
        .slot_dy = slot_dy,
        .hf = hf,
        .idf = idf,
        .topk = topk,
        .n = rb.rates[0][0],
        .dec = dec,
    };
    const n_threads = @min(@as(usize, 16), @max(@as(usize, 1), std.Thread.getCpuCount() catch 4));
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_threads - 1) |i| {
        threads[i] = try std.Thread.spawn(.{}, Ctx.work, .{&ctx});
        spawned += 1;
    }
    ctx.work();
    for (threads[0..spawned]) |th| th.join();
    if (ctx.err.load(.acquire)) return error.OutOfMemory;
    for (0..rows) |r| {
        const dst = out[r * hf ..][0..hf];
        for (0..topk) |j| {
            const w = weights[r * topk + j];
            const src = slot_dy[(r * topk + j) * hf ..][0..hf];
            for (dst, src) |*d, v| d.* += w * v;
        }
    }
    return out;
}

fn u16Slice(a: Arr) []const u16 {
    return @as([*]const u16, @ptrCast(@alignCast(safetensors.bytesOf(a).?.ptr)))[0..mlx.mlx_array_size(a)];
}

const test_pack_dir = "/Users/chainmakers/models/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2";

fn checkPackExists() !void {
    const fd = std.c.open(test_pack_dir ++ "/layer-0.experts.stq.safetensors", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.SkipZigTest;
    _ = std.c.close(fd);
}

fn runPackParityIn(dir: []const u8, rows: usize, tol: f64, label: []const u8) !void {
    var buf: [512:0]u8 = undefined;
    const p = std.fmt.bufPrintSentinel(&buf, "{s}/layer-0.experts.stq.safetensors", .{dir}, 0) catch return error.SkipZigTest;
    const fd0 = std.c.open(p.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd0 < 0) return error.SkipZigTest;
    _ = std.c.close(fd0);
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const dec = try packDecode(dir, 0);
    var rb = try loadLayerExperts(gpa, s, dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const topk: usize = 8;
    var prng = std.Random.DefaultPrng.init(0x5eed1234 + rows);
    const rng = prng.random();

    const xf = try gpa.alloc(f32, rows * hf);
    defer gpa.free(xf);
    for (xf) |*v| v.* = rng.floatNorm(f32);

    const picks = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks);
    const weights = try gpa.alloc(f32, rows * topk);
    defer gpa.free(weights);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (0..topk) |j| {
            var e = rng.uintLessThan(u32, rb.experts);
            while (std.mem.indexOfScalar(u32, picks[r * topk ..][0..j], e) != null) {
                e = (e + 1) % rb.experts;
            }
            picks[r * topk + j] = e;
            const w = 0.05 + rng.float(f32);
            weights[r * topk + j] = w;
            sum += w;
        }
        for (weights[r * topk ..][0..topk]) |*w| w.* /= sum;
    }

    const x_arr = mlx.mlx_array_new_data(xf.ptr, &.{ @intCast(rows), @intCast(hf) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const p_arr = mlx.mlx_array_new_data(picks.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(p_arr);
    const w_arr = mlx.mlx_array_new_data(weights.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_arr);

    const y_arr = try routedDec(s, &rb, x_arr, p_arr, w_arr, dec);
    defer _ = mlx.mlx_array_free(y_arr);
    try mlx.check(mlx.mlx_array_eval(y_arr));
    const y_gpu = (mlx.mlx_array_data_float32(y_arr) orelse return error.Unreadable)[0 .. rows * hf];

    const truth = try hostTruthPairMajor(gpa, &rb, xf, picks, weights, rows, topk, dec);
    defer gpa.free(truth);
    const rel = relRms(y_gpu, truth);
    if (rel >= tol) std.debug.print("inkling2_experts {s} (T={d}, k={d}): relRms={d:.6}\n", .{ label, rows, topk, rel });
    try std.testing.expect(rel < tol);
}

fn runPackParity(rows: usize, tol: f64, label: []const u8) !void {
    try checkPackExists();
    try runPackParityIn(test_pack_dir, rows, tol, label);
}

test "inkling2_experts: layer 0 decode (T=2) vs host truth" {
    try runPackParity(2, 0.01, "decode");
}

test "inkling2_experts: layer 0 prefill (T=40) vs host truth" {
    try runPackParity(40, 0.05, "prefill");
}

/// Pack real de expertos de Inkling-2-Mini (spec1/w16/k6), capa 0: `routedDec` contra la verdad
/// decodificada en el host, como los tests de 2bpw del Small.
const mini_pack_dir = "/Users/chainmakers/models/Inkling-2-Mini-Sushi-STQ-6bpw-expertos";

test "inkling2_experts: Mini layer 0 decode (T=2) vs host truth" {
    try runPackParityIn(mini_pack_dir, 2, 0.01, "mini decode");
}

test "inkling2_experts: Mini layer 0 prefill (T=40) vs host truth" {
    try runPackParityIn(mini_pack_dir, 40, 0.05, "mini prefill");
}

/// El pack de referencia para los tests de subconjunto: el v2 (filas interleaved) si existe su
/// `layer-0`, si no el viejo.
fn packDirHasLayer0(comptime dir: []const u8) bool {
    var buf: [512:0]u8 = undefined;
    const p = dir ++ "/layer-0.experts.stq.safetensors";
    if (p.len >= buf.len) return false;
    @memcpy(buf[0..p.len], p);
    buf[p.len] = 0;
    return std.c.access(&buf, std.c.F_OK) == 0;
}

fn subsetPackDir() ?[]const u8 {
    if (packDirHasLayer0(fixed_pack_dir)) return fixed_pack_dir;
    if (packDirHasLayer0(test_pack_dir)) return test_pack_dir;
    return null;
}

/// `routed` con el subconjunto (picks remapeados a índices locales) == `routed` con la capa entera
/// (mismos picks): son los mismos bytes, la diferencia máxima debe ser < 1e-5.
fn runSubsetParity(rows: usize, label: []const u8) !void {
    const dir = subsetPackDir() orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var rb = try loadLayerExperts(gpa, s, dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const topk: usize = 8;
    var prng = std.Random.DefaultPrng.init(0xa11ce + rows);
    const rng = prng.random();

    const xf = try gpa.alloc(f32, rows * hf);
    defer gpa.free(xf);
    for (xf) |*v| v.* = rng.floatNorm(f32);

    const picks = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks);
    const weights = try gpa.alloc(f32, rows * topk);
    defer gpa.free(weights);
    for (0..rows) |r| {
        var sum: f32 = 0;
        for (0..topk) |j| {
            var e = rng.uintLessThan(u32, rb.experts);
            while (std.mem.indexOfScalar(u32, picks[r * topk ..][0..j], e) != null) {
                e = (e + 1) % rb.experts;
            }
            picks[r * topk + j] = e;
            const w = 0.05 + rng.float(f32);
            weights[r * topk + j] = w;
            sum += w;
        }
        for (weights[r * topk ..][0..topk]) |*w| w.* /= sum;
    }

    // Expertos únicos en orden de primera aparición (el mismo orden que `moeStq`).
    const local = try gpa.alloc(u32, rb.experts);
    defer gpa.free(local);
    @memset(local, std.math.maxInt(u32));
    const uniq = try gpa.alloc(u32, @min(picks.len, rb.experts));
    defer gpa.free(uniq);
    var n_uniq: usize = 0;
    for (picks) |p| {
        if (local[p] == std.math.maxInt(u32)) {
            local[p] = @intCast(n_uniq);
            uniq[n_uniq] = p;
            n_uniq += 1;
        }
    }
    const picks_loc = try gpa.alloc(u32, picks.len);
    defer gpa.free(picks_loc);
    for (picks, picks_loc) |p, *dst| dst.* = local[p];

    var sub = try loadLayerExpertsSubset(gpa, s, dir, 0, uniq[0..n_uniq]);
    defer sub.deinit();
    try std.testing.expectEqual(n_uniq, sub.experts);
    for (sub.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const x_arr = mlx.mlx_array_new_data(xf.ptr, &.{ @intCast(rows), @intCast(hf) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const p_arr = mlx.mlx_array_new_data(picks.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(p_arr);
    const pl_arr = mlx.mlx_array_new_data(picks_loc.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
    defer _ = mlx.mlx_array_free(pl_arr);
    const w_arr = mlx.mlx_array_new_data(weights.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_arr);

    const y_full = try routed(s, &rb, x_arr, p_arr, w_arr);
    defer _ = mlx.mlx_array_free(y_full);
    try mlx.check(mlx.mlx_array_eval(y_full));
    const y_sub = try routed(s, &sub, x_arr, pl_arr, w_arr);
    defer _ = mlx.mlx_array_free(y_sub);
    try mlx.check(mlx.mlx_array_eval(y_sub));

    const full = (mlx.mlx_array_data_float32(y_full) orelse return error.Unreadable)[0 .. rows * hf];
    const subd = (mlx.mlx_array_data_float32(y_sub) orelse return error.Unreadable)[0 .. rows * hf];
    var max_diff: f32 = 0;
    for (full, subd) |f, d| max_diff = @max(max_diff, @abs(f - d));
    if (max_diff >= 1e-5) std.debug.print("inkling2_experts subset {s} (T={d}): max_diff={d:.9}\n", .{ label, rows, max_diff });
    try std.testing.expect(max_diff < 1e-5);
}

test "inkling2_experts: layer 0 subset (T=2) == full layer" {
    try runSubsetParity(2, "decode");
}

test "inkling2_experts: layer 0 subset (T=40) == full layer" {
    try runSubsetParity(40, "prefill");
}

/// `LayerSlabCache` de capa 0 con 6 slots: hits, misses y eviccion LRU contra
/// `loadLayerExpertsSubset` (mismos bytes, diferencia maxima < 1e-5).
fn runSlabCacheParity(rows: usize) !void {
    const dir = subsetPackDir() orelse return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var cache = try LayerSlabCache.init(gpa, s, dir, 0, 6);
    defer cache.deinit();
    for (cache.rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(cache.rb.hidden);
    const topk: usize = 4;
    var prng = std.Random.DefaultPrng.init(0x51abcde + rows);
    const rng = prng.random();

    const xf = try gpa.alloc(f32, rows * hf);
    defer gpa.free(xf);
    for (xf) |*v| v.* = rng.floatNorm(f32);
    const weights = try gpa.alloc(f32, rows * topk);
    defer gpa.free(weights);
    for (weights) |*w| w.* = 0.05 + rng.float(f32);

    const x_arr = mlx.mlx_array_new_data(xf.ptr, &.{ @intCast(rows), @intCast(hf) }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const w_arr = mlx.mlx_array_new_data(weights.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .float32);
    defer _ = mlx.mlx_array_free(w_arr);

    const steps = [_][]const u32{
        &.{ 0, 5, 10, 15 }, // 4 misses, 0 hits
        &.{ 5, 15, 20, 25 }, // 2 hits (5, 15) + 2 misses
        &.{ 30, 35, 40, 5 }, // 5 sigue en cache; 30/35/40 desalojan los menos usados
    };
    const expect_hits = [_]u64{ 0, 2, 3 };
    const expect_misses = [_]u64{ 4, 6, 9 };
    const local = try gpa.alloc(u32, cache.n_experts);
    defer gpa.free(local);
    const picks = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks);
    const picks_loc = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks_loc);
    const picks_sub = try gpa.alloc(u32, rows * topk);
    defer gpa.free(picks_sub);
    const out_slots = try gpa.alloc(u32, 4);
    defer gpa.free(out_slots);

    for (steps, expect_hits, expect_misses) |experts, want_hits, want_misses| {
        try std.testing.expect(cache.n_experts > experts[experts.len - 1]);
        const rb = try cache.resolve(experts, out_slots);
        try std.testing.expectEqual(want_hits, cache.hits);
        try std.testing.expectEqual(want_misses, cache.misses);
        @memset(local, std.math.maxInt(u32));
        for (experts, out_slots) |e, sl| local[e] = sl;
        for (0..rows) |r| for (0..topk) |j| {
            const k = (r + j) % experts.len;
            const e = experts[k];
            picks[r * topk + j] = e;
            picks_loc[r * topk + j] = local[e];
            picks_sub[r * topk + j] = @intCast(k);
        };
        {
            const p_arr = mlx.mlx_array_new_data(picks_loc.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(p_arr);
            const y_cache = try routed(s, rb, x_arr, p_arr, w_arr);
            defer _ = mlx.mlx_array_free(y_cache);
            try mlx.check(mlx.mlx_array_eval(y_cache));

            var sub = try loadLayerExpertsSubset(gpa, s, dir, 0, experts);
            defer sub.deinit();
            for (sub.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));
            const p_sub = mlx.mlx_array_new_data(picks_sub.ptr, &.{ @intCast(rows), @intCast(topk) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(p_sub);
            const y_sub = try routed(s, &sub, x_arr, p_sub, w_arr);
            defer _ = mlx.mlx_array_free(y_sub);
            try mlx.check(mlx.mlx_array_eval(y_sub));

            const cd = (mlx.mlx_array_data_float32(y_cache) orelse return error.Unreadable)[0 .. rows * hf];
            const sd = (mlx.mlx_array_data_float32(y_sub) orelse return error.Unreadable)[0 .. rows * hf];
            var max_diff: f32 = 0;
            for (cd, sd) |c, d| max_diff = @max(max_diff, @abs(c - d));
            if (max_diff >= 1e-5) std.debug.print("inkling2_experts slab cache (T={d}): max_diff={d:.9}\n", .{ rows, max_diff });
            try std.testing.expect(max_diff < 1e-5);
        }
    }
}

test "inkling2_experts: LayerSlabCache layer 0 hits y eviccion LRU" {
    try runSlabCacheParity(2);
}

fn decodeWeightPairMajor(
    tr: []const u16,
    suh: []const u16,
    svh: []const u16,
    in_f: usize,
    out_f: usize,
    n: u32,
    out: []f32,
) void {
    const dec: exl3.format.Decode = .{ .codebook = .pair1, .window = .w16 };
    const it = in_f / 16;
    const ot = out_f / 16;
    var tile_u16: [exl3.format.TILE_VALUES]u16 = undefined;
    for (0..it) |tk| for (0..ot) |tn| {
        const tile_idx = ((tn / 2) * it + tk) * 2 + (tn % 2);
        exl3.format.decodeTile(tr[tile_idx * n ..][0..n], .{ .n = n }, dec, &tile_u16);
        for (0..16) |r| for (0..16) |c| {
            out[(tk * 16 + r) * out_f + tn * 16 + c] = exl3.format.f16BitsToF32(tile_u16[r * 16 + c]);
        };
    };
    for (0..in_f) |r| {
        const row = out[r * out_f ..][0..out_f];
        var o: usize = 0;
        while (o < out_f) : (o += exl3.format.HAD_DIM) exl3.format.hadamard128(row[o..][0..exl3.format.HAD_DIM]);
        for (row, svh) |*v, sb| v.* *= exl3.format.f16BitsToF32(sb);
    }
    var col_buf: [exl3.format.HAD_DIM]f32 = undefined;
    var b: usize = 0;
    while (b < in_f) : (b += exl3.format.HAD_DIM) {
        for (0..out_f) |c| {
            for (0..exl3.format.HAD_DIM) |r| col_buf[r] = out[(b + r) * out_f + c];
            exl3.format.hadamard128(&col_buf);
            for (0..exl3.format.HAD_DIM) |r| out[(b + r) * out_f + c] = col_buf[r] * exl3.format.f16BitsToF32(suh[b + r]);
        }
    }
}

/// The pack built from the interleaved split (gate = even rows of `w13`, up = odd rows), Inkling's own layout.
/// The first pack (`test_pack_dir`) split `w13` in halves and pairs the wrong rows: its gate/up are not Inkling's.
const fixed_pack_dir = "/Users/chainmakers/models/Inkling-2-Small-Sushi-STQ-2.0bpw-expertos-v2";

test "inkling2_experts: layer 0 expert 0 gate/up NMSE vs BF16, rows interleaved" {
    {
        const fd = std.c.open(fixed_pack_dir ++ "/layer-0.experts.stq.safetensors", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SkipZigTest;
        _ = std.c.close(fd);
    }
    const ref_path = "/Volumes/Modelos/inkling2-piloto/L0-w13.bf16.safetensors";
    const ref_fd = std.c.open(ref_path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (ref_fd < 0) return error.SkipZigTest;
    defer _ = std.c.close(ref_fd);

    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const hdr = try safetensors.readHeaderFd(arena.allocator(), ref_fd);
    const entry = hdr.find("model.llm.layers.0.mlp.experts.w13.weight") orelse return error.Inkling2ExpertMissing;

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var rb = try loadLayerExperts(gpa, s, fixed_pack_dir, 0);
    defer rb.deinit();
    for (rb.storage()) |a| try mlx.check(mlx.mlx_array_eval(a));

    const hf: usize = @intCast(rb.hidden);
    const idf: usize = @intCast(rb.inter);
    const ref_bf16 = try gpa.alloc(u16, 2 * idf * hf);
    defer gpa.free(ref_bf16);
    try preadAll(ref_fd, std.mem.sliceAsBytes(ref_bf16), hdr.data_start + entry.offset);

    const w_dec = try gpa.alloc(f32, hf * idf);
    defer gpa.free(w_dec);
    const tiles = (hf / 16) * (idf / 16);
    const n = rb.rates[0][0];
    for ([_][]const u8{ "gate", "up" }, 0..) |name, pi| {
        decodeWeightPairMajor(u16Slice(rb.trellis[pi])[0 .. tiles * n], u16Slice(rb.suh[pi])[0..hf], u16Slice(rb.svh[pi])[0..idf], hf, idf, n, w_dec);
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..idf) |o| for (0..hf) |i| {
            const wd: f64 = w_dec[i * idf + o];
            const wr: f32 = @bitCast(@as(u32, ref_bf16[(2 * o + pi) * hf + i]) << 16);
            num += (wd - wr) * (wd - wr);
            den += @as(f64, wr) * @as(f64, wr);
        };
        const nmse = num / den;
        if (nmse >= 0.1) std.debug.print("inkling2_experts L0 E0 {s} NMSE={d:.6}\n", .{ name, nmse });
        try std.testing.expect(nmse < 0.1);
    }
}
