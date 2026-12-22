const std = @import("std");
const startDecode = @import("../core/convert_threads.zig").startDecode;
const metal_ctx = @import("../core/metal_ctx.zig");
const api = @import("sushi_trellis");
const format = api.format;
const codecs_call = @import("../codecs/call.zig");
const quantize = codecs_call.quantize;
const encode = codecs_call.encode;
const metal_search = codecs_call.metal_search;
const pack = @import("../core/pack.zig");
const shard = @import("../core/shard.zig");
const source = @import("../core/source.zig");
const st = @import("../core/safetensors.zig");
const stages_mod = @import("../core/stages.zig");
const pool_mod = @import("../core/pool.zig");
const gpu_factor = codecs_call.gpu_factor;
const fisher_mod = @import("../core/fisher.zig");
const target_mod = codecs_call.target;
const expectError = @import("../core/test_expect.zig").expectError;

pub const Geometry = struct { experts: usize, hidden: usize, inter: usize };

/// One rate group of a layer: the experts (source ids, ascending) whose gate/up and down share these rates.
pub const Class = struct {
    gate_up: format.Rate,
    down: format.Rate,
    ids: []const u32,
};

pub const Policy = struct {
    rate: format.Rate,
    dec: format.Decode,
    seed: u64 = 0x5eed_e3c0_de00_0001,
    mode: quantize.OutScales = .auto,
    min_rows: u64 = 64,
    batch: usize = 16,
    factor_precision: gpu_factor.Precision = .f64,
    pin_pass: u32 = encode.default_pin_pass,
    provenance: []const [2][]const u8 = &.{},
    /// The layer's rate groups in stored order; null writes one bank of every expert at `rate`.
    classes: ?[]const Class = null,
    /// The layer's output Fisher; each tensor's output scales then come from it (`fisher.scales`).
    fisher: ?*const fisher_mod.LayerFisher = null,
    fisher_config: fisher_mod.ScaleConfig = .{},
    /// Round the compensated target (`target.zig`) instead of W; the Hessian source must give the cross terms.
    target: bool = false,
    /// The checkpoint the experts are read from.
    arch: source.Arch = .qwen4_exp,
    /// The bank names and shard file; null keeps the Qwen layout. A named layer is always written as rate groups.
    naming: ?shard.Naming = null,
    /// Double-buffer host prep (3 units ahead) and hand off shard writes to `async_writer` when set.
    double_buffer: bool = false,
    async_writer: ?*AsyncWriter = null,
};

/// Two-lane background shard writer (lane 0 = expert shards `~2.4–3.3 GB`, lane 1 = trunk/generic shards)
/// so atomic `.tmp` + rename + `fsync` writes overlap with GPU work without trunk submission ever stalling
/// behind an in-flight expert shard `fsync`.
pub const AsyncWriter = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    lanes: [2]Lane = .{ .{}, .{} },

    const Lane = struct {
        thread: ?std.Thread = null,
        active: ?*Job = null,

        fn wait(self: *Lane) !void {
            if (self.thread) |th| {
                th.join();
                self.thread = null;
            }
            if (self.active) |job| {
                self.active = null;
                const err = job.err;
                job.deinit();
                if (err) |e| return e;
            }
        }
    };

    const Job = struct {
        allocator: std.mem.Allocator,
        io: std.Io,
        dir: std.Io.Dir,
        err: ?anyerror = null,
        payload: Payload,

        const Payload = union(enum) {
            groups: struct {
                all_banks: []Banks,
                groups: []shard.Group,
                nest: []u8,
                file: []u8,
                pair_major: bool,
                dec: format.Decode,
                prov_pairs: [][2][]const u8,
                prov_owned: [][]u8,
            },
            shard: struct {
                builder: pack.ShardBuilder,
                file: []u8,
                meta_pairs: [][2][]const u8,
                meta_owned: [][]u8,
            },
        };

        fn deinit(self: *Job) void {
            const a = self.allocator;
            switch (self.payload) {
                .groups => |*g| {
                    for (g.all_banks) |*b| b.deinit(a);
                    a.free(g.all_banks);
                    a.free(g.groups);
                    a.free(g.nest);
                    a.free(g.file);
                    for (g.prov_owned) |s| a.free(s);
                    a.free(g.prov_owned);
                    a.free(g.prov_pairs);
                },
                .shard => |*s| {
                    s.builder.deinit();
                    a.free(s.file);
                    for (s.meta_owned) |m| a.free(m);
                    a.free(s.meta_owned);
                    a.free(s.meta_pairs);
                },
            }
            a.destroy(self);
        }

        fn run(self: *Job) void {
            switch (self.payload) {
                .groups => |*g| {
                    shard.writeGroupsNamed(
                        self.allocator,
                        self.io,
                        self.dir,
                        .{ .nest = g.nest, .file = g.file, .pair_major = g.pair_major },
                        g.groups,
                        g.dec,
                        g.prov_pairs,
                    ) catch |e| {
                        self.err = e;
                    };
                },
                .shard => |*s| {
                    s.builder.flush(self.io, self.dir, s.file, s.meta_pairs) catch |e| {
                        self.err = e;
                    };
                },
            }
        }
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) AsyncWriter {
        return .{ .allocator = allocator, .io = io, .dir = dir };
    }

    pub fn wait(self: *AsyncWriter) !void {
        var first_err: ?anyerror = null;
        for (&self.lanes) |*lane| {
            lane.wait() catch |e| {
                if (first_err == null) first_err = e;
            };
        }
        if (first_err) |e| return e;
    }

    pub fn deinit(self: *AsyncWriter) void {
        self.wait() catch {};
    }

    /// Takes ownership of `all_banks` and `groups` on success; on error caller retains ownership.
    pub fn submitGroups(
        self: *AsyncWriter,
        all_banks: []Banks,
        groups: []shard.Group,
        naming: shard.Naming,
        dec: format.Decode,
        provenance: []const [2][]const u8,
    ) !void {
        try self.lanes[0].wait();
        const a = self.allocator;
        const nest = try a.dupe(u8, naming.nest);
        errdefer a.free(nest);
        const file = try a.dupe(u8, naming.file);
        errdefer a.free(file);
        const prov_pairs = try a.alloc([2][]const u8, provenance.len);
        errdefer a.free(prov_pairs);
        const prov_owned = try a.alloc([]u8, provenance.len * 2);
        errdefer a.free(prov_owned);
        var owned_n: usize = 0;
        errdefer for (prov_owned[0..owned_n]) |s| a.free(s);
        for (provenance, 0..) |p, i| {
            const k = try a.dupe(u8, p[0]);
            prov_owned[owned_n] = k;
            owned_n += 1;
            const v = try a.dupe(u8, p[1]);
            prov_owned[owned_n] = v;
            owned_n += 1;
            prov_pairs[i] = .{ k, v };
        }
        const job = try a.create(Job);
        errdefer a.destroy(job);
        job.* = .{
            .allocator = a,
            .io = self.io,
            .dir = self.dir,
            .payload = .{ .groups = .{
                .all_banks = all_banks,
                .groups = groups,
                .nest = nest,
                .file = file,
                .pair_major = naming.pair_major,
                .dec = dec,
                .prov_pairs = prov_pairs,
                .prov_owned = prov_owned,
            } },
        };
        self.lanes[0].thread = try std.Thread.spawn(.{}, Job.run, .{job});
        self.lanes[0].active = job;
    }

    /// Moves `builder.*` into the background writer with arbitrary safetensors metadata pairs
    /// (resetting `builder.*` to empty) on success; on error caller retains ownership of `builder.*`.
    pub fn submitShard(
        self: *AsyncWriter,
        builder: *pack.ShardBuilder,
        file_name: []const u8,
        metadata: []const [2][]const u8,
    ) !void {
        try self.lanes[1].wait();
        const a = self.allocator;
        const file = try a.dupe(u8, file_name);
        errdefer a.free(file);
        const meta_pairs = try a.alloc([2][]const u8, metadata.len);
        errdefer a.free(meta_pairs);
        const meta_owned = try a.alloc([]u8, metadata.len * 2);
        errdefer a.free(meta_owned);
        var owned_n: usize = 0;
        errdefer for (meta_owned[0..owned_n]) |s| a.free(s);
        for (metadata, 0..) |m, i| {
            const k = try a.dupe(u8, m[0]);
            meta_owned[owned_n] = k;
            owned_n += 1;
            const v = try a.dupe(u8, m[1]);
            meta_owned[owned_n] = v;
            owned_n += 1;
            meta_pairs[i] = .{ k, v };
        }
        const job = try a.create(Job);
        errdefer a.destroy(job);
        job.* = .{
            .allocator = a,
            .io = self.io,
            .dir = self.dir,
            .payload = .{ .shard = .{
                .builder = builder.*,
                .file = file,
                .meta_pairs = meta_pairs,
                .meta_owned = meta_owned,
            } },
        };
        self.lanes[1].thread = std.Thread.spawn(.{}, Job.run, .{job}) catch |e| {
            // Spawn failed: builder ownership remains with caller, do not double-free it.
            return e;
        };
        builder.* = pack.ShardBuilder.init(a);
        self.lanes[1].active = job;
    }

    /// Moves `builder.*` into the background writer (resetting `builder.*` to empty) on success.
    pub fn submitTrunk(
        self: *AsyncWriter,
        builder: *pack.ShardBuilder,
        file_name: []const u8,
        k_text: []const u8,
        version: []const u8,
    ) !void {
        return self.submitShard(builder, file_name, &.{
            .{ "format", "stq" },
            .{ "codebook", "spec1" },
            .{ "codebook_table", "spec1-w15" },
            .{ "k", k_text },
            .{ "encoder", version },
        });
    }
};

pub const HessianSource = struct {
    const Batch = *const fn (ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void;

    cpu_batch_gate_up: ?Batch = null,
    cpu_batch_down: ?Batch = null,
    cpu_down_pct: u8 = 0,

    /// Both batch callbacks are CPU-only and their capture lives through session teardown.
    cpu_background: bool = false,
    ctx: *anyopaque,
    gate_up: *const fn (ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64,
    down: *const fn (ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64,
    /// For the compensated target: X~'X~ into `h` and X~'X W into `cw` (`target.zig`); gate/up's `cw` is
    /// [hidden, 2 inter] (gate then up per row), down's is [inter, hidden] over activations through the expert's
    /// quantized gate/up.
    gate_up_target: ?*const fn (ctx: *anyopaque, expert: usize, h: []f32, cw: []f32) anyerror!u64 = null,
    down_target: ?*const fn (ctx: *anyopaque, expert: usize, gate_q: []const f32, up_q: []const f32, h: []f32, cw: []f32) anyerror!u64 = null,
    batch_gate_up: ?Batch = null,
    batch_down: ?Batch = null,

    fn cpuBatch(self: HessianSource, v: usize, down_unit: bool) ?Batch {
        if (self.cpu_background) {
            if (self.batch_gate_up == null or self.batch_down == null) return null;
            return if (down_unit) self.batch_down else self.batch_gate_up;
        }
        if (!down_unit) return self.cpu_batch_gate_up;
        // Non-target banks alternate. Round the cumulative CPU share to the nearest bank.
        const phase = ((v / 2 % 100) * self.cpu_down_pct + 50) % 100;
        return if (phase + self.cpu_down_pct >= 100) self.cpu_batch_down else null;
    }
};

pub const LayerStats = struct {
    gate_up_identity: usize = 0,
    down_identity: usize = 0,
    experts: usize = 0,
    stages: stages_mod.Stages = .{},
    factor_retries: usize = 0,
    factor_fallbacks: usize = 0,
    factor_gate_up_ns: u64 = 0,
    factor_down_ns: u64 = 0,
};

fn identityHessian(h: []f32, dim: usize) void {
    @memset(h, 0);
    for (0..dim) |i| h[i * dim + i] = 1;
}

fn hasNonFiniteDiag(h: []const f32, dim: usize) bool {
    for (0..dim) |i| {
        if (!std.math.isFinite(h[i * dim + i])) return true;
    }
    return false;
}

const Banks = struct {
    trellis: [3][]u16,
    suh: [3][]u16,
    svh: [3][]u16,

    fn init(allocator: std.mem.Allocator, geom: Geometry, cls: Class) !Banks {
        var self: Banks = undefined;
        var made: usize = 0;
        errdefer self.release(allocator, made);
        const experts = cls.ids.len;
        while (made < 3) : (made += 1) {
            const in = if (made == 2) geom.inter else geom.hidden;
            const out = if (made == 2) geom.hidden else geom.inter;
            const n = if (made == 2) cls.down.n else cls.gate_up.n;
            self.trellis[made] = try allocator.alloc(u16, experts * (in / 16) * (out / 16) * n);
            errdefer allocator.free(self.trellis[made]);
            self.suh[made] = try allocator.alloc(u16, experts * in);
            errdefer allocator.free(self.suh[made]);
            self.svh[made] = try allocator.alloc(u16, experts * out);
        }
        return self;
    }

    fn release(self: *Banks, allocator: std.mem.Allocator, count: usize) void {
        for (0..count) |p| {
            allocator.free(self.trellis[p]);
            allocator.free(self.suh[p]);
            allocator.free(self.svh[p]);
        }
    }

    fn deinit(self: *Banks, allocator: std.mem.Allocator) void {
        self.release(allocator, 3);
    }
};

/// One bank's worth of tensors in flight: gate and up of a group of experts (they share each expert's
/// input Hessian), or the group's down projections.
const Unit = struct {
    /// Source expert ids, a run of one group's.
    ids: []const u32,
    /// Where `ids` starts inside its group.
    at: usize,
    group: usize,
    rate: format.Rate,
    down: bool,
    cpu_batch: ?HessianSource.Batch = null,
    prev_cpu_v: ?usize = null,
};

const Slot = struct {
    allocator: std.mem.Allocator,
    weights: []f32,
    hessians: []f32,
    names: [][160]u8,
    signs: [][]f32,
    scales: []f32,
    jobs: []metal_search.TensorJob,
    /// Target mode only: each local expert's X~'X W and routed rows.
    cw: []f32 = &.{},
    rows: []u64 = &.{},
    unit: Unit = undefined,
    prepared: ?metal_search.Prepared = null,
    err: ?anyerror = null,
    thread: ?std.Thread = null,

    fn init(allocator: std.mem.Allocator, geom: Geometry, group: usize) !Slot {
        const most = 2 * group;
        const weights = try allocator.alloc(f32, most * geom.hidden * geom.inter);
        errdefer allocator.free(weights);
        const hessians = try allocator.alloc(f32, group * @max(geom.hidden * geom.hidden, geom.inter * geom.inter));
        errdefer allocator.free(hessians);
        const names = try allocator.alloc([160]u8, most);
        errdefer allocator.free(names);
        const signs = try allocator.alloc([]f32, most);
        errdefer allocator.free(signs);
        for (signs) |*sg| sg.* = &.{};
        const scales = try allocator.alloc(f32, most * @max(geom.hidden, geom.inter));
        errdefer allocator.free(scales);
        const jobs = try allocator.alloc(metal_search.TensorJob, most);
        return .{ .allocator = allocator, .weights = weights, .hessians = hessians, .names = names, .signs = signs, .scales = scales, .jobs = jobs };
    }

    fn initTarget(self: *Slot, geom: Geometry, group: usize) !void {
        self.cw = try self.allocator.alloc(f32, group * 2 * geom.hidden * geom.inter);
        self.rows = try self.allocator.alloc(u64, group);
    }

    fn release(self: *Slot) void {
        if (self.prepared) |*p| p.deinit();
        self.prepared = null;
        for (self.signs) |*sg| {
            self.allocator.free(sg.*);
            sg.* = &.{};
        }
    }

    fn deinit(self: *Slot) void {
        self.release();
        self.allocator.free(self.weights);
        self.allocator.free(self.hessians);
        self.allocator.free(self.names);
        self.allocator.free(self.signs);
        self.allocator.free(self.scales);
        self.allocator.free(self.jobs);
        self.allocator.free(self.cw);
        self.allocator.free(self.rows);
    }

    fn tensors(self: *const Slot) usize {
        return if (self.unit.down) self.unit.ids.len else 2 * self.unit.ids.len;
    }
};

const roles = [3]source.ProjRole{ .gate, .up, .down };

const Layer = struct {
    allocator: std.mem.Allocator,
    src: *const source.SafetensorsSource,
    layer: u32,
    mtp: bool,
    geom: Geometry,
    policy: Policy,
    prefix: []const u8,
    stats: *LayerStats,
    pool: *metal_search.Pool,
    /// Target mode: each expert's quantized gate and up as public F16 bits ([experts][2][hidden * inter]), filled as
    /// the gate/up banks finish; the down Hessians run through them.
    decoded: []u16 = &.{},
    decoded_ready: []std.atomic.Value(bool) = &.{},
    /// Target mode: the threads decoding finished gate/up banks into `decoded`, joined before a down Hessian needs one.
    decoding: ?*std.ArrayList(std.Thread) = null,
    /// Target mode: down Hessians computed early, while the GPU would wait on the gate/up banks' host work.
    early: ?*EarlyDown = null,
    /// Target mode: the workers the target solves spread over.
    target_pool: ?*metal_search.Pool = null,

    fn dims(self: *const Layer, down: bool) [2]usize {
        return if (down) .{ self.geom.inter, self.geom.hidden } else .{ self.geom.hidden, self.geom.inter };
    }

    /// The tensor at `t` of a slot: gate/up units interleave gate(e), up(e) so each pair shares one Hessian.
    fn role(slot: *const Slot, t: usize) source.ProjRole {
        return if (slot.unit.down) .down else roles[t % 2];
    }

    /// The tensor's position in its slot's run of experts.
    fn localOf(slot: *const Slot, t: usize) usize {
        return if (slot.unit.down) t else t / 2;
    }

    fn expertOf(slot: *const Slot, t: usize) usize {
        return slot.unit.ids[localOf(slot, t)];
    }

    fn hessians(self: *const Layer, slot: *Slot, hs: ?HessianSource, first: usize, end: usize) !void {
        if (!self.policy.target) if (hs) |src| {
            const batch_fn = slot.unit.cpu_batch orelse (if (slot.unit.down) src.batch_down else src.batch_gate_up);
            if (batch_fn) |bf| {
                const in = self.dims(slot.unit.down)[0];
                const n = end - first;
                const dest = slot.hessians[first * in * in .. end * in * in];
                const rows_buf = try self.allocator.alloc(u64, n);
                defer self.allocator.free(rows_buf);
                var lap = stages_mod.Lap.start(&self.stats.stages);
                try bf(src.ctx, slot.unit.ids[first..end], dest, rows_buf);
                lap.mark(.hessian);
                for (0..n) |b| {
                    const hb = dest[b * in * in ..][0 .. in * in];
                    if (rows_buf[b] == 0 or rows_buf[b] < self.policy.min_rows or hasNonFiniteDiag(hb, in)) {
                        identityHessian(hb, in);
                        _ = @atomicRmw(usize, if (slot.unit.down) &self.stats.down_identity else &self.stats.gate_up_identity, .Add, 1, .monotonic);
                    }
                }
                return;
            }
        };
        for (first..end) |b| try self.hessianOne(slot, b, hs);
    }

    fn hessianOne(self: *const Layer, slot: *Slot, b: usize, hs: ?HessianSource) !void {
        const in = self.dims(slot.unit.down)[0];
        const h = slot.hessians[b * in * in ..][0 .. in * in];
        var lap = stages_mod.Lap.start(&self.stats.stages);
        var rows: u64 = 0;
        if (self.policy.target) {
            rows = try self.targetTerms(slot, b, hs orelse return error.TargetNeedsCapture, h);
        } else if (hs) |src| rows = try (if (slot.unit.down) src.down else src.gate_up)(src.ctx, slot.unit.ids[b], h);
        lap.mark(.hessian);
        if (hs == null or rows == 0 or rows < self.policy.min_rows or hasNonFiniteDiag(h, in)) {
            identityHessian(h, in);
            if (self.policy.target) slot.rows[b] = 0;
            _ = @atomicRmw(usize, if (slot.unit.down) &self.stats.down_identity else &self.stats.gate_up_identity, .Add, 1, .monotonic);
        }
    }

    fn targetTerms(self: *const Layer, slot: *Slot, b: usize, src: HessianSource, h: []f32) !u64 {
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        const e = slot.unit.ids[b];
        const cw = slot.cw[b * 2 * hid * i ..][0 .. 2 * hid * i];
        const rows = if (!slot.unit.down)
            try (src.gate_up_target orelse return error.TargetNeedsCapture)(src.ctx, e, h, cw)
        else blk: {
            if (self.early) |ed| if (ed.take(e, h, cw[0 .. i * hid])) |r| break :blk r;
            break :blk try self.downTerms(e, h, cw[0 .. i * hid], src);
        };
        slot.rows[b] = rows;
        return rows;
    }

    /// The down projection's target terms of expert `e`, through its rounded gate/up.
    fn downTerms(self: *const Layer, e: usize, h: []f32, cw: []f32, src: HessianSource) !u64 {
        const hid = self.geom.hidden;
        const i = self.geom.inter;
        if (!self.decoded_ready[e].load(.acquire)) {
            for (self.decoding.?.items) |th| th.join();
            self.decoding.?.clearRetainingCapacity();
            if (!self.decoded_ready[e].load(.acquire)) return error.TargetGateUpNotRounded;
        }
        const q = try self.allocator.alloc(f32, 2 * hid * i);
        defer self.allocator.free(q);
        for (q, self.decoded[e * 2 * hid * i ..][0 .. 2 * hid * i]) |*o, bits| o.* = format.f16BitsToF32(bits);
        return (src.down_target orelse return error.TargetNeedsCapture)(src.ctx, e, q[0 .. hid * i], q[hid * i ..], h, cw);
    }

    /// Replaces a slot's weights with their compensated targets: each expert's factor, then its solves in column
    /// chunks across the pool; gate and up share one factor.
    const Compensator = struct {
        layer: *const Layer,
        slot: *Slot,
        factors: []?target_mod.Factor,
        alphas: []f64,
        /// Gate/up side by side per expert ([hidden, 2 inter]); unused for down.
        joined: [][]f32,
        failed: std.atomic.Value(bool) = .init(false),

        const chunks = 8;

        fn width(self: *const Compensator) usize {
            const ly = self.layer;
            return if (self.slot.unit.down) ly.geom.hidden else 2 * ly.geom.inter;
        }

        fn weightOf(self: *const Compensator, b: usize) []f32 {
            const ly = self.layer;
            const hid = ly.geom.hidden;
            const i = ly.geom.inter;
            return if (self.slot.unit.down) self.slot.weights[b * i * hid ..][0 .. i * hid] else self.joined[b];
        }

        fn factor(self: *Compensator, b: usize) void {
            self.factorOne(b) catch {
                self.failed.store(true, .monotonic);
            };
        }

        fn factorOne(self: *Compensator, b: usize) !void {
            const ly = self.layer;
            const slot = self.slot;
            const rows = slot.rows[b];
            const in = ly.dims(slot.unit.down)[0];
            self.alphas[b] = if (rows < ly.policy.min_rows) 0 else target_mod.alphaForRows(rows, in);
            if (self.alphas[b] == 0) return;
            self.factors[b] = try target_mod.factorInit(ly.allocator, slot.hessians[b * in * in ..][0 .. in * in], in);
            if (slot.unit.down) return;
            const hid = ly.geom.hidden;
            const i = ly.geom.inter;
            const both = try ly.allocator.alloc(f32, hid * 2 * i);
            const g = slot.weights[2 * b * hid * i ..][0 .. hid * i];
            const u = slot.weights[(2 * b + 1) * hid * i ..][0 .. hid * i];
            for (0..hid) |r| {
                @memcpy(both[r * 2 * i ..][0..i], g[r * i ..][0..i]);
                @memcpy(both[r * 2 * i + i ..][0..i], u[r * i ..][0..i]);
            }
            self.joined[b] = both;
        }

        fn solve(self: *Compensator, job: usize) void {
            const b = job / chunks;
            const f = self.factors[b] orelse return;
            const k = self.width();
            const c0 = k * (job % chunks) / chunks;
            const c1 = k * (job % chunks + 1) / chunks;
            const cw = self.slot.cw[b * 2 * self.layer.geom.hidden * self.layer.geom.inter ..][0 .. f.n * k];
            target_mod.factorApply(&f, self.layer.allocator, self.weightOf(b), cw, k, c0, c1, self.alphas[b]) catch {
                self.failed.store(true, .monotonic);
            };
        }

        fn finish(self: *Compensator) void {
            const ly = self.layer;
            const hid = ly.geom.hidden;
            const i = ly.geom.inter;
            for (self.factors, 0..) |*f, b| {
                if (f.*) |*fac| fac.deinit(ly.allocator);
                f.* = null;
                if (self.slot.unit.down or self.joined[b].len == 0) continue;
                const both = self.joined[b];
                const g = self.slot.weights[2 * b * hid * i ..][0 .. hid * i];
                const u = self.slot.weights[(2 * b + 1) * hid * i ..][0 .. hid * i];
                for (0..hid) |r| {
                    @memcpy(g[r * i ..][0..i], both[r * 2 * i ..][0..i]);
                    @memcpy(u[r * i ..][0..i], both[r * 2 * i + i ..][0..i]);
                }
                ly.allocator.free(both);
                self.joined[b] = &.{};
            }
        }

        fn run(ly: *const Layer, slot: *Slot) !void {
            const n = slot.unit.ids.len;
            const factors = try ly.allocator.alloc(?target_mod.Factor, n);
            defer ly.allocator.free(factors);
            @memset(factors, null);
            const alphas = try ly.allocator.alloc(f64, n);
            defer ly.allocator.free(alphas);
            const joined = try ly.allocator.alloc([]f32, n);
            defer ly.allocator.free(joined);
            @memset(joined, &.{});
            var c = Compensator{ .layer = ly, .slot = slot, .factors = factors, .alphas = alphas, .joined = joined };
            defer c.finish();
            const pool = ly.target_pool orelse ly.pool;
            pool.run(n, &c, factor);
            if (c.failed.load(.monotonic)) return error.TargetSolveFailed;
            pool.run(n * chunks, &c, solve);
            if (c.failed.load(.monotonic)) return error.TargetSolveFailed;
        }
    };

    const Scaler = struct {
        layer: *const Layer,
        slot: *Slot,
        f: *const fisher_mod.LayerFisher,

        fn run(self: *Scaler, t: usize) void {
            const d = self.layer.dims(self.slot.unit.down);
            const sc = self.slot.scales[t * d[1] ..][0..d[1]];
            var cfg = self.layer.policy.fisher_config;
            if (self.f.local_gate_up) cfg.down_only = false;
            const r = role(self.slot, t);
            if (!cfg.applies(r)) return;
            fisher_mod.scalesWithConfig(self.slot.weights[t * d[0] * d[1] ..][0 .. d[0] * d[1]], d[0], d[1], self.f.row(r, expertOf(self.slot, t)), sc, cfg);
            self.slot.jobs[t].out_scales = sc;
        }
    };

    const Reader = struct {
        layer: *const Layer,
        slot: *Slot,
        failed: std.atomic.Value(bool) = .init(false),

        fn read(self: *Reader, t: usize) void {
            self.readOne(t) catch {
                self.failed.store(true, .monotonic);
            };
        }

        fn readOne(self: *Reader, t: usize) !void {
            const ly = self.layer;
            const slot = self.slot;
            const d = ly.dims(slot.unit.down);
            const in = d[0];
            const out = d[1];
            const r = role(slot, t);
            const e = expertOf(slot, t);
            const weight = slot.weights[t * in * out ..][0 .. in * out];
            try ly.src.readExpertPublic(ly.allocator, ly.policy.arch, ly.layer, ly.mtp, r, e, in, out, weight);
            const name = if (ly.policy.naming) |nm|
                try std.fmt.bufPrint(&slot.names[t], "{s}.mlp.switch_mlp.{s}.e{d}", .{ nm.nest, r.suffix(), e })
            else
                try std.fmt.bufPrint(&slot.names[t], "{s}.layers.{d}.mlp.switch_mlp.{s}.e{d}", .{ ly.prefix, ly.layer, r.suffix(), e });
            slot.signs[t] = try quantize.signs(ly.allocator, ly.policy.seed, name, in + out);
            const local = localOf(slot, t);
            slot.jobs[t] = .{ .w = weight, .h = slot.hessians[local * in * in ..][0 .. in * in], .sign_in = slot.signs[t][0..in], .sign_out = slot.signs[t][in..] };
        }
    };

    /// The slot's host work, on a thread of its own, in two stages that each follow the bank before's same stage:
    /// read, target and output scales, then regularize, rotate and factor. In target mode the first stage has a
    /// pool of its own, so a bank's target solves overlap the bank before's factors.
    fn prep(self: *const Layer, slot: *Slot, chain: *const Chain, v: usize, background: ?HessianSource) void {
        const layer_scope = stages_mod.LayerScope.enter(if (self.mtp) -1 else @intCast(self.layer));
        defer layer_scope.exit();
        // Foreground banks never signal this chain. Only CPU Grams share its worker budget.
        if (background) |src| {
            if (slot.unit.prev_cpu_v) |prev| chain.hessians_done[prev].wait();
            self.hessians(slot, src, 0, slot.unit.ids.len) catch |e| {
                slot.err = e;
            };
            chain.hessians_done[v].signal();
        }
        if (v > 0) (if (self.target_pool != null) &chain.targeted[v - 1] else &chain.prepared[v - 1]).wait();
        if (slot.err == null) self.prepTarget(slot) catch |e| {
            slot.err = e;
        };
        chain.targeted[v].signal();
        if (v > 0) chain.prepared[v - 1].wait();
        if (slot.err == null) self.prepFactor(slot) catch |e| {
            slot.err = e;
        };
        chain.prepared[v].signal();
    }

    fn prepTarget(self: *const Layer, slot: *Slot) !void {
        const pool = self.target_pool orelse self.pool;
        var lap = stages_mod.Lap.start(&self.stats.stages);
        var reader = Reader{ .layer = self, .slot = slot };
        pool.run(slot.tensors(), &reader, Reader.read);
        if (reader.failed.load(.monotonic)) return error.SourceReadFailed;
        lap.mark(.read);
        if (self.policy.target) {
            try Compensator.run(self, slot);
            lap.mark(.target);
        }
        if (self.policy.fisher) |f| {
            var scaler = Scaler{ .layer = self, .slot = slot, .f = f };
            pool.run(slot.tensors(), &scaler, Scaler.run);
            lap.mark(.prep);
        }
    }

    fn prepFactor(self: *const Layer, slot: *Slot) !void {
        const d = self.dims(slot.unit.down);
        var lap = stages_mod.Lap.start(&self.stats.stages);
        slot.prepared = try metal_search.prepareBatch(self.allocator, self.pool, slot.jobs[0..slot.tensors()], d[0], d[1], self.policy.mode, self.policy.factor_precision);
        lap.mark(.prep);
    }
};

/// Per bank, when each stage of its host work is done.
const Chain = struct {
    hessians_done: []pool_mod.Event,
    targeted: []pool_mod.Event,
    prepared: []pool_mod.Event,
};

/// Target mode: a finished gate/up bank's public reconstructions, for the down Hessians, decoded from the layer's
/// banks on a thread of its own.
fn decodeUnit(ly: *const Layer, banks: *const Banks, unit: Unit) void {
    const hid = ly.geom.hidden;
    const i = ly.geom.inter;
    const tiles = (hid / 16) * (i / 16) * unit.rate.n;
    for (unit.ids, 0..) |e, local| {
        const at = unit.at + local;
        for (0..2) |side| {
            format.reconstructPublic(ly.allocator, banks.trellis[side][at * tiles ..][0..tiles], banks.suh[side][at * hid ..][0..hid], banks.svh[side][at * i ..][0..i], hid, i, unit.rate, ly.policy.dec, ly.decoded[(e * 2 + side) * hid * i ..][0 .. hid * i]) catch return;
        }
        ly.decoded_ready[e].store(true, .release);
    }
}

/// Down Hessians and target terms computed ahead of their banks, in down-bank order, each as soon as its expert's
/// gate/up is decoded. The main thread fills them while it waits on a gate/up bank's host work.
const EarlyDown = struct {
    allocator: std.mem.Allocator,
    order: []const u32,
    next: usize = 0,
    h: []f32,
    cw: []f32,
    rows: []u64,
    ready: []bool,
    in: usize,
    out: usize,

    fn init(allocator: std.mem.Allocator, order: []const u32, geom: Geometry) !EarlyDown {
        const i = geom.inter;
        const hid = geom.hidden;
        const h = try allocator.alloc(f32, geom.experts * i * i);
        errdefer allocator.free(h);
        const cw = try allocator.alloc(f32, geom.experts * i * hid);
        errdefer allocator.free(cw);
        const rows = try allocator.alloc(u64, geom.experts);
        errdefer allocator.free(rows);
        const ready = try allocator.alloc(bool, geom.experts);
        @memset(ready, false);
        return .{ .allocator = allocator, .order = order, .h = h, .cw = cw, .rows = rows, .ready = ready, .in = i, .out = hid };
    }

    fn deinit(self: *EarlyDown) void {
        self.allocator.free(self.h);
        self.allocator.free(self.cw);
        self.allocator.free(self.rows);
        self.allocator.free(self.ready);
    }

    /// Computes the next expert's terms when its gate/up is decoded; false when it is not yet, or none are left.
    fn one(self: *EarlyDown, ly: *const Layer, src: HessianSource) !bool {
        if (self.next >= self.order.len) return false;
        const e = self.order[self.next];
        if (!ly.decoded_ready[e].load(.acquire)) return false;
        const n = self.in;
        var lap = stages_mod.Lap.start(&ly.stats.stages);
        self.rows[e] = try ly.downTerms(e, self.h[e * n * n ..][0 .. n * n], self.cw[e * n * self.out ..][0 .. n * self.out], src);
        lap.mark(.hessian);
        self.ready[e] = true;
        self.next += 1;
        return true;
    }

    fn take(self: *EarlyDown, e: usize, h: []f32, cw: []f32) ?u64 {
        if (!self.ready[e]) return null;
        const n = self.in;
        @memcpy(h, self.h[e * n * n ..][0 .. n * n]);
        @memcpy(cw, self.cw[e * n * self.out ..][0 .. n * self.out]);
        return self.rows[e];
    }
};

/// Start CPU prep immediately, or spread foreground Hessians over LDLQ steps first.
const Ahead = struct {
    ly: *const Layer,
    slot: *Slot,
    hs: ?HessianSource,
    chain: *const Chain,
    v: usize,
    next: usize = 0,

    fn step(raw: *anyopaque) anyerror!bool {
        const self: *Ahead = @ptrCast(@alignCast(raw));
        const background = if (self.slot.unit.cpu_batch != null) self.hs else null;
        if (background != null) self.next = self.slot.unit.ids.len;
        if (self.next < self.slot.unit.ids.len) {
            const has_batch = !self.ly.policy.target and if (self.hs) |src|
                (if (self.slot.unit.down) src.batch_down != null else src.batch_gate_up != null)
            else
                false;
            if (has_batch) {
                // A batch hook can block on a secondary Metal queue. Spread one
                // bank across at most the eight search steps of an LDLQ chunk.
                const n = self.slot.unit.ids.len;
                const width = if (self.ly.policy.double_buffer) (n + 7) / 8 else n;
                const end = @min(n, self.next + width);
                try self.ly.hessians(self.slot, self.hs, self.next, end);
                self.next = end;
            } else {
                try self.ly.hessianOne(self.slot, self.next, self.hs);
                self.next += 1;
            }
        }
        if (self.next < self.slot.unit.ids.len) return true;
        if (self.slot.thread == null) self.slot.thread = try std.Thread.spawn(.{}, Layer.prep, .{ self.ly, self.slot, self.chain, self.v, background });
        return false;
    }
};

/// Heap-pinned conversion session for one MoE layer so its leading slots (`0..active_slots-1`) can be
/// pre-warmed incrementally on the main thread during the previous layer's trailing GPU work (via
/// `metal_search.Side` calling `primeOne()`), then completed with zero Unit-0 cold-start wait in `finish()`.
pub const LayerSession = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    layer: u32,
    geom: Geometry,
    policy: Policy,
    hessians: ?HessianSource,
    all_ids: []u32 = &.{},
    uniform: [1]Class = undefined,
    classes: []const Class = &.{},
    all_banks: []Banks = &.{},
    banks_made: usize = 0,
    all_banks_owned: bool = true,
    units: std.ArrayList(Unit) = .empty,
    decoded: []u16 = &.{},
    decoded_ready: []std.atomic.Value(bool) = &.{},
    decoding: std.ArrayList(std.Thread) = .empty,
    stats: LayerStats = .{},
    down_order: []u32 = &.{},
    early: ?EarlyDown = null,
    prep_pool: ?*metal_search.Pool = null,
    feed_pool: ?*metal_search.Pool = null,
    target_pool: ?*metal_search.Pool = null,
    ly: Layer = undefined,
    events: []pool_mod.Event = &.{},
    chain: Chain = .{ .hessians_done = &.{}, .targeted = &.{}, .prepared = &.{} },
    active_slots: usize = 0,
    slots_buf: [4]Slot = undefined,
    slots_made: usize = 0,
    results: []quantize.Quantized = &.{},
    primed: usize = 0,
    prime_target: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        dir: std.Io.Dir,
        src: *const source.SafetensorsSource,
        layer: u32,
        mtp: bool,
        geom: Geometry,
        policy: Policy,
        hessians: ?HessianSource,
    ) !*LayerSession {
        if (geom.experts == 0 or geom.hidden % 128 != 0 or geom.inter % 128 != 0) return error.GeometryUnsupported;
        const self = try allocator.create(LayerSession);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .dir = dir,
            .layer = layer,
            .geom = geom,
            .policy = policy,
            .hessians = hessians,
            .stats = .{ .experts = geom.experts },
        };
        errdefer self.deinit();

        self.all_ids = try allocator.alloc(u32, geom.experts);
        for (self.all_ids, 0..) |*v, e| v.* = @intCast(e);
        self.uniform = [_]Class{.{ .gate_up = policy.rate, .down = policy.rate, .ids = self.all_ids }};
        self.classes = policy.classes orelse &self.uniform;
        if (policy.dec.window == .w18 or policy.dec.window == .w16_18) {
            for (self.classes) |c| {
                if (!encode.pairSearchable(policy.dec, c.gate_up) or !encode.pairSearchable(policy.dec, c.down)) return error.RateUnsupported;
            }
        }

        const seen = try allocator.alloc(bool, geom.experts);
        defer allocator.free(seen);
        @memset(seen, false);
        var covered: usize = 0;
        for (self.classes) |c| for (c.ids) |e| {
            if (e >= geom.experts or seen[e]) return error.RateGroupsInvalid;
            seen[e] = true;
            covered += 1;
        };
        if (covered != geom.experts) return error.RateGroupsInvalid;

        self.all_banks = try allocator.alloc(Banks, self.classes.len);
        while (self.banks_made < self.classes.len) : (self.banks_made += 1) {
            self.all_banks[self.banks_made] = try Banks.init(allocator, geom, self.classes[self.banks_made]);
        }

        const group = @max(1, @min(policy.batch, geom.experts));
        // The target's down Hessians run through the experts' rounded gate/up, so in target mode every gate/up bank
        // comes first; the down banks' Hessians, computed two banks ahead, then always find theirs rounded.
        const passes: []const ?bool = if (policy.target) &.{ false, true } else &.{null};
        for (passes) |pass| for (self.classes, 0..) |c, g| {
            var first: usize = 0;
            while (first < c.ids.len) : (first += group) {
                const ids = c.ids[first..@min(first + group, c.ids.len)];
                if (pass != true) try self.units.append(allocator, .{ .ids = ids, .at = first, .group = g, .rate = c.gate_up, .down = false });
                if (pass != false) try self.units.append(allocator, .{ .ids = ids, .at = first, .group = g, .rate = c.down, .down = true });
            }
        };
        if (policy.target and self.units.items.len < 6) return error.TargetNeedsThreeBanks;

        self.decoded = try allocator.alloc(u16, if (policy.target) geom.experts * 2 * geom.hidden * geom.inter else 0);
        self.decoded_ready = try allocator.alloc(std.atomic.Value(bool), if (policy.target) geom.experts else 0);
        @memset(self.decoded_ready, .init(false));

        self.down_order = try allocator.alloc(u32, if (policy.target) geom.experts else 0);
        if (policy.target and hessians != null) {
            var at: usize = 0;
            for (self.units.items) |unit| if (unit.down) for (unit.ids) |e| {
                self.down_order[at] = e;
                at += 1;
            };
            self.early = try EarlyDown.init(allocator, self.down_order[0..at], geom);
        }

        // The caller participates. Bound the factor pool by the largest bank and
        // leave cores for simultaneous feed and compensated target work.
        const workers = workerThreads();
        const prep_workers = if (policy.target) workers / 2 else @min(workers, 2 * group - 1);
        self.prep_pool = try metal_search.Pool.init(allocator, prep_workers);
        self.feed_pool = try metal_search.Pool.init(allocator, workers);
        if (policy.target) self.target_pool = try metal_search.Pool.init(allocator, workers);

        self.ly = .{
            .allocator = allocator,
            .src = src,
            .layer = layer,
            .mtp = mtp,
            .geom = geom,
            .policy = policy,
            .prefix = if (mtp) shard.mtp_prefix else shard.trunk_prefix,
            .stats = &self.stats,
            .pool = self.prep_pool.?,
            .decoded = self.decoded,
            .decoded_ready = self.decoded_ready,
            .decoding = &self.decoding,
            .target_pool = self.target_pool,
            .early = if (self.early) |*ed| ed else null,
        };

        if (!policy.target) if (hessians) |hs| {
            var prev: ?usize = null;
            for (self.units.items, 0..) |*unit, v| {
                unit.cpu_batch = hs.cpuBatch(v, unit.down) orelse continue;
                unit.prev_cpu_v = prev;
                prev = v;
            }
        };
        const n_units = self.units.items.len;
        self.events = try allocator.alloc(pool_mod.Event, 3 * n_units);
        @memset(self.events, .{});
        self.chain = .{
            .hessians_done = self.events[0..n_units],
            .targeted = self.events[n_units..][0..n_units],
            .prepared = self.events[2 * n_units ..],
        };

        // Host work runs three banks ahead in double-buffer mode (two ahead in target/single-buffer mode).
        self.active_slots = if (policy.double_buffer and !policy.target) 4 else 3;
        while (self.slots_made < self.active_slots) {
            self.slots_buf[self.slots_made] = try Slot.init(allocator, geom, group);
            self.slots_made += 1;
            if (policy.target) try self.slots_buf[self.slots_made - 1].initTarget(geom, group);
        }
        self.results = try allocator.alloc(quantize.Quantized, 4 * group);
        self.prime_target = @min(self.active_slots - 1, n_units);
        return self;
    }

    pub fn deinit(self: *LayerSession) void {
        const a = self.allocator;
        // Join all worker threads BEFORE freeing `slots`, `chain`, `ly`, `prep_pool`, or `all_banks`.
        for (self.slots_buf[0..self.slots_made]) |*sl| if (sl.thread) |th| {
            th.join();
            sl.thread = null;
        };
        for (self.decoding.items) |th| th.join();
        self.decoding.deinit(a);
        if (self.results.len > 0) a.free(self.results);
        for (self.slots_buf[0..self.slots_made]) |*sl| sl.deinit();
        if (self.events.len > 0) a.free(self.events);
        if (self.target_pool) |tp| tp.deinit();
        if (self.feed_pool) |fp| fp.deinit();
        if (self.prep_pool) |pp| pp.deinit();
        if (self.early) |*ed| ed.deinit();
        if (self.down_order.len > 0) a.free(self.down_order);
        if (self.decoded_ready.len > 0) a.free(self.decoded_ready);
        if (self.decoded.len > 0) a.free(self.decoded);
        self.units.deinit(a);
        if (self.all_banks_owned and self.all_banks.len > 0) {
            for (self.all_banks[0..self.banks_made]) |*b| b.deinit(a);
            a.free(self.all_banks);
        }
        if (self.all_ids.len > 0) a.free(self.all_ids);
        a.destroy(self);
    }

    /// Prime a leading slot. Only foreground sources need Hessians before spawning.
    /// Returns `true` if more preamble slots remain, `false` once all leading slots are kicked off.
    pub fn primeOne(self: *LayerSession) !bool {
        if (self.primed >= self.prime_target) return false;
        const layer_scope = stages_mod.LayerScope.enter(if (self.ly.mtp) -1 else @intCast(self.layer));
        defer layer_scope.exit();
        const k = self.primed;
        self.slots_buf[k].unit = self.units.items[k];
        const background = if (self.units.items[k].cpu_batch != null) self.hessians else null;
        if (background == null) try self.ly.hessians(&self.slots_buf[k], self.hessians, 0, self.units.items[k].ids.len);
        self.slots_buf[k].thread = try std.Thread.spawn(.{}, Layer.prep, .{ &self.ly, &self.slots_buf[k], &self.chain, k, background });
        self.primed += 1;
        return self.primed < self.prime_target;
    }

    fn primeLeading(self: *LayerSession, pipeline: bool) !void {
        // At cold start the first foreground bank can overlap the leading CPU Gram.
        // Once a foreground bank is in flight, leave further Metal work to search callbacks.
        var foreground = false;
        for (self.units.items[0..self.primed]) |unit| foreground = foreground or unit.cpu_batch == null;
        while (self.primed < self.prime_target) {
            if (self.units.items[self.primed].cpu_batch == null) {
                if (pipeline and foreground) break;
                foreground = true;
            }
            _ = try self.primeOne();
        }
    }

    const Lookahead = struct {
        session: *LayerSession,
        queued: usize,
        limit: usize,
        ahead: ?Ahead = null,

        fn step(raw: *anyopaque) anyerror!bool {
            const self: *Lookahead = @ptrCast(@alignCast(raw));
            if (self.queued == self.limit) return false;
            const ses = self.session;
            if (self.ahead == null) {
                const slot = &ses.slots_buf[self.queued % ses.active_slots];
                slot.unit = ses.units.items[self.queued];
                self.ahead = .{ .ly = &ses.ly, .slot = slot, .hs = ses.hessians, .chain = &ses.chain, .v = self.queued };
            }
            if (try Ahead.step(&self.ahead.?)) return true;
            self.ahead = null;
            self.queued += 1;
            return self.queued < self.limit;
        }
    };

    const Flight = struct {
        batch: *metal_search.Batch,
        slot: *Slot,
        results: []quantize.Quantized,

        fn deinit(self: Flight) void {
            metal_search.deinitBatch(self.batch);
            for (self.results) |*q| q.deinit(self.slot.allocator);
        }
    };

    const Pack = struct {
        slot: *const Slot,
        banks: *const Banks,
        results: []const quantize.Quantized,
        tiles: usize,
        in: usize,
        out: usize,

        fn copy(self: *const Pack, t: usize) void {
            // Each tensor owns a unique (projection, group-local expert) pair.
            const p: usize = switch (Layer.role(self.slot, t)) {
                .gate => 0,
                .up => 1,
                .down => 2,
            };
            const e = self.slot.unit.at + Layer.localOf(self.slot, t);
            const q = self.results[t];
            @memcpy(self.banks.trellis[p][e * self.tiles ..][0..self.tiles], q.packed_out);
            @memcpy(self.banks.suh[p][e * self.in ..][0..self.in], q.suh);
            @memcpy(self.banks.svh[p][e * self.out ..][0..self.out], q.svh);
        }
    };

    fn collect(self: *LayerSession, flight: Flight) !void {
        const cur = flight.slot;
        metal_search.runBatch(flight.batch, null, null) catch |err| {
            flight.deinit();
            return err;
        };
        var pack_lap = stages_mod.Lap.start(&self.stats.stages);
        defer pack_lap.mark(.pack);
        defer cur.release();
        defer flight.deinit();
        const unit = cur.unit;
        const d = self.ly.dims(unit.down);
        const a = self.allocator;
        const factored = cur.prepared.?.factor_stats;
        self.stats.factor_retries += factored.retries;
        self.stats.factor_fallbacks += factored.fallbacks;
        if (unit.down) self.stats.factor_down_ns += factored.ns else self.stats.factor_gate_up_ns += factored.ns;
        const in = d[0];
        const out = d[1];
        const tiles = (in / 16) * (out / 16) * unit.rate.n;
        const banks = &self.all_banks[unit.group];
        // Batch.run waits for deferred feed work, and only this thread dispatches
        // the feed pool. Join every copy before decode, result cleanup or slot reuse.
        const copy_job = Pack{ .slot = cur, .banks = banks, .results = flight.results, .tiles = tiles, .in = in, .out = out };
        self.feed_pool.?.run(flight.results.len, &copy_job, Pack.copy);
        if (self.policy.target and !unit.down) {
            try startDecode(&self.decoding, a, std.Thread.spawn, decodeUnit, .{ &self.ly, banks, unit });
        }
    }

    /// Fill cold slots during searches. A carried bank must retire before its
    /// slot can be reused for lookahead, even across a rate or projection change.
    pub fn finish(self: *LayerSession, trailing_side: ?metal_search.Side) !LayerStats {
        const layer_scope = stages_mod.LayerScope.enter(if (self.ly.mtp) -1 else @intCast(self.layer));
        defer layer_scope.exit();
        const pipeline = self.policy.double_buffer and !self.policy.target;
        try self.primeLeading(pipeline);
        const a = self.allocator;
        const slots = self.slots_buf[0..self.active_slots];
        const n_units = self.units.items.len;
        var previous: ?Flight = null;
        defer if (previous) |flight| flight.deinit();
        var queued = self.primed;

        for (self.units.items, 0..) |unit, u| {
            const cur = &slots[u % slots.len];
            if (self.early) |*ed| while (!self.chain.prepared[u].isSet()) {
                if (!try ed.one(&self.ly, self.hessians.?)) break;
            };
            var wait_lap = stages_mod.Lap.start(&self.stats.stages);
            cur.thread.?.join();
            cur.thread = null;
            wait_lap.mark(.wait);
            if (cur.err) |e| return e;

            const base = (u % 2) * (self.results.len / 2);
            const results = self.results[base..][0..cur.tensors()];
            const batch = try metal_search.startBatch(a, self.feed_pool, &cur.prepared.?, unit.rate, self.policy.dec.effectiveForRate(unit.rate), self.policy.pin_pass, &self.stats.stages, results, if (previous) |prev| prev.batch else null);
            const current = Flight{ .slot = cur, .batch = batch, .results = results };
            const prior = previous;
            previous = current;
            if (prior) |flight| try self.collect(flight);

            var look = Lookahead{ .session = self, .queued = queued, .limit = @min(n_units, u + slots.len) };
            // A CPU lookahead just starts a thread. Launch it as soon as the slot retires.
            while (look.queued < look.limit and self.units.items[look.queued].cpu_batch != null) _ = try Lookahead.step(&look);
            const side = if (look.queued < look.limit) metal_search.Side{ .ctx = &look, .step = Lookahead.step } else trailing_side;
            const next = if (pipeline and u + 1 < n_units) &self.chain.prepared[u + 1] else null;
            try metal_search.runBatch(batch, side, next);
            while (try Lookahead.step(&look)) {}
            queued = look.queued;
            if (next == null) {
                previous = null;
                try self.collect(current);
            }
        }
        if (self.policy.classes == null and self.policy.naming == null) {
            var quant_buf: [shard.max_quant_json_len]u8 = undefined;
            _ = try shard.writeLayer(a, self.io, self.dir, self.ly.prefix, self.layer, .{
                .gate = bank(self.geom, self.all_banks[0], 0, self.geom.experts),
                .up = bank(self.geom, self.all_banks[0], 1, self.geom.experts),
                .down = bank(self.geom, self.all_banks[0], 2, self.geom.experts),
                .rate = self.policy.rate,
                .dec = self.policy.dec,
                .provenance = self.policy.provenance,
            }, &quant_buf);
            return self.stats;
        }
        var groups_owned = true;
        const groups = try a.alloc(shard.Group, self.classes.len);
        defer if (groups_owned) a.free(groups);
        for (groups, self.classes, self.all_banks) |*g, c, b| g.* = .{
            .banks = .{ bank(self.geom, b, 0, c.ids.len), bank(self.geom, b, 1, c.ids.len), bank(self.geom, b, 2, c.ids.len) },
            .rates = .{ c.gate_up, c.gate_up, c.down },
        };
        if (self.policy.naming) |nm| {
            if (self.policy.double_buffer) {
                if (self.policy.async_writer) |aw| {
                    // Ensure target decode threads (if any) have finished reading `all_banks` before transfer.
                    for (self.decoding.items) |th| th.join();
                    self.decoding.clearRetainingCapacity();
                    try aw.submitGroups(self.all_banks, groups, nm, self.policy.dec, self.policy.provenance);
                    self.all_banks_owned = false;
                    groups_owned = false;
                    return self.stats;
                }
            }
            try shard.writeGroupsNamed(a, self.io, self.dir, nm, groups, self.policy.dec, self.policy.provenance);
        } else try shard.writeGroups(a, self.io, self.dir, self.ly.prefix, self.layer, groups, self.policy.dec, self.policy.provenance);
        return self.stats;
    }
};

pub fn convertLayer(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    src: *const source.SafetensorsSource,
    layer: u32,
    mtp: bool,
    geom: Geometry,
    policy: Policy,
    hessians: ?HessianSource,
) !LayerStats {
    const sess = try LayerSession.init(allocator, io, dir, src, layer, mtp, geom, policy, hessians);
    defer sess.deinit();
    return sess.finish(null);
}

pub const convertQwenLayer = convertLayer;

fn workerThreads() usize {
    const cpus = pool_mod.cpuCount();
    return cpus - 1;
}

fn bank(geom: Geometry, banks: Banks, p: usize, experts: usize) shard.Bank {
    const in = if (p == 2) geom.inter else geom.hidden;
    const out = if (p == 2) geom.hidden else geom.inter;
    return .{ .experts = experts, .in_features = in, .out_features = out, .trellis = banks.trellis[p], .suh = banks.suh[p], .svh = banks.svh[p] };
}

pub const tiny = struct {
    pub const experts = 3;
    pub const hidden = 128;
    pub const inter = 128;

    pub fn writeSource(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, prng: *std.Random.DefaultPrng, layer_prefix: []const u8) !void {
        return writeSourceDims(allocator, io, dir, prng, layer_prefix, experts, hidden, inter);
    }

    pub fn writeSourceDims(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, prng: *std.Random.DefaultPrng, layer_prefix: []const u8, n_experts: usize, n_hidden: usize, n_inter: usize) !void {
        const r = prng.random();
        const gu = try allocator.alloc(u16, n_experts * 2 * n_inter * n_hidden);
        defer allocator.free(gu);
        const dn = try allocator.alloc(u16, n_experts * n_hidden * n_inter);
        defer allocator.free(dn);
        if (gu.len >= 262_144) {
            const fillBf16 = struct {
                fn run(slice: []u16, seed: u64) void {
                    var p = std.Random.DefaultPrng.init(seed);
                    const rr = p.random();
                    for (slice) |*v| v.* = @truncate(@as(u32, @bitCast(rr.floatNorm(f32) * 0.05)) >> 16);
                }
                fn parallel(buf: []u16, base_seed: u64) void {
                    const n_chunks: usize = 8;
                    const chunk = (buf.len + n_chunks - 1) / n_chunks;
                    var threads: [n_chunks - 1]std.Thread = undefined;
                    var spawned: usize = 0;
                    for (0..n_chunks - 1) |tid| {
                        const lo = tid * chunk;
                        const hi = @min(lo + chunk, buf.len);
                        if (lo >= hi) continue;
                        threads[spawned] = std.Thread.spawn(.{}, run, .{ buf[lo..hi], base_seed +% tid }) catch {
                            run(buf[lo..hi], base_seed +% tid);
                            continue;
                        };
                        spawned += 1;
                    }
                    const last_lo = (n_chunks - 1) * chunk;
                    if (last_lo < buf.len) run(buf[last_lo..], base_seed +% (n_chunks - 1));
                    for (threads[0..spawned]) |th| th.join();
                }
            };
            fillBf16.parallel(gu, r.int(u64));
            fillBf16.parallel(dn, r.int(u64));
        } else {
            for (gu) |*v| v.* = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * 0.05)) >> 16);
            for (dn) |*v| v.* = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * 0.05)) >> 16);
        }
        const gu_bytes = std.mem.sliceAsBytes(gu);
        const dn_bytes = std.mem.sliceAsBytes(dn);
        const header = try std.fmt.allocPrint(
            allocator,
            "{{\"{s}.0.mlp.experts.gate_up_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}.0.mlp.experts.down_proj\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
            .{ layer_prefix, n_experts, 2 * n_inter, n_hidden, gu_bytes.len, layer_prefix, n_experts, n_hidden, n_inter, gu_bytes.len, gu_bytes.len + dn_bytes.len },
        );
        defer allocator.free(header);
        var file = std.ArrayList(u8).empty;
        defer file.deinit(allocator);
        var padded = std.ArrayList(u8).empty;
        defer padded.deinit(allocator);
        try padded.appendSlice(allocator, header);
        while (padded.items.len % 8 != 0) try padded.append(allocator, ' ');
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, padded.items.len, .little);
        try file.appendSlice(allocator, &len);
        try file.appendSlice(allocator, padded.items);
        try file.appendSlice(allocator, gu_bytes);
        try file.appendSlice(allocator, dn_bytes);
        try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file.items });
    }
};

const FixedHessians = struct {
    rows: u64,
    scale: f32,

    fn fill(self: *FixedHessians, out: []f32) u64 {
        const dim = std.math.sqrt(out.len);
        @memset(out, 0);
        for (0..dim) |i| out[i * dim + i] = self.scale;
        return self.rows;
    }

    fn gateUp(ctx: *anyopaque, expert: usize, out: []f32) anyerror!u64 {
        const self: *FixedHessians = @ptrCast(@alignCast(ctx));
        return if (expert == 1) 0 else self.fill(out);
    }

    fn down(ctx: *anyopaque, _: usize, out: []f32) anyerror!u64 {
        const self: *FixedHessians = @ptrCast(@alignCast(ctx));
        return self.fill(out);
    }

    fn source(self: *FixedHessians) HessianSource {
        return .{ .ctx = self, .gate_up = gateUp, .down = down };
    }
};

test "convert: a tiny layer converts to a shard that decodes near its source, and a starved expert falls back to identity" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(77);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    const rate = format.Rate{ .n = 48 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var fixed = FixedHessians{ .rows = 500, .scale = 40 };
    const stats = try convertQwenLayer(
        t.allocator,
        io,
        out_dir.dir,
        &src,
        0,
        false,
        .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter },
        .{ .rate = rate, .dec = dec },
        fixed.source(),
    );
    try t.expectEqual(@as(usize, 1), stats.gate_up_identity);
    try t.expectEqual(@as(usize, 0), stats.down_identity);
    for ([_]stages_mod.Stage{ .read, .hessian, .prep, .scale, .feedback, .search, .pack }) |stage| try t.expect(stats.stages.get(stage) > 0);

    const raw = try out_dir.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);

    const weight = try t.allocator.alloc(f32, tiny.hidden * tiny.inter);
    defer t.allocator.free(weight);
    const decoded = try t.allocator.alloc(u16, tiny.hidden * tiny.inter);
    defer t.allocator.free(decoded);
    for (roles, 0..) |role, p| {
        const in: usize = if (p == 2) tiny.inter else tiny.hidden;
        const out: usize = if (p == 2) tiny.hidden else tiny.inter;
        var key: [160]u8 = undefined;
        const trellis = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.trellis", .{role.suffix()})).?);
        const suh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.suh", .{role.suffix()})).?);
        const svh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.svh", .{role.suffix()})).?);
        const tiles = (in / 16) * (out / 16) * rate.n;
        for (0..tiny.experts) |e| {
            try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, role, e, in, out, weight);
            try format.reconstructPublic(t.allocator, trellis[e * tiles ..][0..tiles], suh[e * in ..][0..in], svh[e * out ..][0..out], in, out, rate, dec, decoded);
            var num: f64 = 0;
            var den: f64 = 0;
            for (weight, decoded) |w, bits| {
                const d = @as(f64, format.f16BitsToF32(bits)) - w;
                num += d * d;
                den += @as(f64, w) * w;
            }
            try t.expect(@sqrt(num / den) < 0.45);
        }
    }
}

test "convert: the MTP head's layer reads mtp.* and writes the mtp shard with the policy's provenance" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(78);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "mtp.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    const prov = [_][2][]const u8{.{ "g_search", "on" }};
    const stats = try convertQwenLayer(
        t.allocator,
        io,
        out_dir.dir,
        &src,
        0,
        true,
        .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter },
        .{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") }, .provenance = &prov },
        null,
    );
    try t.expectEqual(@as(usize, tiny.experts), stats.gate_up_identity);
    try t.expectEqual(@as(usize, tiny.experts), stats.down_identity);
    const raw = try out_dir.dir.readFileAlloc(io, "mtp-0.safetensors", t.allocator, .limited(1 << 24));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    try t.expectEqualStrings("on", file.metadata.get("g_search").?);
    try t.expect(file.tensors.get("language_model.mtp.layers.0.mlp.switch_mlp.up_proj.trellis") != null);
}

test "convert: expert groups of any size write the same shard bytes" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(79);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const rate = format.Rate{ .n = 48 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var shards: [3][]u8 = undefined;
    var made: usize = 0;
    defer for (shards[0..made]) |raw| t.allocator.free(raw);
    for ([_]usize{ 1, 2, 16 }) |batch| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var fixed = FixedHessians{ .rows = 500, .scale = 40 };
        _ = try convertQwenLayer(
            t.allocator,
            io,
            out_dir.dir,
            &src,
            0,
            false,
            .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter },
            .{ .rate = rate, .dec = dec, .batch = batch },
            fixed.source(),
        );
        shards[made] = try out_dir.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 24));
        made += 1;
    }
    try t.expectEqualSlices(u8, shards[0], shards[1]);
    try t.expectEqualSlices(u8, shards[0], shards[2]);
}

test "convert: a layer under the default policy is the pin-64 layer, and not the full-pass one" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(79);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const base = Policy{ .rate = .{ .n = 48 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") } };
    var shards: [3][]u8 = undefined;
    var made: usize = 0;
    defer for (shards[0..made]) |raw| t.allocator.free(raw);
    var explicit_64 = base;
    explicit_64.pin_pass = 64;
    var full = base;
    full.pin_pass = encode.full_pin_pass;
    for ([_]Policy{ base, explicit_64, full }) |policy| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var fixed = FixedHessians{ .rows = 500, .scale = 40 };
        _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter }, policy, fixed.source());
        shards[made] = try out_dir.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 24));
        made += 1;
    }
    try t.expectEqualSlices(u8, shards[0], shards[1]);
    try t.expect(!std.mem.eql(u8, shards[0], shards[2]));
}

const ReadShard = struct { bytes: []align(2) u8, file: st.File };

fn readShard(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) !ReadShard {
    const raw = try dir.readFileAlloc(io, name, allocator, .limited(1 << 24));
    defer allocator.free(raw);
    const aligned = try allocator.alignedAlloc(u8, .of(u16), raw.len);
    errdefer allocator.free(aligned);
    @memcpy(aligned, raw);
    return .{ .bytes = aligned, .file = try st.parse(allocator, aligned) };
}

test "convert: a rate-grouped layer writes each expert at its group's rates with the bytes a uniform layer at that rate gives it" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(80);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    const wide = format.Rate{ .n = 48 };
    const narrow = format.Rate{ .n = 32 };

    var uniform: [2]ReadShard = undefined;
    var made: usize = 0;
    defer for (uniform[0..made]) |*u| {
        u.file.deinit(t.allocator);
        t.allocator.free(u.bytes);
    };
    for ([_]format.Rate{ wide, narrow }) |rate| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var fixed = FixedHessians{ .rows = 500, .scale = 40 };
        _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, .{ .rate = rate, .dec = dec, .batch = 2 }, fixed.source());
        uniform[made] = try readShard(t.allocator, io, out_dir.dir, "layer-0.safetensors");
        made += 1;
    }

    const classes = [_]Class{
        .{ .gate_up = wide, .down = narrow, .ids = &.{ 0, 2 } },
        .{ .gate_up = narrow, .down = wide, .ids = &.{1} },
    };
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    var fixed = FixedHessians{ .rows = 500, .scale = 40 };
    _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, .{ .rate = wide, .dec = dec, .batch = 2, .classes = &classes, .double_buffer = true }, fixed.source());
    var grouped = try readShard(t.allocator, io, out_dir.dir, "layer-0.safetensors");
    defer {
        grouped.file.deinit(t.allocator);
        t.allocator.free(grouped.bytes);
    }
    try t.expect(grouped.file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis") == null);
    for (classes, 0..) |c, g| for (roles) |role| {
        const rate = if (role == .down) c.down else c.gate_up;
        const from = &uniform[if (rate.n == wide.n) 0 else 1];
        for ([_][]const u8{ "trellis", "suh", "svh" }) |part| {
            var key: [160]u8 = undefined;
            const got = st.slice(u16, grouped.file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.g{d}.{s}", .{ role.suffix(), g, part })).?);
            const all = st.slice(u16, from.file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.{s}", .{ role.suffix(), part })).?);
            const per = all.len / tiny.experts;
            try t.expectEqual(c.ids.len * per, got.len);
            for (c.ids, 0..) |e, local| try t.expectEqualSlices(u16, all[e * per ..][0..per], got[local * per ..][0..per]);
        }
    };
}

test "convert: an output Fisher moves each expert's error out of the channels it weights" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(81);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };

    var lf = fisher_mod.LayerFisher{
        .allocator = t.allocator,
        .experts = tiny.experts,
        .hidden = tiny.hidden,
        .inter = tiny.inter,
        .gate = try t.allocator.alloc(f32, tiny.experts * tiny.inter),
        .up = try t.allocator.alloc(f32, tiny.experts * tiny.inter),
        .down = try t.allocator.alloc(f32, tiny.experts * tiny.hidden),
    };
    defer lf.deinit();
    for ([_][]f32{ lf.gate, lf.up, lf.down }) |side| for (side, 0..) |*v, i| {
        v.* = if (i % 128 < 64) 100 else 1;
    };

    var ratio: [2]f64 = undefined;
    for ([_]?*const fisher_mod.LayerFisher{ null, &lf }, 0..) |f, arm| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var fixed = FixedHessians{ .rows = 500, .scale = 40 };
        _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, .{ .rate = rate, .dec = dec, .fisher = f }, fixed.source());
        var shard_file = try readShard(t.allocator, io, out_dir.dir, "layer-0.safetensors");
        defer {
            shard_file.file.deinit(t.allocator);
            t.allocator.free(shard_file.bytes);
        }
        var hi: f64 = 0;
        var lo: f64 = 0;
        const weight = try t.allocator.alloc(f32, tiny.hidden * tiny.inter);
        defer t.allocator.free(weight);
        const decoded = try t.allocator.alloc(u16, tiny.hidden * tiny.inter);
        defer t.allocator.free(decoded);
        for (roles) |role| {
            var key: [160]u8 = undefined;
            const tr = st.slice(u16, shard_file.file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.trellis", .{role.suffix()})).?);
            const suh = st.slice(u16, shard_file.file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.suh", .{role.suffix()})).?);
            const svh = st.slice(u16, shard_file.file.tensors.get(try std.fmt.bufPrint(&key, "language_model.model.layers.0.mlp.switch_mlp.{s}.svh", .{role.suffix()})).?);
            const tiles = (tiny.hidden / 16) * (tiny.inter / 16) * rate.n;
            for (0..tiny.experts) |e| {
                try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, role, e, tiny.hidden, tiny.inter, weight);
                try format.reconstructPublic(t.allocator, tr[e * tiles ..][0..tiles], suh[e * 128 ..][0..128], svh[e * 128 ..][0..128], 128, 128, rate, dec, decoded);
                for (weight, decoded, 0..) |w, bits, i| {
                    const d = @as(f64, format.f16BitsToF32(bits)) - w;
                    if (i % 128 < 64) hi += d * d else lo += d * d;
                }
            }
        }
        ratio[arm] = hi / lo;
    }
    try t.expect(ratio[0] > 0.7 and ratio[0] < 1.4);
    try t.expect(ratio[1] < 0.5 * ratio[0]);
}

const TargetFake = struct {
    src: *const source.SafetensorsSource,
    /// X~'X W as (1 + drift) (X~'X~ + ridge) W: zero drift is a BF16 path that agrees with the quantized one.
    drift: f32,
    seen_gate: [tiny.experts][]f32 = @splat(&.{}),

    const scale: f32 = 40;
    const rows: u64 = 20000;

    fn fillH(h: []f32, n: usize) void {
        @memset(h, 0);
        for (0..n) |i| h[i * n + i] = scale;
    }

    fn gateUp(_: *anyopaque, _: usize, h: []f32) anyerror!u64 {
        fillH(h, tiny.hidden);
        return rows;
    }

    fn down(_: *anyopaque, _: usize, h: []f32) anyerror!u64 {
        fillH(h, tiny.inter);
        return rows;
    }

    fn agreeing(self: *TargetFake, w: []const f32, cw: []f32) void {
        const k: f32 = (scale + @as(f32, @floatCast(target_mod.damp)) * scale) * (1 + self.drift);
        for (cw, w) |*o, v| o.* = k * v;
    }

    fn gateUpTarget(ctx: *anyopaque, e: usize, h: []f32, cw: []f32) anyerror!u64 {
        const self: *TargetFake = @ptrCast(@alignCast(ctx));
        fillH(h, tiny.hidden);
        var g: [tiny.hidden * tiny.inter]f32 = undefined;
        var u: [tiny.hidden * tiny.inter]f32 = undefined;
        try self.src.readExpertPublic(std.testing.allocator, .qwen4_exp, 0, false, .gate, e, tiny.hidden, tiny.inter, &g);
        try self.src.readExpertPublic(std.testing.allocator, .qwen4_exp, 0, false, .up, e, tiny.hidden, tiny.inter, &u);
        var both: [tiny.hidden * 2 * tiny.inter]f32 = undefined;
        for (0..tiny.hidden) |r| {
            @memcpy(both[r * 2 * tiny.inter ..][0..tiny.inter], g[r * tiny.inter ..][0..tiny.inter]);
            @memcpy(both[r * 2 * tiny.inter + tiny.inter ..][0..tiny.inter], u[r * tiny.inter ..][0..tiny.inter]);
        }
        self.agreeing(&both, cw);
        return rows;
    }

    fn downTarget(ctx: *anyopaque, e: usize, gate_q: []const f32, _: []const f32, h: []f32, cw: []f32) anyerror!u64 {
        const self: *TargetFake = @ptrCast(@alignCast(ctx));
        self.seen_gate[e] = try std.testing.allocator.dupe(f32, gate_q);
        fillH(h, tiny.inter);
        var d: [tiny.inter * tiny.hidden]f32 = undefined;
        try self.src.readExpertPublic(std.testing.allocator, .qwen4_exp, 0, false, .down, e, tiny.inter, tiny.hidden, &d);
        self.agreeing(&d, cw);
        return rows;
    }

    fn hessianSource(self: *TargetFake) HessianSource {
        return .{ .ctx = self, .gate_up = gateUp, .down = down, .gate_up_target = gateUpTarget, .down_target = downTarget };
    }

    fn deinit(self: *TargetFake) void {
        for (self.seen_gate) |g| std.testing.allocator.free(g);
    }
};

test "convert: the compensated target is W when the BF16 path agrees, moves the bytes when it drifts, and down sees the rounded gate" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(82);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    const policy = Policy{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") }, .batch = 1 };

    var shards: [3]ReadShard = undefined;
    var made: usize = 0;
    defer for (shards[0..made]) |*sh| {
        sh.file.deinit(t.allocator);
        t.allocator.free(sh.bytes);
    };
    var fakes = [2]TargetFake{ .{ .src = &src, .drift = 0 }, .{ .src = &src, .drift = 0.05 } };
    defer for (&fakes) |*f| f.deinit();
    for (0..3) |arm| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var p = policy;
        p.target = arm > 0;
        var plain = TargetFake{ .src = &src, .drift = 0 };
        const hs = if (arm == 0) plain.hessianSource() else fakes[arm - 1].hessianSource();
        _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, p, hs);
        shards[made] = try readShard(t.allocator, io, out_dir.dir, "layer-0.safetensors");
        made += 1;
    }
    try t.expectEqualSlices(u8, shards[0].bytes, shards[1].bytes);
    try t.expect(!std.mem.eql(u8, shards[0].bytes, shards[2].bytes));

    const sh = &shards[2].file;
    const tr = st.slice(u16, sh.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis").?);
    const suh = st.slice(u16, sh.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh").?);
    const svh = st.slice(u16, sh.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh").?);
    const tiles = (tiny.hidden / 16) * (tiny.inter / 16) * 32;
    var bits: [tiny.hidden * tiny.inter]u16 = undefined;
    for (0..tiny.experts) |e| {
        try format.reconstructPublic(t.allocator, tr[e * tiles ..][0..tiles], suh[e * 128 ..][0..128], svh[e * 128 ..][0..128], 128, 128, policy.rate, policy.dec, &bits);
        for (bits, fakes[1].seen_gate[e]) |b, v| try t.expectEqual(format.f16BitsToF32(b), v);
    }
}

test "convert: Ahead.step uses batch_gate_up/batch_down across all units, matches across batch sizes, and guards min_rows=0 on zero rows" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(0x1054_C017);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    const CountingHs = struct {
        gu_single: usize = 0,
        down_single: usize = 0,
        gu_batch: usize = 0,
        down_batch: usize = 0,
        rows_return: u64 = 128,

        fn fill(h: []f32, n: usize, e: usize) void {
            @memset(h, 0);
            for (0..n) |i| h[i * n + i] = @as(f32, @floatFromInt(1 + (e + i) % 7));
        }

        fn gateUp(ctx: *anyopaque, e: usize, out: []f32) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.gu_single += 1;
            fill(out, tiny.hidden, e);
            return self.rows_return;
        }

        fn down(ctx: *anyopaque, e: usize, out: []f32) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.down_single += 1;
            fill(out, tiny.inter, e + 10);
            return self.rows_return;
        }

        fn batchGateUp(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.gu_batch += 1;
            const stride = tiny.hidden * tiny.hidden;
            for (experts, 0..) |e, b| {
                rows_out[b] = self.rows_return;
                if (self.rows_return > 0) fill(outs[b * stride ..][0..stride], tiny.hidden, e);
            }
        }

        fn batchDown(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.down_batch += 1;
            const stride = tiny.inter * tiny.inter;
            for (experts, 0..) |e, b| {
                rows_out[b] = self.rows_return;
                if (self.rows_return > 0) fill(outs[b * stride ..][0..stride], tiny.inter, e + 10);
            }
        }

        fn asSource(self: *@This()) HessianSource {
            return .{ .ctx = self, .gate_up = gateUp, .down = down, .batch_gate_up = batchGateUp, .batch_down = batchDown };
        }
    };

    // 1. Multi-unit conversion (batch = 1, 2, 4 -> 8, 4, 2 units) must use ONLY batch hooks and produce byte-identical shards.
    var shards: [3]ReadShard = undefined;
    var made: usize = 0;
    defer for (shards[0..made]) |*sh| {
        sh.file.deinit(t.allocator);
        t.allocator.free(sh.bytes);
    };
    const batches = [_]usize{ 1, 2, 4 };
    for (batches) |bs| {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var hs = CountingHs{};
        const policy = Policy{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") }, .batch = bs, .min_rows = 64 };
        _ = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, hs.asSource());
        try t.expectEqual(@as(usize, 0), hs.gu_single);
        try t.expectEqual(@as(usize, 0), hs.down_single);
        const expected_calls = (tiny.experts + bs - 1) / bs;
        try t.expectEqual(expected_calls, hs.gu_batch);
        try t.expectEqual(expected_calls, hs.down_batch);
        shards[made] = try readShard(t.allocator, io, out_dir.dir, "layer-0.safetensors");
        made += 1;
    }
    try t.expectEqualSlices(u8, shards[0].bytes, shards[1].bytes);
    try t.expectEqualSlices(u8, shards[0].bytes, shards[2].bytes);

    // 2. When rows == 0 (unrouted) and min_rows == 0, convert must fall back to identity instead of reading stale memory.
    {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var hs = CountingHs{ .rows_return = 0 };
        const policy = Policy{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") }, .batch = 2, .min_rows = 0 };
        const st_zero = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, hs.asSource());
        try t.expectEqual(@as(usize, tiny.experts), st_zero.gate_up_identity);
        try t.expectEqual(@as(usize, tiny.experts), st_zero.down_identity);
    }

    // 3. When effective rows (e.g. capped by max_rows=16) < min_rows=64, convert falls back to identity.
    {
        var out_dir = t.tmpDir(.{});
        defer out_dir.cleanup();
        var hs = CountingHs{ .rows_return = 16 };
        const policy = Policy{ .rate = .{ .n = 32 }, .dec = .{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") }, .batch = 2, .min_rows = 64 };
        const st_cap = try convertQwenLayer(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, hs.asSource());
        try t.expectEqual(@as(usize, tiny.experts), st_cap.gate_up_identity);
        try t.expectEqual(@as(usize, tiny.experts), st_cap.down_identity);
    }
}

test "convert: AsyncWriter matches synchronous shard writes byte-for-byte" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    var sync_dir = try tmp.dir.createDirPathOpen(io, "sync", .{});
    defer sync_dir.close(io);
    var async_dir = try tmp.dir.createDirPathOpen(io, "async", .{});
    defer async_dir.close(io);

    // 1. Groups expert shard write: sync vs AsyncWriter.submitGroups (same filename stem for `__pad__.<stem>` parity).
    const geom: Geometry = .{ .experts = 2, .hidden = 128, .inter = 128 };
    const ids = [_]u32{ 0, 1 };
    const cls = Class{ .gate_up = .{ .n = 32 }, .down = .{ .n = 24 }, .ids = &ids };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
    const prov = [_][2][]const u8{ .{ "encoder", "test-v1" }, .{ "quantizer", "ldlq" } };

    var sync_banks = try Banks.init(t.allocator, geom, cls);
    defer sync_banks.deinit(t.allocator);
    var prng = std.Random.DefaultPrng.init(0x2026_a5c1);
    for (0..3) |p| {
        prng.random().bytes(std.mem.sliceAsBytes(sync_banks.trellis[p]));
        prng.random().bytes(std.mem.sliceAsBytes(sync_banks.suh[p]));
        prng.random().bytes(std.mem.sliceAsBytes(sync_banks.svh[p]));
    }
    const sync_groups = [_]shard.Group{.{
        .banks = .{ bank(geom, sync_banks, 0, ids.len), bank(geom, sync_banks, 1, ids.len), bank(geom, sync_banks, 2, ids.len) },
        .rates = .{ cls.gate_up, cls.gate_up, cls.down },
    }};
    try shard.writeGroupsNamed(t.allocator, io, sync_dir, .{ .nest = "model.layers.0", .file = "model-layer-00.safetensors", .pair_major = true }, &sync_groups, dec, &prov);

    const async_banks = try t.allocator.alloc(Banks, 1);
    async_banks[0] = try Banks.init(t.allocator, geom, cls);
    for (0..3) |p| {
        @memcpy(async_banks[0].trellis[p], sync_banks.trellis[p]);
        @memcpy(async_banks[0].suh[p], sync_banks.suh[p]);
        @memcpy(async_banks[0].svh[p], sync_banks.svh[p]);
    }
    const async_groups = try t.allocator.alloc(shard.Group, 1);
    async_groups[0] = .{
        .banks = .{ bank(geom, async_banks[0], 0, ids.len), bank(geom, async_banks[0], 1, ids.len), bank(geom, async_banks[0], 2, ids.len) },
        .rates = .{ cls.gate_up, cls.gate_up, cls.down },
    };

    var aw = AsyncWriter.init(t.allocator, io, async_dir);
    defer aw.deinit();
    try aw.submitGroups(async_banks, async_groups, .{ .nest = "model.layers.0", .file = "model-layer-00.safetensors", .pair_major = true }, dec, &prov);

    // 2. Trunk shard write: submit back-to-back (tests wait() chaining + submitTrunk bit-exactness).
    var sb_sync = pack.ShardBuilder.init(t.allocator);
    defer sb_sync.deinit();
    var sb_async = pack.ShardBuilder.init(t.allocator);
    defer sb_async.deinit();
    const payload = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    try sb_sync.add("layers.0.norm.weight", "BF16", &.{8}, &payload);
    try sb_async.add("layers.0.norm.weight", "BF16", &.{8}, &payload);
    try sb_sync.flush(io, sync_dir, "model-trunk-00.safetensors", &.{
        .{ "format", "stq" },
        .{ "codebook", "spec1" },
        .{ "codebook_table", "spec1-w15" },
        .{ "k", "4" },
        .{ "encoder", "test-v1" },
    });
    try aw.submitTrunk(&sb_async, "model-trunk-00.safetensors", "4", "test-v1");
    try aw.wait();

    const g_sync = try sync_dir.readFileAlloc(io, "model-layer-00.safetensors", t.allocator, .limited(64 << 20));
    defer t.allocator.free(g_sync);
    const g_async = try async_dir.readFileAlloc(io, "model-layer-00.safetensors", t.allocator, .limited(64 << 20));
    defer t.allocator.free(g_async);
    try t.expectEqualSlices(u8, g_sync, g_async);

    const t_sync = try sync_dir.readFileAlloc(io, "model-trunk-00.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(t_sync);
    const t_async = try async_dir.readFileAlloc(io, "model-trunk-00.safetensors", t.allocator, .limited(1 << 20));
    defer t.allocator.free(t_async);
    try t.expectEqualSlices(u8, t_sync, t_async);
}

test "convert: LayerSession incremental primeOne matches direct prep and cleans up on abort" {
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(0x2026_1a4e);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();

    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    const policy = Policy{
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") },
        .batch = 2,
        .double_buffer = true,
    };
    var fixed_a = FixedHessians{ .rows = 500, .scale = 40 };
    var fixed_b = FixedHessians{ .rows = 500, .scale = 40 };

    const Batched = struct {
        fn gateUp(ctx: *anyopaque, ids: []const u32, out: []f32, rows: []u64) !void {
            const stride = tiny.hidden * tiny.hidden;
            for (ids, rows, 0..) |id, *n, b| n.* = try FixedHessians.gateUp(ctx, id, out[b * stride ..][0..stride]);
        }
    };
    var hs_a = fixed_a.source();
    hs_a.batch_gate_up = Batched.gateUp;
    const sess_a = try LayerSession.init(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, hs_a);
    defer sess_a.deinit();
    pool_mod.setCpuCap(1);
    defer pool_mod.setCpuCap(null);
    var hs_b = fixed_b.source();
    hs_b.batch_gate_up = Batched.gateUp;
    const sess_b = try LayerSession.init(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, hs_b);
    defer sess_b.deinit();
    try t.expectEqual(@as(usize, 0), sess_b.feed_pool.?.threads.len);
    try t.expectEqual(@as(usize, 0), sess_b.prep_pool.?.threads.len);

    try t.expectEqual(@as(usize, 3), sess_a.prime_target);
    try t.expect(try sess_a.primeOne());
    try t.expect(try sess_a.primeOne());
    try t.expect(!try sess_a.primeOne());
    try t.expect(!try sess_a.primeOne());

    var look = LayerSession.Lookahead{ .session = sess_b, .queued = 0, .limit = sess_b.prime_target };
    try t.expect(try LayerSession.Lookahead.step(&look));
    try t.expectEqual(@as(usize, 0), look.queued);
    try t.expect(sess_b.slots_buf[0].thread == null);
    while (try LayerSession.Lookahead.step(&look)) {}
    try t.expectEqual(sess_a.stats.gate_up_identity, sess_b.stats.gate_up_identity);

    for (0..sess_a.prime_target) |k| {
        sess_a.slots_buf[k].thread.?.join();
        sess_a.slots_buf[k].thread = null;
        sess_b.slots_buf[k].thread.?.join();
        sess_b.slots_buf[k].thread = null;
        try t.expect(sess_a.slots_buf[k].err == null);
        try t.expect(sess_b.slots_buf[k].err == null);
        const stride = tiny.hidden * tiny.hidden;
        const len = sess_a.slots_buf[k].unit.ids.len * stride;
        try t.expectEqualSlices(f32, sess_a.slots_buf[k].hessians[0..len], sess_b.slots_buf[k].hessians[0..len]);
        const pa = &sess_a.slots_buf[k].prepared.?;
        const pb = &sess_b.slots_buf[k].prepared.?;
        try t.expectEqual(pa.reg.len, pb.reg.len);
        try t.expectEqualSlices(f64, pa.means, pb.means);
        try t.expectEqualSlices(usize, pa.factor_owner, pb.factor_owner);
        for (pa.reg, pb.reg) |ra, rb| {
            try t.expectEqualSlices(f32, ra.inner, rb.inner);
            try t.expectEqualSlices(f32, ra.suh, rb.suh);
            try t.expectEqualSlices(f32, ra.svh, rb.svh);
        }
        try t.expectEqual(pa.l.len, pb.l.len);
        for (pa.l, pb.l) |la, lb| try t.expectEqualSlices(f32, la, lb);
    }

    var fixed_c = FixedHessians{ .rows = 500, .scale = 40 };
    const sess_c = try LayerSession.init(t.allocator, io, out_dir.dir, &src, 0, false, geom, policy, fixed_c.source());
    _ = try sess_c.primeOne();
    sess_c.deinit();
}

test "convert: Fisher Scaler indexes LayerFisher by source expert id under permuted rate groups" {
    const t = std.testing;
    const io = t.io;
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x2026_f154);
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSource(a, io, src_dir.dir, &prng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(a, io, src_dir.dir);
    defer src.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();

    const geom = Geometry{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter };
    // Permuted rate plan: group 0 starts with source expert 2 (NOT expert 0), group 1 holds [0, 1].
    const g0_ids = [_]u32{2};
    const g1_ids = [_]u32{ 0, 1 };
    const classes = [_]Class{
        .{ .gate_up = .{ .n = 32 }, .down = .{ .n = 32 }, .ids = &g0_ids },
        .{ .gate_up = .{ .n = 40 }, .down = .{ .n = 40 }, .ids = &g1_ids },
    };

    var lf = fisher_mod.LayerFisher{
        .allocator = a,
        .experts = geom.experts,
        .hidden = geom.hidden,
        .inter = geom.inter,
        .gate = try a.alloc(f32, geom.experts * geom.inter),
        .up = try a.alloc(f32, geom.experts * geom.inter),
        .down = try a.alloc(f32, geom.experts * geom.hidden),
    };
    defer lf.deinit();
    @memset(lf.gate, 1.0);
    @memset(lf.up, 1.0);
    @memset(lf.down, 1.0);
    // Distinct hot channel per (role, source expert id): expert e spikes channel 3*e + role_idx.
    for (0..geom.experts) |e| {
        lf.gate[e * geom.inter + 3 * e + 0] = 1000.0;
        lf.up[e * geom.inter + 3 * e + 1] = 1000.0;
        lf.down[e * geom.hidden + 3 * e + 2] = 1000.0;
    }

    var fixed = FixedHessians{ .rows = 500, .scale = 40 };
    const sess = try LayerSession.init(a, io, out_dir.dir, &src, 0, false, geom, .{
        .rate = .{ .n = 40 },
        .dec = .{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") },
        .batch = 2,
        .classes = &classes,
        .fisher = &lf,
        .double_buffer = true,
    }, fixed.source());
    defer sess.deinit();

    // Prime leading units (unit 0: group 0 gate/up = source expert 2; unit 1: group 0 down = source expert 2;
    // unit 2: group 1 gate/up = source experts [0, 1]).
    while (try sess.primeOne()) {}
    try t.expectEqual(@as(usize, 3), sess.primed);

    const w_buf = try a.alloc(f32, geom.hidden * geom.inter);
    defer a.free(w_buf);
    const want_sc = try a.alloc(f32, @max(geom.hidden, geom.inter));
    defer a.free(want_sc);

    for (0..sess.primed) |k| {
        sess.slots_buf[k].thread.?.join();
        sess.slots_buf[k].thread = null;
        try t.expectEqual(@as(?anyerror, null), sess.slots_buf[k].err);
        const slot = &sess.slots_buf[k];
        const d = sess.ly.dims(slot.unit.down);
        for (0..slot.tensors()) |ti| {
            const role_t = Layer.role(slot, ti);
            const src_e = Layer.expertOf(slot, ti);
            try src.readExpertPublic(a, .qwen4_exp, 0, false, role_t, src_e, d[0], d[1], w_buf[0 .. d[0] * d[1]]);
            fisher_mod.scales(w_buf[0 .. d[0] * d[1]], d[0], d[1], lf.row(role_t, src_e), want_sc[0..d[1]]);
            const got_sc = slot.jobs[ti].out_scales orelse return error.TestUnexpectedResult;
            try t.expectEqualSlices(f32, want_sc[0..d[1]], got_sc);
            // Explicitly ensure group 0 (slot index 0) did NOT mistakenly read source expert 0's Fisher!
            if (k < 2) {
                try t.expectEqual(@as(usize, 2), src_e);
                var wrong_sc: [tiny.hidden]f32 = undefined;
                fisher_mod.scales(w_buf[0 .. d[0] * d[1]], d[0], d[1], lf.row(role_t, 0), wrong_sc[0..d[1]]);
                try t.expect(!std.mem.eql(f32, wrong_sc[0..d[1]], got_sc));
            }
        }
    }

    sess.ly.policy.fisher_config = .{ .down_only = true, .max_ratio = 1.5 };
    for ([_]bool{ false, true }) |local| {
        lf.local_gate_up = local;
        for (sess.slots_buf[0..2]) |*slot| {
            var scaler = Layer.Scaler{ .layer = &sess.ly, .slot = slot, .f = &lf };
            const d = sess.ly.dims(slot.unit.down);
            for (0..slot.tensors()) |ti| {
                slot.jobs[ti].out_scales = null;
                scaler.run(ti);
                if (!local and !slot.unit.down) {
                    try t.expect(slot.jobs[ti].out_scales == null);
                    continue;
                }
                fisher_mod.scalesWithConfig(slot.jobs[ti].w, d[0], d[1], lf.row(Layer.role(slot, ti), 2), want_sc[0..d[1]], .{ .max_ratio = 1.5 });
                try t.expectEqualSlices(f32, want_sc[0..d[1]], slot.jobs[ti].out_scales.?);
            }
        }
    }
}

test "convert: double_buffer pipelining matches serial across slot reuse, rate changes, and cleans up mid-flight errors" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const io = t.io;
    var prng = std.Random.DefaultPrng.init(0x2026_b310);
    const n_exp: usize = 6;
    const hid: usize = 256;
    const inter: usize = 128;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try tiny.writeSourceDims(t.allocator, io, src_dir.dir, &prng, "model.language_model.layers", n_exp, hid, inter);
    var src = try source.SafetensorsSource.open(t.allocator, io, src_dir.dir);
    defer src.deinit();

    const geom = Geometry{ .experts = n_exp, .hidden = hid, .inter = inter };
    const cls0_ids = [_]u32{ 0, 1, 2, 3 };
    const cls1_ids = [_]u32{ 4, 5 };
    const classes = [_]Class{
        .{ .gate_up = .{ .n = 40 }, .down = .{ .n = 32 }, .ids = &cls0_ids },
        .{ .gate_up = .{ .n = 32 }, .down = .{ .n = 40 }, .ids = &cls1_ids },
    };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") };

    const PipeHs = struct {
        fail_down_expert: ?u32 = null,
        bad_gu_expert: ?u32 = null,
        gu_calls: usize = 0,
        down_calls: usize = 0,

        fn fill(h: []f32, n: usize, e: u32, bad: bool) void {
            @memset(h, 0);
            for (0..n) |i| h[i * n + i] = if (bad) -1.0 else @as(f32, @floatFromInt(2 + (@as(usize, e) + i) % 11));
        }

        fn gateUp(_: *anyopaque, _: usize, _: []f32) anyerror!u64 {
            return error.UnexpectedSingleHook;
        }

        fn down(_: *anyopaque, _: usize, _: []f32) anyerror!u64 {
            return error.UnexpectedSingleHook;
        }

        fn batchGateUp(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.gu_calls += 1;
            const stride = hid * hid;
            for (experts, 0..) |e, b| {
                rows_out[b] = 128;
                fill(outs[b * stride ..][0..stride], hid, e, self.bad_gu_expert != null and self.bad_gu_expert.? == e);
            }
        }

        fn batchDown(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.down_calls += 1;
            const stride = inter * inter;
            for (experts, 0..) |e, b| {
                if (self.fail_down_expert != null and self.fail_down_expert.? == e) return error.HessianBoom;
                rows_out[b] = 128;
                fill(outs[b * stride ..][0..stride], inter, e + 10, false);
            }
        }

        fn source(self: *@This()) HessianSource {
            return .{ .ctx = self, .gate_up = gateUp, .down = down, .batch_gate_up = batchGateUp, .batch_down = batchDown };
        }
    };

    // 1. Six units (batch=2 over 6 experts -> 6 units > 4 active slots): double_buffer=true
    //    must match double_buffer=false byte for byte across slot reuse, asymmetric 256x128/128x256
    //    projections, rate changes, and incremental batch_gate_up/batch_down hooks.
    var dir_serial = t.tmpDir(.{});
    defer dir_serial.cleanup();
    var dir_pipe = t.tmpDir(.{});
    defer dir_pipe.cleanup();
    var hs_serial = PipeHs{};
    var hs_pipe = PipeHs{};
    _ = try convertQwenLayer(t.allocator, io, dir_serial.dir, &src, 0, false, geom, .{
        .rate = .{ .n = 40 },
        .dec = dec,
        .batch = 2,
        .classes = &classes,
        .double_buffer = false,
    }, hs_serial.source());
    _ = try convertQwenLayer(t.allocator, io, dir_pipe.dir, &src, 0, false, geom, .{
        .rate = .{ .n = 40 },
        .dec = dec,
        .batch = 2,
        .classes = &classes,
        .double_buffer = true,
    }, hs_pipe.source());
    // Double-buffered incremental Lookahead splits units 1..5 (`n=2`, `width=1`) into 2 calls each.
    try t.expect(hs_pipe.gu_calls > hs_serial.gu_calls);
    try t.expect(hs_pipe.down_calls > hs_serial.down_calls);
    var sh_serial = try readShard(t.allocator, io, dir_serial.dir, "layer-0.safetensors");
    defer {
        sh_serial.file.deinit(t.allocator);
        t.allocator.free(sh_serial.bytes);
    }
    var sh_pipe = try readShard(t.allocator, io, dir_pipe.dir, "layer-0.safetensors");
    defer {
        sh_pipe.file.deinit(t.allocator);
        t.allocator.free(sh_pipe.bytes);
    }
    try t.expectEqualSlices(u8, sh_serial.bytes, sh_pipe.bytes);

    // 2. Error inside Lookahead `batch_down` mid-layer while `previous` flight and lookahead threads
    //    are live must unwind cleanly with zero leaks and zero unjoined threads.
    {
        var dir_err = t.tmpDir(.{});
        defer dir_err.cleanup();
        var hs_err = PipeHs{ .fail_down_expert = 4 };
        try expectError(error.HessianBoom, convertQwenLayer(t.allocator, io, dir_err.dir, &src, 0, false, geom, .{
            .rate = .{ .n = 40 },
            .dec = dec,
            .batch = 2,
            .classes = &classes,
            .double_buffer = true,
        }, hs_err.source()));
    }

    // 3. Prep-thread error (`cur.err != null`) on a later unit while `previous` flight is still live
    //    must retire `previous`, join remaining slots, and leak nothing.
    {
        var dir_err = t.tmpDir(.{});
        defer dir_err.cleanup();
        var hs_err = PipeHs{ .bad_gu_expert = 2 };
        try expectError(error.HessianNotPositiveDefinite, convertQwenLayer(t.allocator, io, dir_err.dir, &src, 0, false, geom, .{
            .rate = .{ .n = 40 },
            .dec = dec,
            .batch = 2,
            .classes = &classes,
            .double_buffer = true,
        }, hs_err.source()));
    }
}

// Proof-anchored regression for `proof/bento-ldlq/CholeskyDamping.lean` (`threshold_inclusive`, `identity_spd`).
test "convert: nonfinite Hessian diagonals fall back to identity in both batched and single paths" {
    const t = std.testing;
    const geom = Geometry{ .experts = 3, .hidden = 128, .inter = 128 };
    const policy = Policy{
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .spec1, .window = .w12, .table = api.codebook_tables.indexOf("spec1-w15") },
        .min_rows = 64,
    };
    const ids = [_]u32{ 0, 1, 2 };
    const FakeHs = struct {
        bad_val: f32,
        fn fillBad(h: []f32, n: usize, e: usize, bad_val: f32) void {
            @memset(h, 0);
            for (0..n) |i| h[i * n + i] = 2.0;
            if (e == 1) h[0] = bad_val;
        }
        fn single(ctx: *anyopaque, e: usize, out: []f32) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            fillBad(out, 128, e, self.bad_val);
            return 64; // exactly meets threshold
        }
        fn batched(ctx: *anyopaque, experts: []const u32, outs: []f32, rows_out: []u64) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (experts, 0..) |e, b| {
                rows_out[b] = 64;
                fillBad(outs[b * 128 * 128 ..][0 .. 128 * 128], 128, e, self.bad_val);
            }
        }
    };

    const pool = try metal_search.Pool.init(t.allocator, 1);
    defer pool.deinit();
    var slot = try Slot.init(t.allocator, geom, ids.len);
    defer slot.deinit();
    slot.unit = .{ .ids = &ids, .at = 0, .group = 0, .rate = policy.rate, .down = false };

    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        for ([_]bool{ false, true }) |use_batch| {
            var stats = LayerStats{};
            const ly = Layer{
                .allocator = t.allocator,
                .src = undefined,
                .layer = 0,
                .mtp = false,
                .geom = geom,
                .policy = policy,
                .prefix = "model",
                .stats = &stats,
                .pool = pool,
            };
            var fake = FakeHs{ .bad_val = bad };
            const hs = HessianSource{
                .ctx = &fake,
                .gate_up = FakeHs.single,
                .down = FakeHs.single,
                .batch_gate_up = if (use_batch) FakeHs.batched else null,
                .batch_down = if (use_batch) FakeHs.batched else null,
            };
            try ly.hessians(&slot, hs, 0, ids.len);
            try t.expectEqual(@as(usize, 1), stats.gate_up_identity);
            try t.expectEqual(@as(usize, 0), stats.down_identity);
            // Expert 0 (finite, rows == 64) kept its diagonal 2.0; expert 1 (nonfinite) fell back to identity.
            try t.expectEqual(@as(f32, 2.0), slot.hessians[0]);
            const h1 = slot.hessians[128 * 128 ..][0 .. 128 * 128];
            for (0..128) |i| {
                try t.expectEqual(@as(f32, 1.0), h1[i * 128 + i]);
                if (i > 0) try t.expectEqual(@as(f32, 0.0), h1[i]);
            }
            try t.expectEqual(@as(f32, 2.0), slot.hessians[2 * 128 * 128]);
        }
    }
}

test "hessians_cpu: prime and lookahead defer failures to ordered prep threads" {
    const t = std.testing;
    const Probe = struct {
        fn batch(raw: *anyopaque, _: []const u32, _: []f32, _: []u64) anyerror!void {
            const caller: *const std.Thread.Id = @ptrCast(@alignCast(raw));
            if (std.Thread.getCurrentId() == caller.*) return error.ForegroundHessian;
            return error.BackgroundHessian;
        }

        fn single(_: *anyopaque, _: usize, _: []f32) anyerror!u64 {
            return error.UnexpectedSingle;
        }
    };
    var caller = std.Thread.getCurrentId();
    const hs = HessianSource{ .cpu_background = true, .ctx = &caller, .gate_up = Probe.single, .down = Probe.single, .batch_gate_up = Probe.batch, .batch_down = Probe.batch };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    // Both callbacks fail before reading any source or factoring. Never start a search.
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    var src: source.SafetensorsSource = undefined;
    const session = try LayerSession.init(t.allocator, t.io, dir.dir, &src, 0, false, .{ .experts = 2, .hidden = 128, .inter = 128 }, .{ .rate = .{ .n = 48 }, .dec = dec, .double_buffer = true }, hs);
    defer session.deinit();
    try t.expect(try session.primeOne());
    var look = LayerSession.Lookahead{ .session = session, .queued = 1, .limit = 2 };
    try t.expect(!try LayerSession.Lookahead.step(&look));
    for (session.slots_buf[0..2], 0..) |*slot, v| {
        slot.thread.?.join();
        slot.thread = null;
        try t.expect(session.chain.prepared[v].isSet());
        try t.expectEqual(@as(?anyerror, error.BackgroundHessian), slot.err);
    }
}

test "hessians_cpu: feed pool packs interleaved gate and up and separate down at a group offset" {
    const t = std.testing;
    const pool = try pool_mod.Pool.init(t.allocator, 2);
    defer pool.deinit();
    const geom = Geometry{ .experts = 3, .hidden = 16, .inter = 32 };
    const rate = format.Rate{ .n = 32 };
    const ids = [_]u32{ 3, 5, 7 };
    var banks = try Banks.init(t.allocator, geom, .{ .ids = &ids, .gate_up = rate, .down = rate });
    defer banks.deinit(t.allocator);
    var slot = try Slot.init(t.allocator, geom, 2);
    defer slot.deinit();
    var data: [4][112]u16 = undefined;
    var results: [4]quantize.Quantized = undefined;
    for ([_]bool{ false, true }) |is_down| {
        slot.unit = .{ .ids = ids[1..], .at = 1, .group = 0, .rate = rate, .down = is_down };
        const in: usize = if (is_down) 32 else 16;
        const out = 48 - in;
        for (&results, &data, 0..) |*q, *buf, k| {
            for (buf, 0..) |*v, j| v.* = @intCast(1000 * k + j);
            q.* = .{ .packed_out = buf[0..64], .suh = buf[64..][0..in], .svh = buf[64 + in ..], .g = 1 };
        }
        const job = LayerSession.Pack{ .slot = &slot, .banks = &banks, .results = results[0..slot.tensors()], .tiles = 64, .in = in, .out = out };
        pool.run(job.results.len, &job, LayerSession.Pack.copy);
        for (job.results, 0..) |q, k| {
            const p = if (is_down) 2 else k % 2;
            const e = 1 + (if (is_down) k else k / 2);
            try t.expectEqualSlices(u16, q.packed_out, banks.trellis[p][64 * e ..][0..64]);
            try t.expectEqualSlices(u16, q.suh, banks.suh[p][in * e ..][0..in]);
            try t.expectEqualSlices(u16, q.svh, banks.svh[p][out * e ..][0..out]);
        }
    }
}

test "hessians_cpu: convert: next Gram runs while the preceding factor is pending" {
    const t = std.testing;
    const Probe = struct {
        fn batch(_: *anyopaque, _: []const u32, out: []f32, rows: []u64) anyerror!void {
            @memset(out, 0);
            @memset(rows, 0);
        }
    };
    var fixed = FixedHessians{ .rows = 0, .scale = 0 };
    var hs = fixed.source();
    hs.cpu_background = true;
    hs.batch_gate_up = Probe.batch;
    hs.batch_down = Probe.batch;
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    var rng = std.Random.DefaultPrng.init(31);
    try tiny.writeSource(t.allocator, t.io, dir.dir, &rng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, t.io, dir.dir);
    defer src.deinit();
    const session = try LayerSession.init(t.allocator, t.io, dir.dir, &src, 0, false, .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter }, .{
        .rate = .{ .n = 32 },
        .dec = .{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") },
        .batch = 1,
        .double_buffer = true,
    }, hs);
    defer session.deinit();
    // Hold bank 0 at the factor barrier until bank 1 has written its Gram.
    session.chain.targeted[0].signal();
    session.chain.hessians_done[0].signal();
    defer session.chain.prepared[0].signal();
    var look = LayerSession.Lookahead{ .session = session, .queued = 1, .limit = 2 };
    try t.expect(!try LayerSession.Lookahead.step(&look));
    const deadline = stages_mod.nowNs() + std.time.ns_per_s;
    while (!session.chain.hessians_done[1].isSet()) {
        if (stages_mod.nowNs() >= deadline) return error.HessianBlockedByFactor;
        _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 100_000 }, null);
    }
    try t.expect(!session.chain.targeted[1].isSet());
    const slot = &session.slots_buf[1];
    session.chain.prepared[0].signal();
    slot.thread.?.join();
    slot.thread = null;
    if (slot.err) |e| return e;
    const n = session.ly.dims(slot.unit.down)[0];
    const want = try t.allocator.alloc(f32, n * n);
    defer t.allocator.free(want);
    identityHessian(want, n);
    try t.expectEqualSlices(f32, want, slot.hessians[0..want.len]);
    try t.expectEqual(1, session.stats.gate_up_identity + session.stats.down_identity);
}

test "hessians_cpu: convert: hybrid overlaps foreground and chains only CPU banks" {
    const t = std.testing;
    const Probe = struct {
        caller: std.Thread.Id,
        started: pool_mod.Event = .{},
        release: pool_mod.Event = .{},

        fn fill(id: u32, out: []f32, rows: []u64) void {
            @memset(out, 0);
            rows[0] = if (id == 0) 0 else 128;
            if (id != 0) for (0..tiny.hidden) |i| {
                out[i * tiny.hidden + i] = 2;
            };
        }

        fn single(_: *anyopaque, _: usize, _: []f32) anyerror!u64 {
            return error.UnexpectedSingle;
        }
        fn cpu(raw: *anyopaque, ids: []const u32, out: []f32, rows: []u64) anyerror!void {
            const p: *@This() = @ptrCast(@alignCast(raw));
            if (std.Thread.getCurrentId() == p.caller) return error.ExpectedWorker;
            if (ids[0] == 0) {
                p.started.signal();
                p.release.wait();
            }
            fill(ids[0], out, rows);
        }
        fn foreground(raw: *anyopaque, ids: []const u32, out: []f32, rows: []u64) anyerror!void {
            const p: *@This() = @ptrCast(@alignCast(raw));
            if (std.Thread.getCurrentId() != p.caller) return error.ExpectedCaller;
            const deadline = stages_mod.nowNs() + std.time.ns_per_s;
            while (!p.started.isSet()) {
                if (stages_mod.nowNs() >= deadline) return error.NoOverlap;
                _ = std.c.nanosleep(&.{ .sec = 0, .nsec = 100_000 }, null);
            }
            fill(ids[0], out, rows);
        }
    };
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    var rng = std.Random.DefaultPrng.init(31);
    try tiny.writeSource(t.allocator, t.io, dir.dir, &rng, "model.language_model.layers");
    var src = try source.SafetensorsSource.open(t.allocator, t.io, dir.dir);
    defer src.deinit();
    var factor: [tiny.inter * tiny.inter]f32 = undefined;
    for ([_]u8{ 0, 35 }) |pct| {
        var probe = Probe{ .caller = std.Thread.getCurrentId() };
        const hs = HessianSource{ .ctx = &probe, .gate_up = Probe.single, .down = Probe.single, .batch_down = Probe.foreground, .cpu_batch_gate_up = Probe.cpu, .cpu_batch_down = Probe.cpu, .cpu_down_pct = pct };
        const s = try LayerSession.init(t.allocator, t.io, dir.dir, &src, 0, false, .{ .experts = tiny.experts, .hidden = tiny.hidden, .inter = tiny.inter }, .{
            .rate = .{ .n = 32 },
            .dec = .{ .codebook = .pair1, .window = .w16, .table = api.codebook_tables.indexOf("pair1-w16-v1") },
            .batch = 1,
            .double_buffer = true,
        }, hs);
        defer s.deinit();
        defer probe.release.signal();
        for (s.units.items, 0..) |unit, v| try t.expectEqual(!unit.down or (pct == 35 and v == 3), unit.cpu_batch != null);
        try t.expectEqual(@as(?usize, 0), s.units.items[2].prev_cpu_v);
        try t.expectEqual(@as(?usize, if (pct == 35) 3 else 2), s.units.items[4].prev_cpu_v);
        try s.primeLeading(true);
        try t.expectEqual(3, s.primed);
        var look = LayerSession.Lookahead{ .session = s, .queued = 3, .limit = 4 };
        try t.expect(!try LayerSession.Lookahead.step(&look));
        try t.expect(!s.chain.hessians_done[2].isSet());
        probe.release.signal();
        for (s.slots_buf[0..4], 0..) |*slot, v| {
            slot.thread.?.join();
            slot.thread = null;
            if (slot.err) |e| return e;
            try t.expect(s.chain.prepared[v].isSet());
            try t.expectEqual(slot.unit.cpu_batch != null, s.chain.hessians_done[v].isSet());
            const n = s.ly.dims(slot.unit.down)[0];
            const want = try t.allocator.alloc(f32, n * n);
            defer t.allocator.free(want);
            identityHessian(want, n);
            if (v >= 2) for (0..n) |i| {
                want[i * n + i] = 2;
            };
            if (v == 3) {
                const l = slot.prepared.?.l[0];
                if (pct == 0) @memcpy(&factor, l) else try t.expectEqualSlices(f32, &factor, l);
            }
            try t.expectEqualSlices(f32, want, slot.hessians[0..want.len]);
        }
        try t.expectEqual(1, s.stats.gate_up_identity);
        try t.expectEqual(1, s.stats.down_identity);
    }
}
