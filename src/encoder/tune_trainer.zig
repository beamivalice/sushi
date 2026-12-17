//! Model-agnostic `bento tune` training loop, arch registry, and sub-modes (`run`/`preflight`/`probe`/`write`).
//! Owned exclusively by Slice 4 (`tune-driver-cli`).
const std = @import("std");
const types = @import("tune_types.zig");
const source = @import("source.zig");

pub const ArchEntry = struct {
    arch: source.Arch,
    open: *const fn (a: std.mem.Allocator, io: std.Io, cfg: *const types.TuneConfig) anyerror!types.ArchAdapter,
};

/// Single-line per-architecture registration table.
pub const arch_registry = [_]ArchEntry{
    .{ .arch = .deepseek_v41, .open = @import("tune_dsv41.zig").open },
};

const host = @import("mlx_host");
const Plan = @import("tune_plan.zig").Plan;
const DpGroup = @import("tune_dp.zig").DpGroup;
const optim = @import("tune_optim.zig");
const exporter = @import("tune_export.zig");
const Allocator = std.mem.Allocator;
const Config = types.TuneConfig;
const Adapter = types.ArchAdapter;
const Ref = types.PlanRef;
const Buf = types.ParamBuf;
const Sha = std.crypto.hash.sha2.Sha256;
const cwd = std.Io.Dir.cwd;
const testing = @import("builtin").is_test;

fn log(comptime fmt: []const u8, args: anytype) void {
    host.log.info("[tune] " ++ fmt ++ "\n", args);
}

fn report(a: Allocator, io: std.Io, cfg: *const Config, value: anytype) !void {
    if (cfg.dp_rank != 0) return;
    const json = try std.json.Stringify.valueAlloc(a, value, .{});
    defer a.free(json);
    log("{s}", .{json});
    if (cfg.json_out.len != 0) try atomicWrite(a, io, cfg.json_out, json);
}

fn digest(bytes: []const u8) [64]u8 {
    var hash: [32]u8 = undefined;
    Sha.hash(bytes, &hash, .{});
    return std.fmt.bytesToHex(hash, .lower);
}

fn hashFile(a: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) ![64]u8 {
    const f = try dir.openFile(io, name, .{});
    defer f.close(io);
    const buf = try a.alloc(u8, 1 << 20);
    defer a.free(buf);
    var sha = Sha.init(.{});
    var offset: u64 = 0;
    while (true) {
        const n = try f.readPositional(io, &.{buf}, offset);
        if (n == 0) break;
        sha.update(buf[0..n]);
        offset += n;
    }
    return std.fmt.bytesToHex(sha.finalResult(), .lower);
}

fn packHash(a: Allocator, io: std.Io, path: []const u8, local: bool) ![64]u8 {
    var dir = try cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var sha = Sha.init(.{});
    sha.update(&try hashFile(a, io, dir, "config.json"));
    sha.update(&try hashFile(a, io, dir, "model.safetensors.index.json"));
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".safetensors")) {
            const name = try tmp.dupe(u8, entry.name);
            try names.append(tmp, name);
        }
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);
    for (names.items) |name| {
        const stat = try dir.statFile(io, name, .{});
        sha.update(name);
        sha.update(std.mem.asBytes(&stat.size));
        if (local) {
            sha.update(std.mem.asBytes(&stat.inode));
            sha.update(std.mem.asBytes(&stat.mtime.nanoseconds));
        }
    }
    return std.fmt.bytesToHex(sha.finalResult(), .lower);
}

const Manifest = struct {
    run: []const u8,
    identity: Identity,
    policy: Config,
    const Identity = struct {
        version: u32 = 1,
        pack: []const u8,
        source: []const u8,
        plan: []const u8,
        pack_sha256: []const u8,
        windows_sha256: []const u8,
        teacher_rows_sha256: []const u8,
        teacher_head_sha256: []const u8,
        params_sha256: []const u8,
    };

    fn encode(a: Allocator, id: Identity, policy: Config) ![]u8 {
        const raw = try std.json.Stringify.valueAlloc(a, .{ .identity = id, .policy = policy }, .{});
        defer a.free(raw);
        return std.json.Stringify.valueAlloc(a, Manifest{ .run = &digest(raw), .identity = id, .policy = policy }, .{});
    }
};

fn manifest(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, plan: Ref, real: ?*const Plan, dp: *DpGroup) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var policy = cfg.*;
    policy.pack_dir = "";
    policy.source_dir = "";
    policy.plan_dir = "";
    policy.work_dir = "";
    policy.out_dir = "";
    policy.json_out = "";
    policy.export_which = .auto;
    policy.dp_rank = 0;
    policy.dp_master = "";
    policy.dp_timeout_s = 0;
    policy.checkpoint_every = 0;
    policy.min_free_gb = 0;
    policy.resident_codes_gb = null;
    policy.probe_window = 0;
    var windows = Sha.init(.{});
    var rows = Sha.init(.{});
    if (real == null) {
        for (0..plan.windowCount(plan.ptr)) |i| {
            const len = plan.windowTokens(plan.ptr, i);
            windows.update(std.mem.asBytes(&len));
            var batch = try plan.loadBatch(plan.ptr, a, &.{i});
            defer batch.deinit(a);
            windows.update(std.mem.sliceAsBytes(batch.view.tokens));
            rows.update(std.mem.sliceAsBytes(batch.view.teacher_top_bf16));
        }
    }
    const empty = digest("");
    const pack = if (dp.world > 1 and cfg.pack_dir.len > 0) try packHash(a, io, cfg.pack_dir, false) else empty;
    const top = if (real != null) blk: {
        var dir = try cwd().openDir(io, cfg.plan_dir, .{});
        defer dir.close(io);
        break :blk try hashFile(a, io, dir, "calib/head-in.bf16");
    } else std.fmt.bytesToHex(rows.finalResult(), .lower);
    const lengths = std.fmt.bytesToHex(if (real) |p| p.digest else windows.finalResult(), .lower);
    const head = std.fmt.bytesToHex(adapter.teacherHeadSha256(), .lower);
    const specs = digest(try std.json.Stringify.valueAlloc(tmp, adapter.paramSpecs(), .{}));
    var id = Manifest.Identity{ .pack = "", .source = "", .plan = "", .pack_sha256 = &pack, .teacher_rows_sha256 = &top, .windows_sha256 = &lengths, .teacher_head_sha256 = &head, .params_sha256 = &specs };
    if (dp.world > 1) try dp.checkEqualBytes(try Manifest.encode(tmp, id, policy));
    if (dp.rank != 0) return a.alloc(u8, 0);
    const local = if (cfg.pack_dir.len > 0) try packHash(a, io, cfg.pack_dir, true) else empty;
    id.pack_sha256 = &local;
    if (cfg.pack_dir.len > 0) id.pack = try cwd().realPathFileAlloc(io, cfg.pack_dir, tmp);
    if (cfg.source_dir.len > 0) id.source = try cwd().realPathFileAlloc(io, cfg.source_dir, tmp);
    if (cfg.plan_dir.len > 0) id.plan = try cwd().realPathFileAlloc(io, cfg.plan_dir, tmp);
    policy.epochs = 1; // A completed run may be extended with the same per-epoch schedule.
    return Manifest.encode(a, id, policy);
}

fn exists(io: std.Io, path: []const u8) !bool {
    cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

const Work = struct {
    state: []const u8,
    best: []const u8,
    scored: []const u8,
    final: []const u8,
    pause: []const u8,
    meta: []const u8,
    run: []const u8,

    fn init(a: Allocator, path: []const u8) !Work {
        var w: Work = undefined;
        inline for (.{ "state", "best", "scored", "final", "pause", "meta", "run" }, .{ "state.safetensors", "best.safetensors", "best-scored.safetensors", "final.safetensors", "PAUSE", "progress.json", "run.json" }) |field, name| {
            @field(w, field) = try std.fs.path.join(a, &.{ path, name });
        }
        return w;
    }

    fn check(w: Work, a: Allocator, io: std.Io, path: []const u8, json: []const u8) !void {
        try host.io_util.makeDirPath(io, path);
        if (try exists(io, w.run)) {
            const old = try cwd().readFileAlloc(io, w.run, a, .limited(1 << 20));
            defer a.free(old);
            if (!std.mem.eql(u8, json, old)) return error.TuneWorkMismatch;
        } else {
            for ([_][]const u8{ w.state, w.meta, w.best, w.scored, w.final }) |file| if (try exists(io, file)) return error.TuneWorkMismatch;
            try atomicWrite(a, io, w.run, json);
        }
    }
};

fn atomicWrite(a: Allocator, io: std.Io, path: []const u8, data: []const u8) !void {
    const tmp = try std.fmt.allocPrint(a, "{s}.tmp", .{path});
    defer a.free(tmp);
    try cwd().writeFile(io, .{ .sub_path = tmp, .data = data });
    try cwd().rename(tmp, cwd(), path, io);
}

pub fn run(a: Allocator, io: std.Io, cfg: *const Config) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    var effective = cfg.*;
    var saved: []const u8 = "";
    if (cfg.mode == .write) {
        if (cfg.dp_rank != 0) return;
        const work = try Work.init(tmp, cfg.work_dir);
        saved = try cwd().readFileAlloc(io, work.run, tmp, .limited(1 << 20));
        const m = try std.json.parseFromSliceLeaky(Manifest, tmp, saved, .{});
        if (!std.mem.eql(u8, saved, try Manifest.encode(tmp, m.identity, m.policy)) or
            !std.mem.eql(u8, m.identity.pack, try cwd().realPathFileAlloc(io, cfg.pack_dir, tmp)) or
            !std.mem.eql(u8, m.identity.pack_sha256, &try packHash(a, io, cfg.pack_dir, true))) return error.TuneWorkMismatch;
        effective.groups = m.policy.groups;
        effective.source_dir = m.identity.source;
        effective.plan_dir = m.identity.plan;
    }
    var dir = try cwd().openDir(io, effective.source_dir, .{ .iterate = true });
    defer dir.close(io);
    const arch = source.identifySourceDir(a, io, dir) catch |err| switch (err) {
        error.ArchitectureUnsupported => return error.UnsupportedTuneArchitecture,
        else => return err,
    };
    inline for (arch_registry) |entry| {
        if (arch == entry.arch) {
            const adapter = try entry.open(a, io, &effective);
            defer adapter.deinit();
            if (cfg.mode == .write) return write(a, io, &effective, adapter, saved);
            var plan = try Plan.open(a, io, cfg.plan_dir);
            defer plan.deinit();
            if (plan.hidden_dim != adapter.hiddenDim()) return error.TuneHiddenDimMismatch;
            return drive(a, io, cfg, adapter, plan.planRef(), &plan);
        }
    }
    log("unsupported architecture {s}", .{@tagName(arch)});
    return error.UnsupportedTuneArchitecture;
}

pub fn runWithAdapter(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, plan_ref: Ref) !void {
    return drive(a, io, cfg, adapter, plan_ref, null);
}

fn drive(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, plan: Ref, real: ?*const Plan) !void {
    switch (cfg.mode) {
        .preflight => return report(a, io, cfg, try adapter.preflight(a, plan, cfg.val_windows)),
        .probe => return probe(a, io, cfg, adapter, plan),
        .write => {
            if (cfg.dp_rank != 0) return;
            const name = try std.fs.path.join(a, &.{ cfg.work_dir, "run.json" });
            defer a.free(name);
            const saved = try cwd().readFileAlloc(io, name, a, .limited(1 << 20));
            defer a.free(saved);
            return write(a, io, cfg, adapter, saved);
        },
        .run => {},
    }
    var dp = try DpGroup.init(a, cfg.dp_world, cfg.dp_rank, cfg.dp_master, cfg.dp_timeout_s);
    defer dp.deinit();
    const n = plan.windowCount(plan.ptr);
    if (cfg.val_windows == 0 or cfg.val_windows >= n) return error.InvalidValidationSplit;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    if (cfg.coverage_stride == 0 or cfg.batch_tokens == 0 or cfg.eval_batch_tokens == 0 or cfg.evals_per_epoch == 0 or cfg.epochs == 0) return error.InvalidTunePolicy;
    if (cfg.out_dir.len != 0 and dp.rank == 0 and (cfg.work_dir.len == 0 or try exists(io, cfg.out_dir))) return error.InvalidTuneOutput;
    const work = try Work.init(tmp, cfg.work_dir);
    const json = if (dp.world == 1 and cfg.work_dir.len == 0) try a.alloc(u8, 0) else try manifest(a, io, cfg, adapter, plan, real, &dp);
    defer a.free(json);
    if (dp.rank == 0 and cfg.work_dir.len != 0) try work.check(a, io, cfg.work_dir, json);
    try dp.barrier();
    const weights = try coverageWeights(a, cfg, adapter, plan, n - cfg.val_windows, &dp);
    defer a.free(weights);
    try adapter.setCoverageWeights(weights);
    const params = try adapter.initParams(a);
    defer types.freeParamBufs(a, params);
    var trainer = Trainer{ .a = a, .io = io, .cfg = cfg, .adapter = adapter, .plan = plan, .dp = &dp, .work = work, .params = params };
    if (testing and adapter.vtable == &SyntheticArch.table) {
        var fake = TestOptimizer{};
        return trainer.train(&fake, json);
    }
    var opt = try optim.Optimizer.init(a, adapter.paramSpecs(), cfg.weight_decay);
    defer opt.deinit();
    try trainer.train(&opt, json);
}

fn coverageWeights(a: Allocator, cfg: *const Config, adapter: Adapter, plan: Ref, n: usize, dp: *DpGroup) ![]f32 {
    const size = try std.math.mul(usize, adapter.numLayers(), adapter.numExperts());
    const ones = try a.alloc(f32, size);
    errdefer a.free(ones);
    @memset(ones, 1);
    if (!cfg.groups.experts) return ones;
    try adapter.setCoverageWeights(ones);
    var ids: std.ArrayList(usize) = .empty;
    defer ids.deinit(a);
    var i: usize = @as(usize, dp.rank) * cfg.coverage_stride;
    while (i < n) : (i +|= @as(usize, dp.world) * cfg.coverage_stride) try ids.append(a, i);
    const counts = try a.alloc(u64, size);
    defer a.free(counts);
    @memset(counts, 0);
    if (ids.items.len > 0) {
        var result = try adapter.coveragePass(plan, ids.items, cfg.eval_batch_tokens, cfg.head_chunk);
        defer result.deinit(a);
        if (result.n_layers != adapter.numLayers() or result.n_experts != adapter.numExperts() or result.counts.len != size) return error.InvalidCoverageShape;
        @memcpy(counts, result.counts);
    }
    try dp.allSumU64Slice(counts);
    for (counts) |*c| c.* *|= cfg.coverage_stride;
    const weights = try optim.coverageWeights(a, counts, cfg.min_expert_tokens, cfg.soft_coverage_tau);
    a.free(ones);
    return weights;
}

// Batch through the erased plan so custom adapters and file-backed plans use the same order.
fn batches(a: Allocator, plan: Ref, start: usize, end: usize, budget: usize, seed: ?u64) ![][]usize {
    const ids = try a.alloc(usize, end - start);
    for (ids, 0..) |*id, i| id.* = start + i;
    std.mem.sort(usize, ids, plan, struct {
        fn less(p: Ref, x: usize, y: usize) bool {
            return p.windowTokens(p.ptr, x) < p.windowTokens(p.ptr, y);
        }
    }.less);
    var rng = std.Random.DefaultPrng.init(seed orelse 0);
    var list: std.ArrayList([]usize) = .empty;
    var pos: usize = 0;
    while (pos < ids.len) {
        const len = plan.windowTokens(plan.ptr, ids[pos]);
        if (len == 0) return error.EmptyTuneWindow;
        var stop = pos + 1;
        while (stop < ids.len and plan.windowTokens(plan.ptr, ids[stop]) == len) stop += 1;
        if (seed != null) rng.random().shuffle(usize, ids[pos..stop]);
        const per = @max(1, budget / len);
        while (pos < stop) {
            const next = @min(pos +| per, stop);
            try list.append(a, ids[pos..next]);
            pos = next;
        }
    }
    if (seed != null) rng.random().shuffle([]usize, list.items);
    return list.items;
}

fn localIds(ids: []usize, dp: *DpGroup) []usize {
    var n: usize = 0;
    var i: usize = dp.rank;
    while (i < ids.len) : (i += dp.world) {
        ids[n] = ids[i];
        n += 1;
    }
    return ids[0..n];
}

fn buffers(a: Allocator, specs: []const types.ParamSpec) ![]Buf {
    const out = try a.alloc(Buf, specs.len);
    errdefer a.free(out);
    var n: usize = 0;
    errdefer for (out[0..n]) |*b| b.deinit(a);
    for (specs, out) |spec, *b| {
        b.data = try a.alloc(f32, spec.numel);
        n += 1;
    }
    return out;
}

fn clear(bufs: []Buf) void {
    for (bufs) |b| @memset(b.data, 0);
}

fn probe(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, plan: Ref) !void {
    if (cfg.probe_window >= plan.windowCount(plan.ptr)) return error.InvalidProbeWindow;
    var batch = try plan.loadBatch(plan.ptr, a, &.{cfg.probe_window});
    defer batch.deinit(a);
    const weights = try a.alloc(f32, try std.math.mul(usize, adapter.numLayers(), adapter.numExperts()));
    defer a.free(weights);
    @memset(weights, 1);
    try adapter.setCoverageWeights(weights);
    const params = try adapter.initParams(a);
    defer types.freeParamBufs(a, params);
    const grads = try buffers(a, adapter.paramSpecs());
    defer types.freeParamBufs(a, grads);
    const previous = try buffers(a, adapter.paramSpecs());
    defer types.freeParamBufs(a, previous);
    var valid = false;
    const Row = struct { exponent: u5, finite: usize = 0, nonfinite: usize = 0, relative_delta: ?f64 = null };
    var results: [5]Row = undefined;
    for ([_]u5{ 16, 12, 8, 4, 0 }, &results) |exponent, *row| {
        clear(grads);
        const target: f32 = @floatFromInt(@as(u32, 1) << exponent);
        _ = try adapter.forwardLossAndGrads(params, batch.view, cfg.head_chunk, target, grads);
        row.* = .{ .exponent = exponent };
        var num: f64 = 0;
        var den: f64 = 0;
        for (grads, previous) |g, p| {
            for (g.data, 0..) |v, i| {
                if (!std.math.isFinite(v)) {
                    row.nonfinite += 1;
                    continue;
                }
                row.finite += 1;
                if (valid) {
                    const old: f64 = p.data[i];
                    const d = @as(f64, v) - old;
                    num += d * d;
                    den += old * old;
                }
            }
        }
        if (row.nonfinite == 0) {
            if (valid) row.relative_delta = if (den > 0) @sqrt(num / den) else 0;
            for (grads, previous) |g, p| @memcpy(p.data, g.data);
            valid = true;
        }
    }
    try report(a, io, cfg, .{ .window = cfg.probe_window, .targets = results });
}

extern "c" fn mach_host_self() u32;
extern "c" fn host_statistics64(port: u32, flavor: u32, info: [*]i32, count: *u32) i32;
extern "c" fn host_page_size(port: u32, page: *usize) i32;

fn freeGiB() f64 {
    const port = mach_host_self();
    defer _ = std.c.mach_port_deallocate(std.c.mach_task_self(), port);
    var page: usize = 0;
    // HOST_VM_INFO64 starts with free, active, inactive and wired page counts.
    var stats: [64]u32 align(8) = @splat(0);
    var count: u32 = stats.len;
    if (host_page_size(port, &page) != 0 or host_statistics64(port, 4, @ptrCast(&stats), &count) != 0 or count < 3) return 0;
    return @as(f64, @floatFromInt((@as(u64, stats[0]) + stats[2]) * page)) / (1 << 30);
}

const Progress = struct {
    epoch: u32 = 0,
    step: u32 = 0,
    updates: u32 = 0,
    target: f32,
    best: f64 = 0,
    scored: ?f64 = null,
    accepted: bool = false,
};

// Each rank returns a mean. Empty ranks still join both collectives with zero contributions.
fn reduceGradients(dp: anytype, totals: *[2]f64, names: []const []const u8, slices: []const []f32) !void {
    const local: f32 = @floatCast(totals[1]);
    try dp.allSumScalarsF64(totals);
    if (totals[1] == 0) return error.EmptyTuneStep;
    for (slices) |slice| {
        if (local == 0) {
            @memset(slice, 0);
        } else {
            for (slice) |*g| g.* *= local;
        }
    }
    try dp.allSumF32Slices(names, slices);
    const total: f32 = @floatCast(totals[1]);
    for (slices) |slice| {
        for (slice) |*g| g.* /= total;
    }
}

const Trainer = struct {
    a: Allocator,
    io: std.Io,
    cfg: *const Config,
    adapter: Adapter,
    plan: Ref,
    dp: *DpGroup,
    work: Work,
    params: []Buf,

    fn writer(t: Trainer) bool {
        return t.dp.rank == 0 and t.cfg.work_dir.len != 0;
    }

    fn evaluate(t: Trainer, val: []const []const usize) !f64 {
        const result = if (val.len == 0) types.EvalResult{ .kl_sum = 0, .n_tokens = 0 } else try t.adapter.evalLoss(t.params, t.plan, val, t.cfg.head_chunk);
        var totals = [_]f64{ result.kl_sum, @floatFromInt(result.n_tokens) };
        try t.dp.allSumScalarsF64(&totals);
        if (totals[1] == 0 or !std.math.isFinite(totals[0])) return error.InvalidValidationLoss;
        return totals[0] / totals[1];
    }

    fn restore(t: Trainer, opt: anytype) !?Progress {
        var p: ?Progress = null;
        if (t.writer() and try exists(t.io, t.work.state)) {
            const m = try opt.loadState(t.io, t.work.state, t.params);
            const bytes = try cwd().readFileAlloc(t.io, t.work.meta, t.a, .limited(4096));
            defer t.a.free(bytes);
            const saved = try std.json.parseFromSliceLeaky(Progress, t.a, bytes, .{});
            if (saved.step != m.step or saved.epoch != m.epoch or saved.best != m.best_kl) return error.InvalidTuneCheckpoint;
            opt.steps = saved.updates;
            p = saved;
        }
        if (t.dp.world == 1) return p;
        const payload = try std.json.Stringify.valueAlloc(t.a, p, .{});
        defer t.a.free(payload);
        const shared = try t.dp.broadcastBytes(t.a, if (t.dp.rank == 0) payload else null);
        defer t.a.free(shared);
        const state = try std.json.parseFromSliceLeaky(?Progress, t.a, shared, .{}) orelse return null;
        opt.steps = state.updates;
        const slices = try t.a.alloc([]f32, t.params.len * 3);
        defer t.a.free(slices);
        for (t.params, opt.m, opt.v, 0..) |param, m, v, i| {
            slices[3 * i] = param.data;
            slices[3 * i + 1] = m.data;
            slices[3 * i + 2] = v.data;
        }
        try t.dp.broadcastF32Slices(slices);
        return state;
    }

    fn save(t: Trainer, opt: anytype, path: []const u8, p: Progress) !void {
        if (!t.writer()) return;
        const tmp = try std.fmt.allocPrint(t.a, "{s}.tmp", .{path});
        defer t.a.free(tmp);
        try opt.saveState(t.io, tmp, t.params, p.epoch, p.step, p.best);
        try cwd().rename(tmp, cwd(), path, t.io);
    }

    fn checkpoint(t: Trainer, opt: anytype, p: Progress) !void {
        if (!t.writer()) return;
        try t.save(opt, t.work.state, p);
        const bytes = try std.json.Stringify.valueAlloc(t.a, p, .{});
        defer t.a.free(bytes);
        try atomicWrite(t.a, t.io, t.work.meta, bytes);
    }

    fn gradient(t: Trainer, ids: []const usize, target: f32, grads: []Buf, names: []const []const u8, slices: []const []f32) !f64 {
        clear(grads);
        var totals = [_]f64{ 0, 0 };
        if (ids.len != 0) {
            var batch = try t.plan.loadBatch(t.plan.ptr, t.a, ids);
            defer batch.deinit(t.a);
            const r = try t.adapter.forwardLossAndGrads(t.params, batch.view, t.cfg.head_chunk, target, grads);
            if (r.n_tokens > 0) {
                totals[1] = @floatFromInt(r.n_tokens);
                totals[0] = r.mean_kl * totals[1];
            }
        }
        if (t.dp.world > 1) try reduceGradients(t.dp, &totals, names, slices);
        if (totals[1] == 0) return error.EmptyTuneStep;
        if (!std.math.isFinite(totals[0])) return error.NonfiniteTrainingLoss;
        return totals[0] / totals[1];
    }

    fn train(t: Trainer, opt: anytype, json: []const u8) !void {
        const cfg = t.cfg;
        const a = t.a;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        const n = t.plan.windowCount(t.plan.ptr);
        const end = n - cfg.val_windows;
        const val = try batches(tmp, t.plan, end, n, cfg.eval_batch_tokens, null);
        var local: usize = 0;
        for (val) |ids| {
            const part = localIds(ids, t.dp);
            if (part.len > 0) {
                val[local] = part;
                local += 1;
            }
        }
        const specs = t.adapter.paramSpecs();
        const grads = try buffers(a, specs);
        defer types.freeParamBufs(a, grads);
        const names = try tmp.alloc([]const u8, specs.len);
        const slices = try tmp.alloc([]f32, specs.len);
        for (specs, grads, 0..) |spec, g, i| {
            names[i] = spec.tensor_name;
            slices[i] = g.data;
        }
        var p = try t.restore(opt) orelse blk: {
            const initial = Progress{ .target = cfg.cotangent_target, .best = try t.evaluate(val[0..local]) };
            try t.checkpoint(opt, initial);
            break :blk initial;
        };
        if (p.epoch > cfg.epochs) return error.InvalidResumeEpoch;
        while (p.epoch < cfg.epochs) {
            var epoch = std.heap.ArenaAllocator.init(a);
            defer epoch.deinit();
            const order = try batches(epoch.allocator(), t.plan, 0, end, cfg.batch_tokens, cfg.seed +% p.epoch);
            const total = std.math.cast(u32, if (cfg.max_steps == 0) order.len else @min(cfg.max_steps, order.len)) orelse return error.TooManyTuneSteps;
            if (p.step > total) return error.InvalidTuneCheckpoint;
            while (p.step < total) {
                const ids = localIds(order[p.step], t.dp);
                const loss = try t.gradient(ids, p.target, grads, names, slices);
                const scale = optim.lrScale(cfg.lr_schedule, p.step, total);
                const outcome = opt.applyStep(t.params, grads, cfg, scale);
                if (outcome.nonfinite_units != 0) {
                    p.target *= 0.5;
                    if (p.target == 0) return error.CotangentUnderflow;
                    log("{d} units overflowed, target now {d}", .{ outcome.nonfinite_units, p.target });
                } else if (!outcome.applied) return error.TuneStepNotApplied;
                p.step += 1;
                p.updates = opt.steps;
                if (t.dp.rank == 0) log("epoch {d} step {d}/{d} KL {d}", .{ p.epoch + 1, p.step, total, loss });
                const interval: u64 = cfg.evals_per_epoch;
                const score = p.step * interval / total != (p.step - 1) * interval / total;
                if (score) {
                    const kl = try t.evaluate(val[0..local]);
                    if (kl < p.best) {
                        p.best = kl;
                        p.accepted = true;
                        try t.save(opt, t.work.best, p);
                    } else if (!p.accepted and (p.scored == null or kl < p.scored.?)) {
                        try t.save(opt, t.work.scored, p);
                    }
                    p.scored = @min(p.scored orelse kl, kl);
                    if (t.dp.rank == 0) log("held-out KL {d}, best {d}", .{ kl, p.best });
                }
                const pause = (t.writer() and try exists(t.io, t.work.pause)) or (cfg.min_free_gb > 0 and freeGiB() < cfg.min_free_gb);
                var votes = [_]u64{@intFromBool(pause)};
                try t.dp.allSumU64Slice(&votes);
                if (votes[0] != 0 or (p.step < total and (score or (cfg.checkpoint_every > 0 and p.step % cfg.checkpoint_every == 0)))) try t.checkpoint(opt, p);
                if (votes[0] != 0) return error.TunePaused;
            }
            p.epoch += 1;
            p.step = 0;
            try t.checkpoint(opt, p);
        }
        try t.save(opt, t.work.final, p);
        try t.dp.barrier();
        if (t.dp.rank != 0) return;
        try report(a, t.io, cfg, p);
        if (cfg.out_dir.len != 0) {
            const path = try selected(t.work, p, cfg.export_which);
            if (!std.mem.eql(u8, path, t.work.final)) _ = try opt.loadState(t.io, path, t.params);
            try exportPack(a, t.io, cfg, t.adapter, t.params, json);
        }
    }
};

fn selected(w: Work, p: Progress, which: types.ExportWhich) ![]const u8 {
    return switch (which) {
        .auto => if (p.accepted) w.best else w.final,
        .best => if (p.accepted) w.best else error.NoImprovedCheckpoint,
        .best_scored => if (p.scored == null) error.NoScoredCheckpoint else if (p.accepted) w.best else w.scored,
        .final => w.final,
    };
}

fn write(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, json: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const work = try Work.init(tmp, cfg.work_dir);
    const manifest_data = try std.json.parseFromSliceLeaky(Manifest, tmp, json, .{});
    const specs = adapter.paramSpecs();
    if (!std.mem.eql(u8, manifest_data.identity.params_sha256, &digest(try std.json.Stringify.valueAlloc(tmp, specs, .{})))) return error.TuneWorkMismatch;
    const params = try adapter.initParams(a);
    defer types.freeParamBufs(a, params);
    var opt = try optim.Optimizer.init(a, specs, manifest_data.policy.weight_decay);
    defer opt.deinit();
    const bytes = try cwd().readFileAlloc(io, work.meta, tmp, .limited(4096));
    const p = try std.json.parseFromSliceLeaky(Progress, tmp, bytes, .{});
    const path = try selected(work, p, cfg.export_which);
    const loaded = try opt.loadState(io, path, params);
    if (std.mem.eql(u8, path, work.final) and (loaded.epoch != p.epoch or loaded.step != p.step)) return error.InvalidTuneCheckpoint;
    if (std.mem.eql(u8, path, work.best) and loaded.best_kl != p.best) return error.InvalidTuneCheckpoint;
    try exportPack(a, io, cfg, adapter, params, json);
    try report(a, io, cfg, .{ .checkpoint = std.fs.path.basename(path), .out = cfg.out_dir });
}

fn exportPack(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, params: []Buf, json: []const u8) !void {
    if (cfg.out_dir.len == 0 or try exists(io, cfg.out_dir)) return error.InvalidTuneOutput;
    const patches = try adapter.buildStoredPatches(a, params);
    defer types.freeOwnedPatches(a, patches);
    const names = try a.alloc([]const u8, patches.len);
    defer a.free(names);
    for (patches, names) |patch, *name| name.* = patch.tensor_name;
    _ = try exporter.writeTunedPack(a, io, cfg.pack_dir, cfg.out_dir, patches, json);
    _ = try exporter.verifyTunedPack(a, io, cfg.pack_dir, cfg.out_dir, names);
}

// Scalar SGD and a tiny checkpoint exercise the driver independently of Adam and safetensors.
const TestOptimizer = struct {
    steps: u32 = 0,
    m: []Buf = &.{},
    v: []Buf = &.{},
    const Record = struct { epoch: u32, step: u32, best_kl: f64, steps: u32, x: f32 };
    fn applyStep(self: *TestOptimizer, params: []Buf, grads: []Buf, cfg: *const Config, scale: f32) optim.StepOutcome {
        const g = grads[0].data[0];
        if (!std.math.isFinite(g)) return .{ .applied = false, .nonfinite_units = 1 };
        params[0].data[0] -= cfg.lr * scale * g;
        self.steps += 1;
        return .{ .applied = true, .nonfinite_units = 0 };
    }
    fn saveState(self: *TestOptimizer, io: std.Io, path: []const u8, params: []Buf, epoch: u32, step: u32, best: f64) !void {
        const raw = try std.json.Stringify.valueAlloc(std.testing.allocator, Record{ .epoch = epoch, .step = step, .best_kl = best, .steps = self.steps, .x = params[0].data[0] }, .{});
        defer std.testing.allocator.free(raw);
        try cwd().writeFile(io, .{ .sub_path = path, .data = raw });
    }
    fn loadState(self: *TestOptimizer, io: std.Io, path: []const u8, params: []Buf) !Record {
        const raw = try cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1024));
        defer std.testing.allocator.free(raw);
        const r = try std.json.parseFromSliceLeaky(Record, std.testing.allocator, raw, .{});
        self.steps = r.steps;
        params[0].data[0] = r.x;
        return r;
    }
};

const SyntheticArch = struct {
    steps: usize = 0,
    losses: [8]f32 = @splat(0),
    targets: [8]f32 = @splat(0),
    weight: f32 = 0,
    const specs = [_]types.ParamSpec{.{ .unit_idx = 0, .key = "x", .tensor_name = "x", .group = .experts, .kind = .rel_f32, .shape = .{ 1, 0, 0, 0 }, .numel = 1 }};
    const table = types.ArchVTable{
        .deinit = noop,
        .hiddenDim = one,
        .numLayers = one,
        .numExperts = one,
        .numUnits = one,
        .paramSpecs = params,
        .initParams = init,
        .setCoverageWeights = set,
        .coveragePass = coverage,
        .evalLoss = eval,
        .forwardLossAndGrads = forward,
        .buildStoredPatches = patches,
        .preflight = preflight,
        .teacherHeadSha256 = head,
    };
    fn noop(_: *anyopaque) void {}
    fn one(_: *anyopaque) usize {
        return 1;
    }
    fn head(_: *anyopaque) [32]u8 {
        return @splat(0);
    }
    fn params(_: *anyopaque) []const types.ParamSpec {
        return &specs;
    }
    fn init(_: *anyopaque, a: std.mem.Allocator) ![]types.ParamBuf {
        const p = try a.alloc(types.ParamBuf, 1);
        errdefer a.free(p);
        p[0].data = try a.dupe(f32, &.{0});
        return p;
    }
    fn set(ptr: *anyopaque, w: []const f32) !void {
        const self: *SyntheticArch = @ptrCast(@alignCast(ptr));
        self.weight = w[0];
    }
    fn coverage(_: *anyopaque, _: types.PlanRef, ids: []const usize, _: usize, _: usize) !types.CoverageResult {
        return .{ .counts = try std.testing.allocator.dupe(u64, &.{ids.len}), .n_layers = 1, .n_experts = 1, .train_kl = 0, .tokens_evaluated = ids.len };
    }
    fn eval(_: *anyopaque, p: []const types.ParamBuf, _: types.PlanRef, b: []const []const usize, _: usize) !types.EvalResult {
        try std.testing.expectEqualSlices(usize, &.{4}, b[0]);
        return .{ .kl_sum = @abs(p[0].data[0] - 0.5), .n_tokens = 1 };
    }
    fn forward(ptr: *anyopaque, p: []const types.ParamBuf, b: types.BatchView, _: usize, target: f32, g: []types.ParamBuf) !types.GradStepResult {
        const self: *SyntheticArch = @ptrCast(@alignCast(ptr));
        const x = p[0].data[0];
        self.losses[self.steps] = 1 - x;
        self.targets[self.steps] = target;
        self.steps += 1;
        g[0].data[0] = if (target > 32) std.math.inf(f32) else -1;
        return .{ .mean_kl = 1 - x, .n_tokens = b.tokens.len };
    }
    fn patches(_: *anyopaque, _: std.mem.Allocator, _: []const types.ParamBuf) ![]types.OwnedPatch {
        return error.UnexpectedExport;
    }
    fn preflight(_: *anyopaque, _: std.mem.Allocator, _: types.PlanRef, _: usize) !types.PreflightInfo {
        return .{ .n_layers = 1, .hidden_dim = 1, .tuned_tensors_in_pack = 1, .shards_rewritten_bytes = 4 };
    }
    fn count(_: *const anyopaque) usize {
        return 5;
    }
    fn length(_: *const anyopaque, _: usize) usize {
        return 1;
    }
    fn load(_: *const anyopaque, a: std.mem.Allocator, ids: []const usize) !types.OwnedBatch {
        const tokens = try a.alloc(u32, ids.len);
        errdefer a.free(tokens);
        const top = try a.alloc(u16, ids.len);
        @memset(tokens, 0);
        @memset(top, 0);
        return .{ .tokens_owned = tokens, .top_owned = top, .view = .{ .tokens = tokens, .teacher_top_bf16 = top, .hidden_dim = 1, .batch_size = ids.len, .seq_len = 1 } };
    }
    fn drive(self: *SyntheticArch, cfg: *const types.TuneConfig) !void {
        try runWithAdapter(std.testing.allocator, std.testing.io, cfg, .{ .ptr = self, .vtable = &table }, .{ .ptr = self, .loadBatch = load, .windowCount = count, .windowTokens = length });
    }
};

test "tune_host: synthetic gradients, overflow backoff and held-out selection" {
    var s = SyntheticArch{};
    const cfg = types.TuneConfig{ .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .coverage_stride = 2, .soft_coverage_tau = 4, .min_free_gb = 0 };
    try s.drive(&cfg);
    try std.testing.expectEqual(@as(f32, 0.5), s.weight);
    try std.testing.expectEqual(@as(usize, 4), s.steps);
    try std.testing.expectEqual(@as(f32, 32), s.targets[1]);
    try std.testing.expect(s.losses[3] < s.losses[2] and s.losses[2] < s.losses[1]);
}

test "tune_host: PAUSE stops after a step and guards work identity" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "PAUSE", .data = "" });
    var s = SyntheticArch{};
    var cfg = types.TuneConfig{ .work_dir = path, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
    try t.expectError(error.TunePaused, s.drive(&cfg));
    try t.expectEqual(@as(usize, 1), s.steps);
    try tmp.dir.deleteFile(t.io, "PAUSE");
    cfg.seed = 1;
    try t.expectError(error.TuneWorkMismatch, s.drive(&cfg));
    cfg.seed = 0;
    try s.drive(&cfg);
    try t.expectEqual(@as(usize, 4), s.steps);
    try t.expectEqual(@as(f32, 32), s.targets[1]);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const tmp_a = arena.allocator();
    const work = try Work.init(tmp_a, path);
    const data = try tmp.dir.readFileAlloc(t.io, "progress.json", tmp_a, .limited(4096));
    const progress = try std.json.parseFromSliceLeaky(Progress, tmp_a, data, .{});
    const raw = try tmp.dir.readFileAlloc(t.io, "run.json", tmp_a, .limited(1 << 20));
    const m = try std.json.parseFromSliceLeaky(Manifest, tmp_a, raw, .{});
    try t.expectEqualStrings(raw, try Manifest.encode(tmp_a, m.identity, m.policy));
    var opt = TestOptimizer{};
    const params = try SyntheticArch.init(&s, tmp_a);
    const best = try opt.loadState(t.io, try selected(work, progress, .auto), params);
    try t.expectEqual(@as(f32, 0.5), best.x);
    const final = try opt.loadState(t.io, try selected(work, progress, .final), params);
    try t.expectEqual(@as(f32, 0.75), final.x);
}

test "tune_host: preflight, gradient ladder and invalid probe index" {
    const t = std.testing;
    var s = SyntheticArch{};
    try s.drive(&.{ .mode = .preflight });
    try t.expectEqual(@as(usize, 0), s.steps);
    try t.expectError(error.InvalidProbeWindow, s.drive(&.{ .mode = .probe, .probe_window = 5 }));
    try s.drive(&.{ .mode = .probe, .probe_window = 3 });
    try t.expectEqualSlices(f32, &.{ 65536, 4096, 256, 16, 1 }, s.targets[0..s.steps]);
}

test "tune_host: unsupported source refused before opening plan" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"unknown\"}" });
    try t.expectError(error.UnsupportedTuneArchitecture, run(t.allocator, t.io, &.{ .source_dir = path }));
}

test "tune_host: no improvement keeps final automatic and best-scored explicit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const w = try Work.init(arena.allocator(), "work");
    var p = Progress{ .target = 32, .best = 1 };
    try std.testing.expectError(error.NoScoredCheckpoint, selected(w, p, .best_scored));
    p.scored = 2;
    try std.testing.expectError(error.NoImprovedCheckpoint, selected(w, p, .best));
    try std.testing.expectEqualStrings(w.scored, try selected(w, p, .best_scored));
    try std.testing.expectEqualStrings(w.final, try selected(w, p, .auto));
}

test "tune_host: token-weighted DP includes empty ranks without NaN contamination" {
    const Peer = struct {
        fn allSumScalarsF64(_: @This(), totals: []f64) !void {
            totals[0] += 6;
            totals[1] += 2;
        }
        fn allSumF32Slices(_: @This(), names: []const []const u8, slices: []const []f32) !void {
            try std.testing.expectEqualStrings("x", names[0]);
            slices[0][0] += 8;
        }
    };
    var local = [_]f32{1};
    var totals = [_]f64{ 12, 4 };
    try reduceGradients(Peer{}, &totals, &.{"x"}, &.{&local});
    try std.testing.expectEqual(@as(f32, 2), local[0]);
    try std.testing.expectEqual(@as(f64, 3), totals[0] / totals[1]);
    local[0] = std.math.nan(f32);
    totals = .{ 0, 0 };
    try reduceGradients(Peer{}, &totals, &.{"x"}, &.{&local});
    try std.testing.expectEqual(@as(f32, 4), local[0]);
}
