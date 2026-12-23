//! Model-agnostic `bento tune` training loop, arch registry, and sub-modes (`run`/`preflight`/`probe`/`write`).
//! Owned exclusively by Slice 4 (`tune-driver-cli`).
const std = @import("std");
const expectError = @import("../core/test_expect.zig").expectError;
const types = @import("tune_types.zig");
const source = @import("../core/source.zig");

pub const ArchEntry = struct {
    arch: source.Arch,
    open: *const fn (a: std.mem.Allocator, io: std.Io, cfg: *const types.TuneConfig) anyerror!types.ArchAdapter,
};

/// Single-line per-architecture registration table.
pub const arch_registry = [_]ArchEntry{
    .{ .arch = .mistral5, .open = @import("tune_mistral5.zig").open },
    .{ .arch = .deepseek_v41, .open = @import("tune_dsv41.zig").open },
};

const shard = @import("../core/shard.zig");
const pack_io = @import("../core/pack.zig");
const Pool = @import("../core/pool.zig").Pool;
const host = @import("tensor_host");
const Plan = @import("tune_plan.zig").Plan;
const DpGroup = @import("tune_dp.zig").DpGroup;
const optim = @import("tune_optim.zig");
const tune_ops = @import("tune_ops.zig");
const exporter = @import("tune_export.zig");
const Allocator = std.mem.Allocator;
const Config = types.TuneConfig;
const Adapter = types.ArchAdapter;
const Ref = types.PlanRef;
const Buf = types.ParamBuf;
const Sha = std.crypto.hash.sha2.Sha256;
const cwd = std.Io.Dir.cwd;
const testing = @import("build_options").test_seams;

fn log(comptime fmt: []const u8, args: anytype) void {
    host.log.info("[tune] " ++ fmt ++ "\n", args);
}

fn report(a: Allocator, io: std.Io, cfg: *const Config, value: anytype) !void {
    if (cfg.dp_rank != 0) return;
    if (cfg.json_out.len != 0) {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        try validateJsonOut(arena.allocator(), io, cfg);
    }
    const json = try std.json.Stringify.valueAlloc(a, value, .{});
    defer a.free(json);
    log("{s}", .{json});
    if (cfg.json_out.len != 0) try atomicWrite(io, cfg.json_out, json);
}

fn digest(bytes: []const u8) [64]u8 {
    var hash: [32]u8 = undefined;
    Sha.hash(bytes, &hash, .{});
    return std.fmt.bytesToHex(hash, .lower);
}

fn hashFile(a: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) ![64]u8 {
    const f = try dir.openFile(io, name, .{});
    defer f.close(io);
    return hashPrefix(a, io, f, try f.length(io));
}

fn hashPrefix(a: Allocator, io: std.Io, f: std.Io.File, size: u64) ![64]u8 {
    var sha = Sha.init(.{});
    if (size > 0) {
        const chunk_len: usize = @intCast(@min(@as(u64, 4 << 20), size));
        const buf = try a.alloc(u8, chunk_len);
        defer a.free(buf);
        var offset: u64 = 0;
        while (offset < size) {
            const n = try f.readPositional(io, &.{buf[0..@min(buf.len, size - offset)]}, offset);
            if (n == 0) return error.FileTooShort;
            sha.update(buf[0..n]);
            offset += n;
        }
    }
    return std.fmt.bytesToHex(sha.finalResult(), .lower);
}

const PackHashes = struct {
    content: [64]u8,
    local: [64]u8,
};

fn packHashes(a: Allocator, io: std.Io, path: []const u8) !PackHashes {
    var dir = try cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var sha = Sha.init(.{});
    const native = try source.identifySourceDir(a, io, dir) == .mistral5;
    sha.update(&try hashFile(a, io, dir, if (native) "params.json" else "config.json"));
    sha.update(&try hashFile(a, io, dir, if (native) "consolidated.safetensors.index.json" else "model.safetensors.index.json"));
    if (hashFile(a, io, dir, "engram_token_map.json")) |engram_digest| {
        sha.update("engram_token_map.json:present:");
        sha.update(&engram_digest);
    } else |err| switch (err) {
        error.FileNotFound => sha.update("engram_token_map.json:absent"),
        else => return err,
    }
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
    std.mem.sortUnstable([]const u8, names.items, {}, struct {
        fn less(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.less);

    const shard_hashes = try tmp.alloc([64]u8, names.items.len);
    const shard_stats = try tmp.alloc(std.Io.File.Stat, names.items.len);
    const HashCtx = struct {
        a: Allocator,
        io: std.Io,
        dir: std.Io.Dir,
        names: []const []const u8,
        hashes: [][64]u8,
        stats: []std.Io.File.Stat,
        mu: std.c.pthread_mutex_t = .{},
        err: ?anyerror = null,

        fn run(self: *@This(), idx: usize) void {
            const name = self.names[idx];
            const stat = self.dir.statFile(self.io, name, .{}) catch |e| {
                self.recordErr(e);
                return;
            };
            const h = hashFile(self.a, self.io, self.dir, name) catch |e| {
                self.recordErr(e);
                return;
            };
            self.stats[idx] = stat;
            self.hashes[idx] = h;
        }

        fn recordErr(self: *@This(), e: anyerror) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.err == null) self.err = e;
        }
    };
    var hctx = HashCtx{
        .a = a,
        .io = io,
        .dir = dir,
        .names = names.items,
        .hashes = shard_hashes,
        .stats = shard_stats,
    };
    defer _ = std.c.pthread_mutex_destroy(&hctx.mu);
    const workers = @min(names.items.len, @min(@as(usize, 8), std.Thread.getCpuCount() catch 4));
    if (workers > 1) {
        if (Pool.init(a, workers - 1)) |pool| {
            defer pool.deinit();
            pool.run(names.items.len, &hctx, HashCtx.run);
        } else |_| {
            for (0..names.items.len) |i| hctx.run(i);
        }
    } else {
        for (0..names.items.len) |i| hctx.run(i);
    }
    if (hctx.err) |e| return e;

    for (names.items, shard_stats, shard_hashes) |name, stat, h| {
        sha.update(name);
        sha.update(&[_]u8{0});
        sha.update(std.mem.asBytes(&stat.size));
        sha.update(&h);
    }
    const content = std.fmt.bytesToHex(sha.finalResult(), .lower);
    var local_sha = Sha.init(.{});
    local_sha.update(&content);
    for (names.items, shard_stats) |name, stat| {
        local_sha.update(name);
        local_sha.update(&[_]u8{0});
        local_sha.update(std.mem.asBytes(&stat.size));
        local_sha.update(std.mem.asBytes(&stat.inode));
        local_sha.update(std.mem.asBytes(&stat.mtime.nanoseconds));
    }
    return .{ .content = content, .local = std.fmt.bytesToHex(local_sha.finalResult(), .lower) };
}

fn packHash(a: Allocator, io: std.Io, path: []const u8, local: bool) ![64]u8 {
    const h = try packHashes(a, io, path);
    return if (local) h.local else h.content;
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
    const hashes: ?PackHashes = if (cfg.pack_dir.len > 0 and (dp.world > 1 or dp.rank == 0)) try packHashes(a, io, cfg.pack_dir) else null;
    const pack = if (dp.world > 1 and hashes != null) hashes.?.content else empty;
    const top = if (real) |p| blk: {
        const last = p.windows[p.windows.len - 1];
        break :blk try hashPrefix(a, io, p.head, (last.token_offset + last.tokens) * p.hidden_dim * 2);
    } else std.fmt.bytesToHex(rows.finalResult(), .lower);
    const lengths = std.fmt.bytesToHex(if (real) |p| p.digest else windows.finalResult(), .lower);
    const head = std.fmt.bytesToHex(adapter.teacherHeadSha256(), .lower);
    const specs = digest(try std.json.Stringify.valueAlloc(tmp, adapter.paramSpecs(), .{}));
    var id = Manifest.Identity{ .pack = "", .source = "", .plan = "", .pack_sha256 = &pack, .teacher_rows_sha256 = &top, .windows_sha256 = &lengths, .teacher_head_sha256 = &head, .params_sha256 = &specs };
    if (dp.world > 1) try dp.checkEqualBytes(try Manifest.encode(tmp, id, policy));
    if (dp.rank != 0) return a.alloc(u8, 0);
    const local = if (hashes) |h| h.local else empty;
    id.pack_sha256 = &local;
    if (cfg.pack_dir.len > 0) id.pack = try cwd().realPathFileAlloc(io, cfg.pack_dir, tmp);
    if (cfg.source_dir.len > 0) id.source = try cwd().realPathFileAlloc(io, cfg.source_dir, tmp);
    if (cfg.plan_dir.len > 0) id.plan = try cwd().realPathFileAlloc(io, cfg.plan_dir, tmp);
    if (!cfg.eigen_swa) policy.epochs = 1; // A completed non-Eigen-SWA run may be extended with the same per-epoch schedule.
    return Manifest.encode(a, id, policy);
}

fn exists(io: std.Io, path: []const u8) !bool {
    cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

fn isGenSnapshotName(name: []const u8, prefix: []const u8) bool {
    const suffix = ".safetensors";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    if (!std.mem.endsWith(u8, name, suffix)) return false;
    if (name.len <= prefix.len + 1 + suffix.len) return false;
    if (name[prefix.len] != '.') return false;
    const digits = name[prefix.len + 1 .. name.len - suffix.len];
    if (digits.len == 0) return false;
    for (digits) |c| if (!std.ascii.isDigit(c)) return false;
    return true;
}

fn isReservedWorkFile(name: []const u8) bool {
    for ([_][]const u8{
        "run.json",
        "state.safetensors",
        "best.safetensors",
        "best-scored.safetensors",
        "eigen-swa.safetensors",
        "final.safetensors",
        "PAUSE",
        "progress.json",
    }) |reserved| {
        if (std.mem.eql(u8, name, reserved)) return true;
    }
    if (isGenSnapshotName(name, "best") or isGenSnapshotName(name, "best-scored")) return true;
    if (std.mem.endsWith(u8, name, ".tmp")) return true;
    return false;
}

fn validateJsonOutCandidate(a: Allocator, io: std.Io, cfg: *const Config, candidate: []const u8) !void {
    for ([_][]const u8{ cfg.pack_dir, cfg.source_dir, cfg.plan_dir, cfg.out_dir }) |other| {
        if (other.len == 0) continue;
        if (exporter.overlaps(candidate, try exporter.canonicalPath(a, io, other))) return error.OverlappingPacks;
    }
    if (cfg.work_dir.len != 0) {
        const work_canon = try exporter.canonicalPath(a, io, cfg.work_dir);
        if (std.mem.eql(u8, candidate, work_canon)) return error.InvalidTuneOutput;
        if (exporter.overlaps(work_canon, candidate)) {
            if (!std.mem.startsWith(u8, candidate, work_canon)) return error.InvalidTuneOutput;
            const parent = std.fs.path.dirname(candidate) orelse "";
            if (std.mem.eql(u8, parent, work_canon) and isReservedWorkFile(std.fs.path.basename(candidate))) {
                return error.InvalidTuneOutput;
            }
        }
    }
}

fn validateJsonOut(a: Allocator, io: std.Io, cfg: *const Config) !void {
    if (cfg.dp_rank != 0 or cfg.json_out.len == 0) return;
    const base = std.fs.path.basename(cfg.json_out);
    if (std.mem.endsWith(u8, cfg.json_out, "/") or base.len == 0 or std.mem.eql(u8, base, ".") or std.mem.eql(u8, base, "..")) {
        return error.InvalidTuneOutput;
    }
    // Validate BOTH the actual publication path (canonical parent + literal basename, so a symlink
    // inside pack/source/plan/out/work pointing outside cannot be replaced) AND the resolved target.
    const parent_canon = try exporter.canonicalPath(a, io, std.fs.path.dirname(cfg.json_out) orelse ".");
    const pub_path = try std.fs.path.join(a, &.{ parent_canon, base });
    const target = try exporter.canonicalPath(a, io, cfg.json_out);
    if (cwd().statFile(io, target, .{})) |stat| {
        if (stat.kind == .directory) return error.InvalidTuneOutput;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    try validateJsonOutCandidate(a, io, cfg, pub_path);
    try validateJsonOutCandidate(a, io, cfg, target);
}

const Work = struct {
    dir_path: []const u8,
    state: []const u8,
    best: []const u8,
    scored: []const u8,
    eigen_swa: []const u8,
    final: []const u8,
    pause: []const u8,
    meta: []const u8,
    run: []const u8,

    fn init(a: Allocator, path: []const u8) !Work {
        var w: Work = undefined;
        w.dir_path = try a.dupe(u8, path);
        inline for (.{ "state", "best", "scored", "eigen_swa", "final", "pause", "meta", "run" }, .{ "state.safetensors", "best.safetensors", "best-scored.safetensors", "eigen-swa.safetensors", "final.safetensors", "PAUSE", "progress.json", "run.json" }) |field, name| {
            @field(w, field) = try std.fs.path.join(a, &.{ path, name });
        }
        return w;
    }

    fn bestGenPath(w: Work, a: Allocator, gen: u32) ![]u8 {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "best.{d}.safetensors", .{gen});
        return std.fs.path.join(a, &.{ w.dir_path, name });
    }

    fn scoredGenPath(w: Work, a: Allocator, gen: u32) ![]u8 {
        var buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "best-scored.{d}.safetensors", .{gen});
        return std.fs.path.join(a, &.{ w.dir_path, name });
    }

    fn promoteKind(dir: std.Io.Dir, io: std.Io, prefix: []const u8, canonical: []const u8, gen: u32) !void {
        if (gen == 0) return;
        var name_buf: [64]u8 = undefined;
        const gen_name = try std.fmt.bufPrint(&name_buf, "{s}.{d}.safetensors", .{ prefix, gen });
        var renamed = false;
        if (dir.rename(gen_name, dir, canonical, io)) {
            renamed = true;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        var it = dir.iterate();
        var removed = false;
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (isGenSnapshotName(entry.name, prefix) and !std.mem.eql(u8, entry.name, gen_name)) {
                dir.deleteFile(io, entry.name) catch continue;
                removed = true;
            }
        }
        if (renamed or removed) try shard.fullSyncDir(dir);
    }

    fn publishSnapshots(w: Work, io: std.Io, p: Progress) !void {
        if (w.dir_path.len == 0 or (p.best_gen == 0 and p.scored_gen == 0)) return;
        var dir = try cwd().openDir(io, w.dir_path, .{ .iterate = true });
        defer dir.close(io);
        try promoteKind(dir, io, "best", "best.safetensors", p.best_gen);
        try promoteKind(dir, io, "best-scored", "best-scored.safetensors", p.scored_gen);
    }

    fn check(w: Work, a: Allocator, io: std.Io, path: []const u8, json: []const u8) !void {
        try host.io_util.makeDirPath(io, path);
        if (try exists(io, w.run)) {
            const old = try cwd().readFileAlloc(io, w.run, a, .limited(1 << 20));
            defer a.free(old);
            if (!std.mem.eql(u8, json, old)) return error.TuneWorkMismatch;
        } else {
            for ([_][]const u8{ w.state, w.meta, w.best, w.scored, w.eigen_swa, w.final }) |file| if (try exists(io, file)) return error.TuneWorkMismatch;
            var dir = try cwd().openDir(io, path, .{ .iterate = true });
            defer dir.close(io);
            var it = dir.iterate();
            while (try it.next(io)) |entry| {
                if ((std.mem.startsWith(u8, entry.name, "best.") or std.mem.startsWith(u8, entry.name, "best-scored.")) and
                    std.mem.endsWith(u8, entry.name, ".safetensors")) return error.TuneWorkMismatch;
            }
            try atomicWrite(io, w.run, json);
        }
    }
};

fn atomicWrite(io: std.Io, path: []const u8, data: []const u8) !void {
    const dir = try cwd().openDir(io, std.fs.path.dirname(path) orelse ".", .{});
    defer dir.close(io);
    try shard.writeAtomicSynced(io, dir, std.fs.path.basename(path), data);
}

fn workPath(a: Allocator, io: std.Io, cfg: *const Config) ![]const u8 {
    if (cfg.work_dir.len == 0) return "";
    const path = try exporter.canonicalPath(a, io, cfg.work_dir);
    for ([_][]const u8{ cfg.pack_dir, cfg.source_dir, cfg.plan_dir, cfg.out_dir }) |other| {
        if (other.len == 0) continue;
        if (exporter.overlaps(path, try exporter.canonicalPath(a, io, other))) return error.OverlappingPacks;
    }
    return path;
}

pub fn run(a: Allocator, io: std.Io, cfg: *const Config) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    try validateJsonOut(tmp, io, cfg);
    var saved: []const u8 = "";
    if (cfg.mode == .write) {
        if (cfg.dp_rank != 0) return;
        const work = try Work.init(tmp, try workPath(tmp, io, cfg));
        saved = try cwd().readFileAlloc(io, work.run, tmp, .limited(1 << 20));
        const m = try std.json.parseFromSliceLeaky(Manifest, tmp, saved, .{});
        if (!std.mem.eql(u8, saved, try Manifest.encode(tmp, m.identity, m.policy)) or
            !std.mem.eql(u8, m.identity.pack, try cwd().realPathFileAlloc(io, cfg.pack_dir, tmp)) or
            !std.mem.eql(u8, m.identity.pack_sha256, &try packHash(a, io, cfg.pack_dir, true))) return error.TuneWorkMismatch;
    }
    var dir = try cwd().openDir(io, if (cfg.mode == .write) cfg.pack_dir else cfg.source_dir, .{ .iterate = true });
    defer dir.close(io);
    const arch = source.identifySourceDir(a, io, dir) catch |err| switch (err) {
        error.ArchitectureUnsupported => return error.UnsupportedTuneArchitecture,
        else => return err,
    };
    const pending: ?PendingExport = inline for (arch_registry) |entry| {
        if (arch == entry.arch) {
            if (cfg.mode == .write) return write(a, io, cfg, saved);
            const adapter = try entry.open(a, io, cfg);
            defer adapter.deinit();
            var plan = try Plan.openWithDim(a, io, cfg.plan_dir, adapter.hiddenDim());
            defer plan.deinit();
            break try drive(a, io, tmp, cfg, adapter, plan.planRef(), &plan);
        }
    } else {
        log("unsupported architecture {s}", .{@tagName(arch)});
        return error.UnsupportedTuneArchitecture;
    };
    // Adapter + resident Metal codes + optimizer states are freed before shard export.
    if (pending) |ex| try exportPack(a, io, cfg, ex.work, ex.progress, ex.json);
}

const PendingExport = struct {
    work: Work,
    progress: Progress,
    json: []const u8,
};

pub fn runWithAdapter(a: Allocator, io: std.Io, cfg: *const Config, adapter: Adapter, plan_ref: Ref) !void {
    if (cfg.mode == .write) return run(a, io, cfg);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    try validateJsonOut(arena.allocator(), io, cfg);
    if (try drive(a, io, arena.allocator(), cfg, adapter, plan_ref, null)) |ex| {
        try exportPack(a, io, cfg, ex.work, ex.progress, ex.json);
    }
}

fn drive(a: Allocator, io: std.Io, export_a: Allocator, cfg: *const Config, adapter: Adapter, plan: Ref, real: ?*const Plan) !?PendingExport {
    switch (cfg.mode) {
        .preflight => {
            try report(a, io, cfg, try adapter.preflight(a, plan, cfg.val_windows));
            return null;
        },
        .probe => {
            try probe(a, io, cfg, adapter, plan);
            return null;
        },
        .write => unreachable,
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
    const path = if (dp.rank == 0) try workPath(tmp, io, cfg) else "";
    if (cfg.out_dir.len != 0 and dp.rank == 0 and (cfg.work_dir.len == 0 or try exists(io, cfg.out_dir))) return error.InvalidTuneOutput;
    const work = try Work.init(tmp, path);
    const json = if (dp.world == 1 and cfg.work_dir.len == 0) try a.alloc(u8, 0) else try manifest(a, io, cfg, adapter, plan, real, &dp);
    defer a.free(json);
    if (dp.rank == 0 and cfg.work_dir.len != 0) try work.check(a, io, path, json);
    try dp.barrier();
    const weights = try coverageWeights(a, cfg, adapter, plan, n - cfg.val_windows, &dp);
    defer a.free(weights);
    try adapter.setCoverageWeights(weights);
    const gpu_ops: ?*tune_ops.Ops = if (adapter.gpuOps()) |ptr| @ptrCast(@alignCast(ptr)) else null;
    var p_slab: ?tune_ops.ParamSlab = null;
    defer if (p_slab) |*s| s.deinit();
    var owned_params: ?[]Buf = null;
    defer if (owned_params) |op| types.freeParamBufs(a, op);
    const params: []Buf = if (gpu_ops != null) blk: {
        p_slab = try tune_ops.ParamSlab.init(a, gpu_ops, adapter.paramSpecs());
        if (adapter.vtable.initParamsInto != null) {
            try adapter.initParamsInto(p_slab.?.bufs);
        } else {
            const tmp_params = try adapter.initParams(a);
            defer types.freeParamBufs(a, tmp_params);
            for (p_slab.?.bufs, tmp_params) |dst, src| @memcpy(dst.data, src.data);
        }
        break :blk p_slab.?.bufs;
    } else blk: {
        owned_params = try adapter.initParams(a);
        break :blk owned_params.?;
    };
    var trainer = Trainer{
        .a = a,
        .io = io,
        .cfg = cfg,
        .adapter = adapter,
        .plan = plan,
        .real_plan = real,
        .dp = &dp,
        .work = work,
        .params = params,
        .ops = gpu_ops,
    };
    var opt = try optim.Optimizer.initWithOptions(a, adapter.paramSpecs(), cfg.weight_decay, gpu_ops, cfg.eigen_swa);
    defer opt.deinit();
    const p = (try trainer.train(&opt, json)) orelse return null;
    return .{
        .work = try Work.init(export_a, path),
        .progress = p,
        .json = try export_a.dupe(u8, json),
    };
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
fn batches(a: Allocator, plan: Ref, start: usize, end: usize, budget: usize, seed: ?u64, rank: usize, world: usize) ![][]usize {
    return batchesOpts(a, plan, start, end, budget, seed, rank, world, false);
}

fn batchesOpts(a: Allocator, plan: Ref, start: usize, end: usize, budget: usize, seed: ?u64, rank: usize, world: usize, ragged: bool) ![][]usize {
    const ids = try a.alloc(usize, std.math.divCeil(usize, (end - start) -| rank, world) catch unreachable);
    for (ids, 0..) |*id, i| id.* = start + rank + i * world;
    std.mem.sortUnstable(usize, ids, plan, struct {
        fn less(p: Ref, x: usize, y: usize) bool {
            const tx = p.windowTokens(p.ptr, x);
            const ty = p.windowTokens(p.ptr, y);
            return if (tx != ty) tx < ty else x < y;
        }
    }.less);
    var rng = std.Random.DefaultPrng.init(seed orelse 0);
    var list: std.ArrayList([]usize) = .empty;
    var pos: usize = 0;
    if (ragged) {
        // Greedily pack adjacent length-sorted windows into saturated token-budget super-batches.
        while (pos < ids.len) {
            const first_len = plan.windowTokens(plan.ptr, ids[pos]);
            if (first_len == 0) return error.EmptyTuneWindow;
            var batch_tok: usize = first_len;
            var next = pos + 1;
            while (next < ids.len) {
                const wl = plan.windowTokens(plan.ptr, ids[next]);
                if (wl == 0) return error.EmptyTuneWindow;
                if (batch_tok +| wl > budget) break;
                batch_tok += wl;
                next += 1;
            }
            try list.append(a, ids[pos..next]);
            pos = next;
        }
    } else {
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
    }
    if (seed != null) rng.random().shuffle([]usize, list.items);
    return list.items;
}

fn schemaKey(a: Allocator, spec: types.ParamSpec) ![]const u8 {
    return std.fmt.allocPrint(a, "{d}.{s}", .{ spec.unit_idx, spec.key });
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

const VmStatistics64 = extern struct {
    free_count: u32 = 0,
    active_count: u32 = 0,
    inactive_count: u32 = 0,
    wire_count: u32 = 0,
    zero_fill_count: u64 = 0,
    reactivations: u64 = 0,
    pageins: u64 = 0,
    pageouts: u64 = 0,
    faults: u64 = 0,
    cow_faults: u64 = 0,
    lookups: u64 = 0,
    hits: u64 = 0,
    purges: u64 = 0,
    purgeable_count: u32 = 0,
    speculative_count: u32 = 0,
    decompressions: u64 = 0,
    compressions: u64 = 0,
    swapins: u64 = 0,
    swapouts: u64 = 0,
    compressor_page_count: u32 = 0,
    throttled_count: u32 = 0,
    external_page_count: u32 = 0,
    internal_page_count: u32 = 0,
    total_uncompressed_pages_in_compressor: u64 = 0,
    swapped_count: u64 = 0,
};

fn freeGiB() f64 {
    const port = mach_host_self();
    defer _ = std.c.mach_port_deallocate(std.c.mach_task_self(), port);
    var page: usize = 0;
    var stats: VmStatistics64 = .{};
    var count: u32 = @sizeOf(VmStatistics64) / @sizeOf(u32);
    if (host_page_size(port, &page) != 0 or host_statistics64(port, 4, @ptrCast(&stats), &count) != 0 or count < 3) return 0;
    // Include reclaimable file-backed cache (external_page_count) and purgeable pages without double-counting inactive.
    const ext_count: u32 = (@offsetOf(VmStatistics64, "external_page_count") + @sizeOf(u32)) / @sizeOf(u32);
    const reclaimable: u64 = if (count >= ext_count)
        @as(u64, stats.free_count) + @max(@as(u64, stats.inactive_count), @as(u64, stats.external_page_count)) + @as(u64, stats.purgeable_count)
    else
        @as(u64, stats.free_count) + @as(u64, stats.inactive_count);
    return @as(f64, @floatFromInt(reclaimable * page)) / (1 << 30);
}

const Progress = optim.Progress;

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

fn elapsedS(io: std.Io, then: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(then.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) * 1e-9;
}

/// 2-slot ping-pong background prefetcher for `Plan` batches (overlaps next-step disk I/O + alloc with GPU).
const BatchPrefetcher = struct {
    const Slot = struct {
        tokens: []u32 = &.{},
        top: []u16 = &.{},
        win_lens: []usize = &.{},
    };
    a: Allocator,
    plan: *const Plan,
    ragged: bool = false,
    slots: [2]Slot = .{ .{}, .{} },
    next_slot: usize = 0,
    ids_buf: []usize = &.{},
    ids_len: usize = 0,
    thread: ?std.Thread = null,
    result_view: ?types.BatchView = null,
    result_err: ?anyerror = null,
    active: bool = false,

    fn init(a: Allocator, plan: *const Plan, ragged: bool) BatchPrefetcher {
        return .{ .a = a, .plan = plan, .ragged = ragged };
    }

    fn deinit(self: *BatchPrefetcher) void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        for (&self.slots) |*s| {
            if (s.tokens.len > 0) self.a.free(s.tokens);
            if (s.top.len > 0) self.a.free(s.top);
            if (s.win_lens.len > 0) self.a.free(s.win_lens);
            s.* = .{};
        }
        if (self.ids_buf.len > 0) {
            self.a.free(self.ids_buf);
            self.ids_buf = &.{};
        }
        self.active = false;
    }

    fn worker(self: *BatchPrefetcher) void {
        const slot = &self.slots[self.next_slot];
        if (self.ids_len == 0) {
            self.result_view = null;
            return;
        }
        const loaded = if (self.ragged)
            self.plan.loadBatchIntoRagged(self.a, self.ids_buf[0..self.ids_len], &slot.tokens, &slot.top, &slot.win_lens)
        else
            self.plan.loadBatchInto(self.a, self.ids_buf[0..self.ids_len], &slot.tokens, &slot.top);
        self.result_view = loaded catch |err| {
            self.result_err = err;
            return;
        };
    }

    fn start(self: *BatchPrefetcher, step_order: []const usize, dp: *const DpGroup) !void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        self.result_view = null;
        self.result_err = null;
        // Extract local rank window ids without mutating `step_order`.
        var count: usize = 0;
        var i: usize = dp.rank;
        while (i < step_order.len) : (i += dp.world) count += 1;
        if (self.ids_buf.len < count) {
            const next = try self.a.alloc(usize, count);
            if (self.ids_buf.len > 0) self.a.free(self.ids_buf);
            self.ids_buf = next;
        }
        var n: usize = 0;
        i = dp.rank;
        while (i < step_order.len) : (i += dp.world) {
            self.ids_buf[n] = step_order[i];
            n += 1;
        }
        self.ids_len = n;
        self.active = true;
        if (n == 0) return;
        self.thread = std.Thread.spawn(.{}, worker, .{self}) catch null;
        if (self.thread == null) self.worker();
    }

    fn take(self: *BatchPrefetcher) !?types.BatchView {
        if (!self.active) return null;
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        self.active = false;
        if (self.result_err) |err| {
            self.result_err = null;
            return err;
        }
        const view = self.result_view;
        self.result_view = null;
        self.next_slot ^= 1;
        return view;
    }
};

/// Zero-copy background checkpoint writer overlapped with next step's GPU forward/backward.
/// Safe because `params`, `opt.m`, `opt.v`, and `opt.ema` are strictly read-only until `wait()` before `opt.applyStep`.
const AsyncCheckpoint = struct {
    a: Allocator,
    io: std.Io,
    work: Work,
    opt: *const optim.Optimizer,
    params: []const Buf,
    run_hash: ?[64]u8 = null,
    progress: Progress = undefined,
    thread: ?std.Thread = null,
    err: ?anyerror = null,

    fn worker(self: *AsyncCheckpoint) void {
        self.runSync() catch |e| {
            self.err = e;
        };
    }

    fn runSync(self: *AsyncCheckpoint) !void {
        const rh: ?[]const u8 = if (self.run_hash) |*h| h[0..] else null;
        try self.opt.saveCheckpoint(self.io, self.work.state, self.params, self.progress, rh);
        const bytes = try std.json.Stringify.valueAlloc(self.a, self.progress, .{});
        defer self.a.free(bytes);
        try atomicWrite(self.io, self.work.meta, bytes);
        try self.work.publishSnapshots(self.io, self.progress);
    }

    fn launch(self: *AsyncCheckpoint, p: Progress) !void {
        try self.wait();
        self.progress = p;
        self.err = null;
        self.thread = std.Thread.spawn(.{}, worker, .{self}) catch null;
        if (self.thread == null) try self.runSync();
    }

    fn wait(self: *AsyncCheckpoint) !void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        if (self.err) |e| {
            self.err = null;
            return e;
        }
    }

    fn deinit(self: *AsyncCheckpoint) void {
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
    }
};

const GradStepInfo = struct {
    loss: f64,
    zero_s: f64 = 0,
    load_s: f64 = 0,
    dp_s: f64 = 0,
    stage: types.StageTimes = .{},
};

const Trainer = struct {
    a: Allocator,
    io: std.Io,
    cfg: *const Config,
    adapter: Adapter,
    plan: Ref,
    real_plan: ?*const Plan = null,
    dp: *DpGroup,
    work: Work,
    params: []Buf,
    ops: ?*tune_ops.Ops = null,
    test_fail_checkpoint_step: ?u32 = null,

    fn writer(t: Trainer) bool {
        return t.dp.rank == 0 and t.cfg.work_dir.len != 0;
    }

    fn evaluate(t: Trainer, val: []const []const usize) !f64 {
        return t.evaluateParams(t.params, val);
    }

    fn evaluateParams(t: Trainer, eval_params: []const Buf, val: []const []const usize) !f64 {
        const result = if (val.len == 0) types.EvalResult{ .kl_sum = 0, .n_tokens = 0 } else try t.adapter.evalLoss(eval_params, t.plan, val, t.cfg.head_chunk);
        var totals = [_]f64{ result.kl_sum, @floatFromInt(result.n_tokens) };
        try t.dp.allSumScalarsF64(&totals);
        if (totals[1] == 0 or !std.math.isFinite(totals[0])) return error.InvalidValidationLoss;
        return totals[0] / totals[1];
    }

    /// DP-lockstep candidate evaluation: converts local numerical/folding candidate failures into a NaN
    /// contribution before `allSumScalarsF64` so all ranks observe `error.InvalidValidationLoss` without deadlocking.
    fn evaluateCandidate(t: Trainer, eval_params: []const Buf, val: []const []const usize) !f64 {
        const result: types.EvalResult = if (val.len == 0)
            .{ .kl_sum = 0, .n_tokens = 0 }
        else
            t.adapter.evalLoss(eval_params, t.plan, val, t.cfg.head_chunk) catch |err| switch (err) {
                error.NonfiniteTrainingLoss,
                error.NonFiniteLoss,
                error.InvalidRouter,
                error.NonFiniteParameter,
                error.FoldSignOrZeroCorrupt,
                error.FoldNonFinite,
                => .{ .kl_sum = std.math.nan(f64), .n_tokens = 1 },
                else => return err,
            };
        var totals = [_]f64{ result.kl_sum, @floatFromInt(result.n_tokens) };
        try t.dp.allSumScalarsF64(&totals);
        if (totals[1] == 0 or !std.math.isFinite(totals[0])) return error.InvalidValidationLoss;
        return totals[0] / totals[1];
    }

    fn restore(t: Trainer, opt: *optim.Optimizer, run_hash: ?[]const u8) !?Progress {
        var p: ?Progress = null;
        if (t.writer() and try exists(t.io, t.work.state)) {
            const m = try opt.loadState(t.io, t.work.state, t.params, run_hash);
            const saved = m.progress orelse try legacyProgress(t.a, t.io, t.work);
            if (saved.step != m.step or saved.epoch != m.epoch or saved.best != m.best_kl) return error.InvalidTuneCheckpoint;
            try t.work.publishSnapshots(t.io, saved);
            opt.steps = saved.updates;
            opt.ema_steps = saved.ema_steps;
            p = saved;
        } else if (t.writer() and try exists(t.io, t.work.meta)) return error.InvalidTuneCheckpoint;
        if (t.dp.world == 1) return p;
        const payload = try std.json.Stringify.valueAlloc(t.a, p, .{});
        defer t.a.free(payload);
        const shared = try t.dp.broadcastBytes(t.a, if (t.dp.rank == 0) payload else null);
        defer t.a.free(shared);
        const state = try std.json.parseFromSliceLeaky(?Progress, t.a, shared, .{}) orelse return null;
        opt.steps = state.updates;
        opt.ema_steps = state.ema_steps;
        const fields: usize = if (opt.ema != null) 4 else 3;
        const slices = try t.a.alloc([]f32, t.params.len * fields);
        defer t.a.free(slices);
        for (t.params, opt.m, opt.v, 0..) |param, m, v, i| {
            slices[fields * i] = param.data;
            slices[fields * i + 1] = m.data;
            slices[fields * i + 2] = v.data;
            if (opt.ema) |ema| slices[fields * i + 3] = ema[i].data;
        }
        try t.dp.broadcastF32Slices(slices);
        return state;
    }

    // Store folded tensors while the adapter and its coverage mask are still available.
    fn snapshot(t: Trainer, path: []const u8, p: Progress, json: []const u8, kind: ?[]const u8) !void {
        return t.snapshotParams(path, t.params, p, json, kind);
    }

    fn snapshotParams(t: Trainer, path: []const u8, snap_params: []const Buf, p: Progress, json: []const u8, kind: ?[]const u8) !void {
        if (!t.writer()) return;
        const patches = try t.adapter.buildStoredPatches(t.a, snap_params);
        defer types.freeOwnedPatches(t.a, patches);
        var builder = pack_io.ShardBuilder.init(t.a);
        defer builder.deinit();
        for (patches) |patch| try builder.add(patch.tensor_name, patch.dtype, patch.shape[0..patch.ndim], patch.bytes);
        try p.flushWithKind(t.io, path, &builder, &digest(json), kind);
    }

    fn checkpoint(t: Trainer, opt: *optim.Optimizer, p: Progress, run_hash: ?[]const u8) !void {
        if (!t.writer()) return;
        if (testing and t.test_fail_checkpoint_step != null and p.step == t.test_fail_checkpoint_step.?) {
            return error.InjectedCheckpointFailure;
        }
        try opt.saveCheckpoint(t.io, t.work.state, t.params, p, run_hash);
        const bytes = try std.json.Stringify.valueAlloc(t.a, p, .{});
        defer t.a.free(bytes);
        try atomicWrite(t.io, t.work.meta, bytes);
        try t.work.publishSnapshots(t.io, p);
    }

    fn gradient(
        t: Trainer,
        ids: []const usize,
        prefetched: ?types.BatchView,
        target: f32,
        grads: []Buf,
        g_slab: ?*tune_ops.ParamSlab,
        names: []const []const u8,
        slices: []const []f32,
    ) !GradStepInfo {
        var info: GradStepInfo = .{ .loss = 0 };
        const t_z0 = std.Io.Timestamp.now(t.io, .awake);
        // When using GPU ParamSlab with a non-empty batch, forwardLossAndGrads clears grads on GPU in 1.7ms.
        if (g_slab) |slab| {
            if (ids.len == 0 and prefetched == null) try slab.zero();
        } else {
            clear(grads);
        }
        info.zero_s = elapsedS(t.io, t_z0);
        var totals = [_]f64{ 0, 0 };
        if (prefetched) |view| {
            const r = try t.adapter.forwardLossAndGrads(t.params, view, t.cfg.head_chunk, target, grads);
            info.stage = r.stage;
            if (r.n_tokens > 0) {
                totals[1] = @floatFromInt(r.n_tokens);
                totals[0] = r.mean_kl * totals[1];
            }
        } else if (ids.len != 0) {
            const t_l0 = std.Io.Timestamp.now(t.io, .awake);
            var batch = if (t.adapter.vtable.supports_ragged_batches and t.plan.loadBatchRagged != null)
                try t.plan.loadBatchRagged.?(t.plan.ptr, t.a, ids)
            else
                try t.plan.loadBatch(t.plan.ptr, t.a, ids);
            defer batch.deinit(t.a);
            info.load_s = elapsedS(t.io, t_l0);
            const r = try t.adapter.forwardLossAndGrads(t.params, batch.view, t.cfg.head_chunk, target, grads);
            info.stage = r.stage;
            if (r.n_tokens > 0) {
                totals[1] = @floatFromInt(r.n_tokens);
                totals[0] = r.mean_kl * totals[1];
            }
        }
        if (t.dp.world > 1) {
            const t_d0 = std.Io.Timestamp.now(t.io, .awake);
            try reduceGradients(t.dp, &totals, names, slices);
            info.dp_s = elapsedS(t.io, t_d0);
        }
        if (totals[1] == 0) return error.EmptyTuneStep;
        if (!std.math.isFinite(totals[0])) return error.NonfiniteTrainingLoss;
        info.loss = totals[0] / totals[1];
        return info;
    }

    fn train(t: Trainer, opt: *optim.Optimizer, json: []const u8) !?Progress {
        const cfg = t.cfg;
        const a = t.a;
        const prof_enabled = std.c.getenv("SUSHI_TUNE_PROFILE") != null;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        const n = t.plan.windowCount(t.plan.ptr);
        const end = n - cfg.val_windows;
        const ragged = t.adapter.vtable.supports_ragged_batches;
        const val = try batchesOpts(tmp, t.plan, end, n, cfg.eval_batch_tokens, null, t.dp.rank, t.dp.world, ragged);
        const specs = t.adapter.paramSpecs();
        var g_slab: ?tune_ops.ParamSlab = null;
        defer if (g_slab) |*s| s.deinit();
        var owned_grads: ?[]Buf = null;
        defer if (owned_grads) |og| types.freeParamBufs(a, og);
        const grads: []Buf = if (t.ops != null) blk: {
            g_slab = try tune_ops.ParamSlab.init(a, t.ops, specs);
            break :blk g_slab.?.bufs;
        } else blk: {
            owned_grads = try buffers(a, specs);
            break :blk owned_grads.?;
        };
        const names = try tmp.alloc([]const u8, specs.len);
        const slices = try tmp.alloc([]f32, specs.len);
        for (specs, grads, 0..) |spec, g, i| {
            names[i] = try schemaKey(tmp, spec);
            slices[i] = g.data;
        }
        const run_hash_buf: ?[64]u8 = if (json.len > 0) digest(json) else null;
        const run_hash: ?[]const u8 = if (run_hash_buf) |*h| h[0..] else null;
        var p = try t.restore(opt, run_hash) orelse blk: {
            const initial = Progress{ .target = cfg.cotangent_target, .best = try t.evaluate(val) };
            try t.checkpoint(opt, initial, run_hash);
            break :blk initial;
        };
        if (p.epoch > cfg.epochs) return error.InvalidResumeEpoch;
        var async_ckpt = AsyncCheckpoint{ .a = a, .io = t.io, .work = t.work, .opt = opt, .params = t.params, .run_hash = run_hash_buf };
        defer async_ckpt.deinit();
        var last_eval_kl: ?f64 = null;
        if (p.epoch < cfg.epochs) p.eigen_swa_kl = null;
        while (p.epoch < cfg.epochs) {
            var epoch = std.heap.ArenaAllocator.init(a);
            defer epoch.deinit();
            const order = try batchesOpts(epoch.allocator(), t.plan, 0, end, cfg.batch_tokens, cfg.seed +% p.epoch, 0, 1, ragged);
            const total = std.math.cast(u32, if (cfg.max_steps == 0) order.len else @min(cfg.max_steps, order.len)) orelse return error.TooManyTuneSteps;
            const total_planned_steps: u64 = @as(u64, total) * @as(u64, cfg.epochs);
            if (p.step > total) return error.InvalidTuneCheckpoint;
            var prefetcher: ?BatchPrefetcher = if (t.real_plan) |rp| BatchPrefetcher.init(a, rp, ragged) else null;
            defer if (prefetcher) |*pf| pf.deinit();
            if (prefetcher) |*pf| {
                if (p.step < total) try pf.start(order[p.step], t.dp);
            }
            var dp_require_gpu = false;
            if (t.dp.world > 1) {
                var gpu_ready = [_]u64{@intFromBool(opt.isGpuReady(t.params, grads))};
                try t.dp.allSumU64Slice(&gpu_ready);
                if (gpu_ready[0] == t.dp.world) {
                    dp_require_gpu = true;
                } else {
                    opt.disableGpu();
                }
            }
            while (p.step < total) {
                const t_step0 = std.Io.Timestamp.now(t.io, .awake);
                var batch_wait_s: f64 = 0;
                var prefetched_view: ?types.BatchView = null;
                var ids: []const usize = &.{};
                if (prefetcher) |*pf| {
                    const t_pf0 = std.Io.Timestamp.now(t.io, .awake);
                    prefetched_view = try pf.take();
                    batch_wait_s = elapsedS(t.io, t_pf0);
                    if (p.step + 1 < total) try pf.start(order[p.step + 1], t.dp);
                } else {
                    ids = localIds(order[p.step], t.dp);
                }
                const ginfo = try t.gradient(ids, prefetched_view, p.target, grads, if (g_slab != null) &g_slab.? else null, names, slices);
                const t_cw0 = std.Io.Timestamp.now(t.io, .awake);
                // Ensure any background checkpoint from the prior step finished reading p/m/v/ema before AdamW/EMA mutates them.
                try async_ckpt.wait();
                const ckpt_wait_s = elapsedS(t.io, t_cw0);
                const t_opt0 = std.Io.Timestamp.now(t.io, .awake);
                const scale = optim.lrScale(cfg.lr_schedule, p.step, total);
                const outcome = if (testing and t.adapter.vtable == &SyntheticArch.table) syntheticStep(opt, t.params, grads, cfg, scale) else try opt.applyStepTryStrict(t.params, grads, cfg, scale, dp_require_gpu);
                const optim_s = elapsedS(t.io, t_opt0);
                if (outcome.nonfinite_units != 0) {
                    p.target *= 0.5;
                    if (p.target == 0) return error.CotangentUnderflow;
                    log("{d} units overflowed, target now {d}", .{ outcome.nonfinite_units, p.target });
                } else if (!outcome.applied) return error.TuneStepNotApplied;
                p.step += 1;
                p.updates = opt.steps;
                if (cfg.eigen_swa) {
                    const global_step: u64 = @as(u64, p.epoch) * @as(u64, total) + @as(u64, p.step);
                    if (global_step < optim.emaStartStep(total_planned_steps)) {
                        if (opt.ema_steps != 0) opt.resetEma();
                        p.ema_steps = 0;
                    } else if (outcome.applied) {
                        opt.updateEma(t.params, global_step, total_planned_steps);
                        p.ema_steps = opt.ema_steps;
                    }
                }
                if (t.dp.rank == 0) log("epoch {d} step {d}/{d} KL {d}", .{ p.epoch + 1, p.step, total, ginfo.loss });
                const interval: u64 = cfg.evals_per_epoch;
                const score = p.step * interval / total != (p.step - 1) * interval / total;
                var eval_s: f64 = 0;
                if (score) {
                    const t_ev0 = std.Io.Timestamp.now(t.io, .awake);
                    const kl = try t.evaluate(val);
                    last_eval_kl = kl;
                    const improved_score = p.scored == null or kl < p.scored.?;
                    p.scored = @min(p.scored orelse kl, kl);
                    if (kl < p.best) {
                        p.best = kl;
                        p.accepted = true;
                        p.best_gen += 1;
                        if (t.writer()) {
                            const gen_path = try t.work.bestGenPath(a, p.best_gen);
                            defer a.free(gen_path);
                            try t.snapshot(gen_path, p, json, "best");
                        }
                    } else if (!p.accepted and improved_score) {
                        p.scored_gen += 1;
                        if (t.writer()) {
                            const gen_path = try t.work.scoredGenPath(a, p.scored_gen);
                            defer a.free(gen_path);
                            try t.snapshot(gen_path, p, json, "best-scored");
                        }
                    }
                    eval_s = elapsedS(t.io, t_ev0);
                    if (t.dp.rank == 0) log("held-out KL {d}, best {d}", .{ kl, p.best });
                }
                const free_gb = if (cfg.min_free_gb > 0) freeGiB() else 0;
                const low_mem = cfg.min_free_gb > 0 and free_gb < cfg.min_free_gb;
                if (low_mem and t.dp.rank == 0) log("low memory pause: free={d:.2} GiB < min_free_gb={d:.2} GiB", .{ free_gb, cfg.min_free_gb });
                const pause = (t.writer() and try exists(t.io, t.work.pause)) or low_mem;
                var votes = [_]u64{@intFromBool(pause)};
                try t.dp.allSumU64Slice(&votes);
                var ckpt_s: f64 = 0;
                var pause_ckpt_err: ?anyerror = null;
                const want_ckpt = votes[0] != 0 or (p.step < total and (score or (cfg.checkpoint_every > 0 and p.step % cfg.checkpoint_every == 0)));
                if (want_ckpt) {
                    const t_ck0 = std.Io.Timestamp.now(t.io, .awake);
                    if (votes[0] != 0) {
                        if (t.writer()) {
                            async_ckpt.wait() catch |err| {
                                pause_ckpt_err = err;
                            };
                            if (pause_ckpt_err == null) {
                                t.checkpoint(opt, p, run_hash) catch |err| {
                                    pause_ckpt_err = err;
                                };
                            }
                        }
                        if (t.dp.world > 1) {
                            var failed = [_]u64{@intFromBool(pause_ckpt_err != null)};
                            try t.dp.allSumU64Slice(&failed);
                            if (pause_ckpt_err) |err| return err;
                            if (failed[0] != 0) return error.PauseCheckpointFailed;
                        } else if (pause_ckpt_err) |err| {
                            return err;
                        }
                    } else if (!t.writer()) {
                        try async_ckpt.wait();
                        try t.checkpoint(opt, p, run_hash);
                    } else {
                        // Mid-epoch checkpoint: stream p/m/v to disk in background while next step runs GPU fwd/bwd!
                        try async_ckpt.launch(p);
                    }
                    ckpt_s = elapsedS(t.io, t_ck0);
                }
                if (prof_enabled and t.dp.rank == 0) {
                    const step_total = elapsedS(t.io, t_step0);
                    log(
                        "profile step {d}/{d}: total={d:.3}s (batch={d:.1}ms zero={d:.1}ms fwd={d:.3}s head={d:.3}s bwd={d:.3}s unscale={d:.1}ms codes={d:.1}ms dp={d:.1}ms ckpt_wait={d:.1}ms optim={d:.1}ms eval={d:.1}ms ckpt={d:.1}ms)",
                        .{
                            p.step,
                            total,
                            step_total,
                            (batch_wait_s + ginfo.load_s) * 1e3,
                            ginfo.zero_s * 1e3,
                            ginfo.stage.forward_s,
                            ginfo.stage.head_s,
                            ginfo.stage.backward_s,
                            ginfo.stage.unscale_s * 1e3,
                            ginfo.stage.codes_wait_s * 1e3,
                            ginfo.dp_s * 1e3,
                            ckpt_wait_s * 1e3,
                            optim_s * 1e3,
                            eval_s * 1e3,
                            ckpt_s * 1e3,
                        },
                    );
                }
                if (votes[0] != 0) return error.TunePaused;
            }
            try async_ckpt.wait();
            p.epoch += 1;
            p.step = 0;
            try t.checkpoint(opt, p, run_hash);
        }
        try async_ckpt.wait();
        if (cfg.eigen_swa and opt.ema_steps > 0 and p.eigen_swa_kl == null) {
            // Reuse the now-idle `grads` slab/buffers to materialize `theta_eval` without mutating `t.params`.
            try opt.computeEigenSwa(t.params, grads);
            if (t.evaluateCandidate(grads, val)) |eigen_kl| {
                const final_kl = last_eval_kl orelse try t.evaluate(val);
                var cand_p = p;
                cand_p.eigen_swa_kl = eigen_kl;
                var saved_cand = true;
                if (t.writer()) {
                    t.snapshotParams(t.work.eigen_swa, grads, cand_p, json, "eigen-swa") catch |err| switch (err) {
                        error.FoldSignOrZeroCorrupt, error.FoldNonFinite, error.NonFiniteParameter => {
                            saved_cand = false;
                            log("eigen-swa candidate skipped ({s}); keeping standard checkpoints", .{@errorName(err)});
                        },
                        else => return err,
                    };
                }
                if (saved_cand) {
                    if (t.dp.rank == 0) {
                        if (eigen_kl < p.best) {
                            log("eigen-swa val_kl={d} (vs final={d} best={d}) -> promoted for --which auto", .{ eigen_kl, final_kl, p.best });
                        } else {
                            log("eigen-swa val_kl={d} (vs final={d} best={d})", .{ eigen_kl, final_kl, p.best });
                        }
                    }
                    if (t.writer()) {
                        p.eigen_swa_kl = eigen_kl;
                        try t.checkpoint(opt, p, run_hash);
                    } else if (t.dp.rank == 0) {
                        p.eigen_swa_kl = eigen_kl;
                    }
                }
            } else |err| switch (err) {
                error.InvalidValidationLoss => {
                    if (t.dp.rank == 0) log("eigen-swa candidate skipped ({s}); keeping standard checkpoints", .{@errorName(err)});
                },
                else => return err,
            }
        }
        try t.snapshot(t.work.final, p, json, "final");
        try t.dp.barrier();
        if (t.dp.rank != 0) return null;
        try report(a, t.io, cfg, p);
        return if (cfg.out_dir.len != 0) p else null;
    }
};

fn selected(w: Work, p: Progress, which: types.ExportWhich) ![]const u8 {
    return switch (which) {
        .auto => blk: {
            if (p.eigen_swa_kl) |ekl| {
                if (ekl < p.best) break :blk w.eigen_swa;
            }
            break :blk if (p.accepted) w.best else w.final;
        },
        .best => if (p.accepted) w.best else error.NoImprovedCheckpoint,
        .best_scored => if (p.scored == null) error.NoScoredCheckpoint else if (p.accepted) w.best else w.scored,
        .final => w.final,
        .eigen_swa => if (p.eigen_swa_kl != null) w.eigen_swa else error.NoEigenSwaCheckpoint,
    };
}

fn selectedPath(a: Allocator, io: std.Io, w: Work, p: Progress, which: types.ExportWhich) ![]u8 {
    const canonical = try selected(w, p, which);
    if (std.mem.eql(u8, canonical, w.best) and p.best_gen > 0) {
        const gen_path = try w.bestGenPath(a, p.best_gen);
        if (try exists(io, gen_path)) return gen_path;
        a.free(gen_path);
    } else if (std.mem.eql(u8, canonical, w.scored) and p.scored_gen > 0) {
        const gen_path = try w.scoredGenPath(a, p.scored_gen);
        if (try exists(io, gen_path)) return gen_path;
        a.free(gen_path);
    }
    return a.dupe(u8, canonical);
}

fn legacyProgress(a: Allocator, io: std.Io, w: Work) !Progress {
    const bytes = try cwd().readFileAlloc(io, w.meta, a, .limited(4096));
    defer a.free(bytes);
    return std.json.parseFromSliceLeaky(Progress, a, bytes, .{});
}

fn write(a: Allocator, io: std.Io, cfg: *const Config, json: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const tmp = arena.allocator();
    const work = try Work.init(tmp, cfg.work_dir);
    const state = cwd().openFile(io, work.state, .{}) catch |err| switch (err) {
        error.FileNotFound => return error.InvalidTuneCheckpoint,
        else => return err,
    };
    defer state.close(io);
    var len: [8]u8 = undefined;
    try pack_io.readAllChunked(state, io, &len, 0, 8);
    const n = std.mem.readInt(u64, &len, .little);
    if (n > 128 << 20 or n + 8 > try state.length(io)) return error.InvalidTuneCheckpoint;
    const header = try tmp.alloc(u8, n);
    try pack_io.readAllChunked(state, io, header, 8, pack_io.read_chunk);
    const Header = struct { __metadata__: struct { progress: ?[]const u8 = null, tune_run: ?[]const u8 = null } };
    const h = try std.json.parseFromSliceLeaky(Header, tmp, header, .{ .ignore_unknown_fields = true });
    const want_run = digest(json);
    const got_run = h.__metadata__.tune_run orelse return error.TuneWorkMismatch;
    if (!std.mem.eql(u8, got_run, &want_run)) return error.TuneWorkMismatch;
    const p = if (h.__metadata__.progress) |raw| try std.json.parseFromSliceLeaky(Progress, tmp, raw, .{}) else try legacyProgress(tmp, io, work);
    try exportPack(a, io, cfg, work, p, json);
    try report(a, io, cfg, .{ .checkpoint = std.fs.path.basename(try selected(work, p, cfg.export_which)), .out = cfg.out_dir });
}

fn exportPack(a: Allocator, io: std.Io, cfg: *const Config, work: Work, p: Progress, json: []const u8) !void {
    if (cfg.out_dir.len == 0 or try exists(io, cfg.out_dir)) return error.InvalidTuneOutput;
    const canonical = try selected(work, p, cfg.export_which);
    const path = try selectedPath(a, io, work, p, cfg.export_which);
    defer a.free(path);
    const file = try cwd().openFile(io, path, .{});
    defer file.close(io);
    const raw = try a.alloc(u8, try file.length(io));
    defer a.free(raw);
    try pack_io.readAllChunked(file, io, raw, 0, pack_io.read_chunk);
    var snapshot = try @import("../core/safetensors.zig").parse(a, raw);
    defer snapshot.deinit(a);
    const run_hash = snapshot.metadata.get("tune_patches") orelse return error.InvalidTuneCheckpoint;
    if (!std.mem.eql(u8, run_hash, &digest(json))) return error.TuneWorkMismatch;
    const loaded = try std.json.parseFromSliceLeaky(Progress, a, snapshot.metadata.get("progress") orelse return error.InvalidTuneCheckpoint, .{});
    const best_kl = try std.fmt.parseFloat(f64, snapshot.metadata.get("best_kl") orelse return error.InvalidTuneCheckpoint);
    const kind = snapshot.metadata.get("tune_snapshot_kind");
    if (std.mem.eql(u8, canonical, work.eigen_swa)) {
        if (kind == null or !std.mem.eql(u8, kind.?, "eigen-swa")) return error.InvalidTuneCheckpoint;
    } else if (std.mem.eql(u8, canonical, work.final)) {
        if (kind) |k| if (!std.mem.eql(u8, k, "final")) return error.InvalidTuneCheckpoint;
    } else if (std.mem.eql(u8, canonical, work.best)) {
        if (kind) |k| if (!std.mem.eql(u8, k, "best")) return error.InvalidTuneCheckpoint;
    } else if (std.mem.eql(u8, canonical, work.scored)) {
        if (kind) |k| if (!std.mem.eql(u8, k, "best-scored")) return error.InvalidTuneCheckpoint;
    }
    if (best_kl != p.best or loaded.best != p.best or
        (std.mem.eql(u8, canonical, work.final) and !std.meta.eql(loaded, p)) or
        (std.mem.eql(u8, canonical, work.eigen_swa) and !std.meta.eql(loaded, p)) or
        (std.mem.eql(u8, canonical, work.scored) and loaded.scored != p.scored)) return error.InvalidTuneCheckpoint;
    const patches = try a.alloc(types.OwnedPatch, snapshot.tensors.count());
    defer a.free(patches);
    var it = snapshot.tensors.iterator();
    for (patches) |*patch| {
        const entry = it.next().?;
        const v = entry.value_ptr.*;
        if (v.shape.len > 4) return error.InvalidTuneCheckpoint;
        patch.* = .{ .tensor_name = @constCast(entry.key_ptr.*), .dtype = v.dtype, .ndim = @intCast(v.shape.len), .shape = @splat(0), .bytes = @constCast(v.bytes) };
        @memcpy(patch.shape[0..v.shape.len], v.shape);
    }
    const names = try a.alloc([]const u8, patches.len);
    defer a.free(names);
    for (patches, names) |patch, *name| name.* = patch.tensor_name;
    _ = try exporter.writeTunedPack(a, io, cfg.pack_dir, cfg.out_dir, patches, json);
    _ = try exporter.verifyTunedPack(a, io, cfg.pack_dir, cfg.out_dir, names);
}

fn syntheticStep(self: *optim.Optimizer, params: []Buf, grads: []Buf, cfg: *const Config, scale: f32) optim.StepOutcome {
    const g = grads[0].data[0];
    if (!std.math.isFinite(g)) return .{ .applied = false, .nonfinite_units = 1 };
    params[0].data[0] -= cfg.lr * scale * g;
    self.steps += 1;
    return .{ .applied = true, .nonfinite_units = 0 };
}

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
    fn patches(_: *anyopaque, a: std.mem.Allocator, p: []const types.ParamBuf) ![]types.OwnedPatch {
        const out = try a.alloc(types.OwnedPatch, 1);
        errdefer a.free(out);
        const name = try a.dupe(u8, "x");
        errdefer a.free(name);
        out[0] = .{ .tensor_name = name, .dtype = "F32", .shape = .{ 1, 0, 0, 0 }, .ndim = 1, .bytes = try a.dupe(u8, std.mem.sliceAsBytes(p[0].data)) };
        return out;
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
    try expectError(error.TunePaused, s.drive(&cfg));
    try t.expectEqual(@as(usize, 1), s.steps);
    try tmp.dir.deleteFile(t.io, "PAUSE");
    cfg.seed = 1;
    try expectError(error.TuneWorkMismatch, s.drive(&cfg));
    cfg.seed = 0;
    try tmp.dir.rename("state.safetensors", tmp.dir, "aside", t.io);
    try expectError(error.InvalidTuneCheckpoint, s.drive(&cfg));
    try tmp.dir.rename("aside", tmp.dir, "state.safetensors", t.io);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "progress.json", .data = "{}" });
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
    for ([_]types.ExportWhich{ .auto, .final }, [_]f32{ 0.5, 0.75 }) |which, want| {
        const bytes = try cwd().readFileAlloc(t.io, try selected(work, progress, which), tmp_a, .limited(4096));
        const snapshot = try @import("../core/safetensors.zig").parse(tmp_a, bytes);
        try t.expectEqualSlices(u8, std.mem.asBytes(&want), snapshot.tensors.get("x").?.bytes);
    }
    var stale = progress;
    stale.best += 1;
    var builder = pack_io.ShardBuilder.init(t.allocator);
    defer builder.deinit();
    try stale.flush(t.io, work.best, &builder, &digest(raw));
    cfg.out_dir = try std.fmt.allocPrint(tmp_a, "{s}-out", .{path});
    try expectError(error.InvalidTuneCheckpoint, s.drive(&cfg));
}

test "tune_host: preflight, gradient ladder and invalid probe index" {
    const t = std.testing;
    var s = SyntheticArch{};
    try s.drive(&.{ .mode = .preflight });
    try t.expectEqual(@as(usize, 0), s.steps);
    try expectError(error.InvalidProbeWindow, s.drive(&.{ .mode = .probe, .probe_window = 5 }));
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
    try expectError(error.UnsupportedTuneArchitecture, run(t.allocator, t.io, &.{ .source_dir = path }));
}

test "tune_host: no improvement keeps final automatic and best-scored explicit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const w = try Work.init(arena.allocator(), "work");
    var p = Progress{ .target = 32, .best = 1 };
    try expectError(error.NoScoredCheckpoint, selected(w, p, .best_scored));
    p.scored = 2;
    try expectError(error.NoImprovedCheckpoint, selected(w, p, .best));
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

test "tune_host: work cannot nest under an input alias or contain output" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try tmp.dir.symLink(t.io, ".", "alias", .{});
    const work = try std.fs.path.join(a, &.{ root, "alias/work" });
    var s = SyntheticArch{};
    inline for (.{ "source_dir", "plan_dir", "pack_dir", "out_dir" }) |field| {
        var cfg = Config{ .work_dir = work, .val_windows = 1, .min_free_gb = 0 };
        @field(cfg, field) = if (std.mem.eql(u8, field, "out_dir")) try std.fs.path.join(a, &.{ root, "work/out" }) else root;
        try expectError(error.OverlappingPacks, s.drive(&cfg));
        try expectError(error.FileNotFound, tmp.dir.access(t.io, "work", .{}));
    }
}

test "tune_host: validation distributes single-window batches and schema disambiguates shared tensors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = SyntheticArch{};
    const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
    const val = try batches(a, plan, 1, 5, 1, null, 1, 2);
    try std.testing.expectEqual(2, val.len);
    try std.testing.expectEqualSlices(usize, &.{2}, val[0]);
    try std.testing.expectEqualSlices(usize, &.{4}, val[1]);
    var spec = SyntheticArch.specs[0];
    try std.testing.expectEqualStrings("0.x", try schemaKey(a, spec));
    spec.key = "g";
    try std.testing.expectEqualStrings("0.g", try schemaKey(a, spec));
    spec.unit_idx = 1;
    try std.testing.expectEqualStrings("1.g", try schemaKey(a, spec));
}

test "tune_host: write exports from the pack without teacher files or a progress mirror" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try tmp.dir.createDir(t.io, "teacher", .default_dir);
    try tmp.dir.createDir(t.io, "pack", .default_dir);
    const dir = try tmp.dir.openDir(t.io, "pack", .{});
    defer dir.close(t.io);
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
    var b = pack_io.ShardBuilder.init(t.allocator);
    defer b.deinit();
    try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0)));
    try b.flush(t.io, dir, "x.safetensors", &.{});
    var cfg = Config{
        .pack_dir = try std.fs.path.join(a, &.{ root, "pack" }),
        .source_dir = try std.fs.path.join(a, &.{ root, "teacher" }),
        .work_dir = try std.fs.path.join(a, &.{ root, "work" }),
        .val_windows = 1,
        .batch_tokens = 1,
        .lr = 0.25,
        .lr_schedule = .constant,
        .min_free_gb = 0,
    };
    var s = SyntheticArch{};
    try s.drive(&cfg);
    try tmp.dir.deleteDir(t.io, "teacher");
    try tmp.dir.deleteFile(t.io, "work/progress.json");
    cfg.mode = .write;
    cfg.source_dir = "";
    cfg.out_dir = try std.fs.path.join(a, &.{ root, "out" });
    try run(t.allocator, t.io, &cfg);
    const bytes = try tmp.dir.readFileAlloc(t.io, "out/x.safetensors", a, .limited(4096));
    try t.expect(std.mem.endsWith(u8, bytes, std.mem.asBytes(&@as(f32, 0.5))));
}

test "tune_host: manifest hashes committed teacher rows only" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = Config{ .plan_dir = try tmp.dir.realPathFileAlloc(t.io, ".", a) };
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data = "{\"id\":\"x\",\"tokens\":1,\"token_offset\":0}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = "abcd" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = "abtail" });
    var plan = try Plan.openWithDim(a, t.io, cfg.plan_dir, 1);
    defer plan.deinit();
    var s = SyntheticArch{};
    var dp = try DpGroup.init(a, 1, 0, "", 1);
    defer dp.deinit();
    const json = try manifest(a, t.io, &cfg, .{ .ptr = &s, .vtable = &SyntheticArch.table }, plan.planRef(), &plan, &dp);
    const m = try std.json.parseFromSliceLeaky(Manifest, a, json, .{});
    try t.expectEqualStrings(&digest("ab"), m.identity.teacher_rows_sha256);
}

test "tune_host: Mistral 5 pack identity includes native params and consolidated index" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const index = "consolidated.safetensors.index.json";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data =
        \\{"hybrid_layer_pattern":"A","n_layers":1}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = "{}" });
    try t.expectEqual(source.Arch.mistral5, try source.identifySourceDir(t.allocator, t.io, tmp.dir));
    const before = try packHash(t.allocator, t.io, path, false);
    try tmp.dir.writeFile(t.io, .{ .sub_path = index, .data = "{ }" });
    const changed = try packHash(t.allocator, t.io, path, false);
    try t.expect(!std.mem.eql(u8, &before, &changed));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data =
        \\{"hybrid_layer_pattern":"B","n_layers":1}
    });
    try t.expect(!std.mem.eql(u8, &changed, &try packHash(t.allocator, t.io, path, false)));
}

test "tune_host: BatchPrefetcher ping-pong reuse and AsyncCheckpoint round-trip" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "windows.jsonl", .data =
        \\{"id":"w0","tokens":2,"token_offset":0}
        \\{"id":"w1","tokens":2,"token_offset":2}
        \\{"id":"w2","tokens":2,"token_offset":4}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 10, 11, 20, 21, 30, 31 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 }) });
    var plan = try Plan.openWithDim(a, t.io, root, 2);
    defer plan.deinit();
    var dp = try DpGroup.init(a, 1, 0, "", 1);
    defer dp.deinit();

    var pf = BatchPrefetcher.init(a, &plan, false);
    defer pf.deinit();
    const step0 = [_]usize{ 0, 2 };
    const step1 = [_]usize{1};
    try pf.start(&step0, &dp);
    const v0 = (try pf.take()).?;
    try pf.start(&step1, &dp);
    // Verify step0 view remains intact while step1 prefetches into the alternate slot.
    try t.expectEqualSlices(u32, &.{ 10, 11, 30, 31 }, v0.tokens);
    try t.expectEqualSlices(u16, &.{ 1, 2, 3, 4, 9, 10, 11, 12 }, v0.teacher_top_bf16);
    const v1 = (try pf.take()).?;
    try t.expectEqualSlices(u32, &.{ 20, 21 }, v1.tokens);
    try t.expectEqualSlices(u16, &.{ 5, 6, 7, 8 }, v1.teacher_top_bf16);

    // AsyncCheckpoint streaming write + wait + reload verification.
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const work = try Work.init(arena.allocator(), root);
    const specs = [_]types.ParamSpec{
        .{ .unit_idx = 0, .key = "k", .tensor_name = "k", .group = .experts, .kind = .rel_f32, .shape = .{ 3, 0, 0, 0 }, .ndim = 1, .numel = 3 },
    };
    var opt = try optim.Optimizer.init(a, &specs, 0);
    defer opt.deinit();
    var pvals = [_]f32{ 1.5, -2.25, 3.75 };
    var params = [_]Buf{.{ .data = &pvals }};
    var ack = AsyncCheckpoint{ .a = a, .io = t.io, .work = work, .opt = &opt, .params = &params };
    defer ack.deinit();
    try ack.launch(.{ .epoch = 0, .step = 2, .updates = 2, .target = 64, .best = 0.5 });
    try ack.wait();
    pvals = .{ 0, 0, 0 };
    const restored = try opt.loadState(t.io, work.state, &params, null);
    try t.expectEqual(@as(u32, 2), restored.step);
    try t.expectEqualSlices(f32, &.{ 1.5, -2.25, 3.75 }, &pvals);
}

test "tune_host: 3-rank DP BatchPrefetcher sharding and gradient all-reduce parity" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(root);
    try tmp.dir.createDir(t.io, "calib", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/calib_meta.json", .data = "{\"shape\":{\"dim\":2}}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/windows.jsonl", .data =
        \\{"prompt_index":0,"tokens":2,"offset":0}
        \\{"prompt_index":1,"tokens":2,"offset":2}
        \\{"prompt_index":2,"tokens":2,"offset":4}
        \\{"prompt_index":3,"tokens":2,"offset":6}
        \\{"prompt_index":4,"tokens":2,"offset":8}
    });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/tokens.bin", .data = std.mem.sliceAsBytes(&[_]u32{ 10, 11, 20, 21, 30, 31, 40, 41, 50, 51 }) });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "calib/head-in.bf16", .data = std.mem.sliceAsBytes(&[_]u16{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 }) });
    var plan = try Plan.openWithDim(a, t.io, root, 2);
    defer plan.deinit();

    // Verify 3-rank sharding on both a 5-window step (2/2/1 split) and a 2-window step (1/1/0 empty rank-2 split).
    const step_full = [_]usize{ 0, 1, 2, 3, 4 };
    const step_short = [_]usize{ 1, 4 };
    const expected_full = [3][]const u32{ &.{ 10, 11, 40, 41 }, &.{ 20, 21, 50, 51 }, &.{ 30, 31 } };
    const expected_short = [3]?[]const u32{ &.{ 20, 21 }, &.{ 50, 51 }, null };
    for (0..3) |r| {
        const fake_dp = DpGroup{ .allocator = a, .world = 3, .rank = @intCast(r) };
        var pf = BatchPrefetcher.init(a, &plan, false);
        defer pf.deinit();
        try pf.start(&step_full, &fake_dp);
        const v_full = (try pf.take()).?;
        try t.expectEqualSlices(u32, expected_full[r], v_full.tokens);
        try pf.start(&step_short, &fake_dp);
        const v_short = try pf.take();
        if (expected_short[r]) |exp| {
            try t.expectEqualSlices(u32, exp, v_short.?.tokens);
        } else {
            try t.expect(v_short == null);
        }
    }

    // Verify 3-rank TCP DP gradient all-reduce matches exact single-rank token-weighted mean (including an empty rank).
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(t.io, .{});
    defer server.deinit(t.io);
    const port: u16 = server.socket.address.getPort();
    var host_buf: [64]u8 = undefined;
    const master = try std.fmt.bufPrint(&host_buf, "127.0.0.1:{d}", .{port});
    const Worker = struct {
        rank: u32,
        master: []const u8,
        local_tokens: f64,
        local_kl_sum: f64,
        grad: [3]f32,
        out_totals: [2]f64 = .{ 0, 0 },
        err: anyerror!void = error.Unfinished,
        fn run(self: *@This()) void {
            self.err = self.go();
        }
        fn go(self: *@This()) !void {
            var dp = try DpGroup.init(std.testing.allocator, 3, self.rank, self.master, 5);
            defer dp.deinit();
            self.out_totals = .{ self.local_kl_sum, self.local_tokens };
            var g = self.grad;
            const slices = [_][]f32{&g};
            const names = [_][]const u8{"layers.0.moe.w1.suh"};
            try reduceGradients(&dp, &self.out_totals, &names, &slices);
            self.grad = g;
        }
    };
    var w1 = Worker{ .rank = 1, .master = master, .local_tokens = 4, .local_kl_sum = 6.0, .grad = .{ 2.0, -1.0, 0.5 } };
    var w2 = Worker{ .rank = 2, .master = master, .local_tokens = 0, .local_kl_sum = 0.0, .grad = .{ 999.0, -999.0, 999.0 } };
    var totals0 = [_]f64{ 10.0, 6.0 };
    var g0 = [_]f32{ 1.0, 3.0, -2.0 };
    {
        const t1 = try std.Thread.spawn(.{}, Worker.run, .{&w1});
        defer t1.join();
        const t2 = try std.Thread.spawn(.{}, Worker.run, .{&w2});
        defer t2.join();
        var dp0 = try DpGroup.initFromListener(a, 3, server.socket.handle, 5);
        defer dp0.deinit();
        const slices0 = [_][]f32{&g0};
        const names0 = [_][]const u8{"layers.0.moe.w1.suh"};
        try reduceGradients(&dp0, &totals0, &names0, &slices0);
    }
    try w1.err;
    try w2.err;
    // Expected global totals: kl_sum = 10 + 6 + 0 = 16, tokens = 6 + 4 + 0 = 10.
    // Expected weighted grad: (6*{1, 3, -2} + 4*{2, -1, 0.5} + 0) / 10 = {14, 14, -10} / 10 = {1.4, 1.4, -1.0}.
    try t.expectEqual(@as(f64, 16.0), totals0[0]);
    try t.expectEqual(@as(f64, 10.0), totals0[1]);
    try t.expectEqual(totals0[0], w1.out_totals[0]);
    try t.expectEqual(totals0[1], w2.out_totals[1]);
    for ([3]f32{ 1.4, 1.4, -1.0 }, 0..) |exp, idx| {
        try t.expectApproxEqAbs(exp, g0[idx], 1e-6);
        try t.expectEqual(g0[idx], w1.grad[idx]);
        try t.expectEqual(g0[idx], w2.grad[idx]);
    }
}

test "tune_host: distributed pack identity rejects 1-byte shard diff and local resume rejects engram_token_map change" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);

    // Build two identical-size packs differing by 1 byte inside x.safetensors.
    for ([_][]const u8{ "pack0", "pack1" }, [_]f32{ 1.0, 2.0 }) |sub, val| {
        try tmp.dir.createDir(t.io, sub, .default_dir);
        var d = try tmp.dir.openDir(t.io, sub, .{});
        defer d.close(t.io);
        try d.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
        try d.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
        try d.writeFile(t.io, .{ .sub_path = "engram_token_map.json", .data = "{\"v\":1}" });
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&val));
        try b.flush(t.io, d, "x.safetensors", &.{});
    }
    const p0 = try std.fs.path.join(ta, &.{ root, "pack0" });
    const p1 = try std.fs.path.join(ta, &.{ root, "pack1" });
    // Verify sizes are identical, yet content hashes differ.
    const s0 = try tmp.dir.statFile(t.io, "pack0/x.safetensors", .{});
    const s1 = try tmp.dir.statFile(t.io, "pack1/x.safetensors", .{});
    try t.expectEqual(s0.size, s1.size);
    const h0 = try packHash(a, t.io, p0, false);
    const h1 = try packHash(a, t.io, p1, false);
    try t.expect(!std.mem.eql(u8, &h0, &h1));

    // (a) Cross-rank distributed manifest() must reject the 1-byte shard content mismatch.
    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(t.io, .{});
    defer server.deinit(t.io);
    var host_buf: [64]u8 = undefined;
    const master = try std.fmt.bufPrint(&host_buf, "127.0.0.1:{d}", .{server.socket.address.getPort()});
    const Rank1 = struct {
        master: []const u8,
        pack_dir: []const u8,
        err: anyerror!void = error.Unfinished,
        fn run(self: *@This()) void {
            self.err = self.go();
        }
        fn go(self: *@This()) !void {
            var dp = try DpGroup.init(std.testing.allocator, 2, 1, self.master, 5);
            defer dp.deinit();
            var s = SyntheticArch{};
            const cfg = Config{ .pack_dir = self.pack_dir, .dp_world = 2, .dp_rank = 1, .dp_master = self.master };
            const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
            const out = try manifest(std.testing.allocator, std.testing.io, &cfg, .{ .ptr = &s, .vtable = &SyntheticArch.table }, plan, null, &dp);
            std.testing.allocator.free(out);
        }
    };
    var r1 = Rank1{ .master = master, .pack_dir = p1 };
    {
        const th = try std.Thread.spawn(.{}, Rank1.run, .{&r1});
        defer th.join();
        var dp0 = try DpGroup.initFromListener(a, 2, server.socket.handle, 5);
        defer dp0.deinit();
        var s = SyntheticArch{};
        const cfg0 = Config{ .pack_dir = p0, .dp_world = 2, .dp_rank = 0, .dp_master = master };
        const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
        try expectError(error.ValueMismatch, manifest(a, t.io, &cfg0, .{ .ptr = &s, .vtable = &SyntheticArch.table }, plan, null, &dp0));
    }
    try expectError(error.ValueMismatch, r1.err);

    // (b) Modifying engram_token_map.json must cause local resume to reject with TuneWorkMismatch.
    const work_dir = try std.fs.path.join(ta, &.{ root, "work" });
    var s = SyntheticArch{};
    const cfg = Config{ .pack_dir = p0, .work_dir = work_dir, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
    try tmp.dir.createDir(t.io, "work", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/PAUSE", .data = "" });
    try expectError(error.TunePaused, s.drive(&cfg));
    try tmp.dir.deleteFile(t.io, "work/PAUSE");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pack0/engram_token_map.json", .data = "{\"v\":2}" });
    try expectError(error.TuneWorkMismatch, s.drive(&cfg));
}

test "tune_host: --json-out rejects protected pack/work/out/symlink paths without modifying originals" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);

    try tmp.dir.createDir(t.io, "pack", .default_dir);
    try tmp.dir.createDir(t.io, "source", .default_dir);
    try tmp.dir.createDir(t.io, "plan", .default_dir);
    try tmp.dir.createDir(t.io, "work", .default_dir);
    try tmp.dir.symLink(t.io, "pack", "pack_alias", .{});
    const orig_params = "{\"model_type\":\"deepseek_v41\"}";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pack/config.json", .data = orig_params });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pack/model.safetensors.index.json", .data = "{}" });
    {
        var d = try tmp.dir.openDir(t.io, "pack", .{});
        defer d.close(t.io);
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0)));
        try b.flush(t.io, d, "x.safetensors", &.{});
    }
    const orig_work = "sentinel-run";
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/run.json", .data = orig_work });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/state.safetensors", .data = orig_work });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/best.1.safetensors", .data = orig_work });

    const pack_dir = try std.fs.path.join(ta, &.{ root, "pack" });
    const source_dir = try std.fs.path.join(ta, &.{ root, "source" });
    const plan_dir = try std.fs.path.join(ta, &.{ root, "plan" });
    const work_dir = try std.fs.path.join(ta, &.{ root, "work" });
    const out_dir = try std.fs.path.join(ta, &.{ root, "out" });

    var s = SyntheticArch{};
    const bad_pack_targets = [_][]const u8{
        try std.fs.path.join(ta, &.{ root, "pack/config.json" }),
        try std.fs.path.join(ta, &.{ root, "pack_alias/config.json" }),
        try std.fs.path.join(ta, &.{ root, "source/report.json" }),
        try std.fs.path.join(ta, &.{ root, "plan/report.json" }),
        try std.fs.path.join(ta, &.{ root, "out/shard.json" }),
    };
    for (bad_pack_targets) |bad| {
        for ([_]types.TuneMode{ .preflight, .run, .write }) |mode| {
            const cfg = Config{
                .mode = mode,
                .pack_dir = pack_dir,
                .source_dir = source_dir,
                .plan_dir = plan_dir,
                .work_dir = work_dir,
                .out_dir = out_dir,
                .json_out = bad,
                .val_windows = 1,
                .min_free_gb = 0,
            };
            try expectError(error.OverlappingPacks, s.drive(&cfg));
        }
    }
    const bad_work_targets = [_][]const u8{
        try std.fs.path.join(ta, &.{ root, "work/run.json" }),
        try std.fs.path.join(ta, &.{ root, "work/state.safetensors" }),
        try std.fs.path.join(ta, &.{ root, "work/best.safetensors" }),
        try std.fs.path.join(ta, &.{ root, "work/best.1.safetensors" }),
        try std.fs.path.join(ta, &.{ root, "work/final.safetensors" }),
        try std.fs.path.join(ta, &.{ root, "work/PAUSE" }),
    };
    for (bad_work_targets) |bad| {
        for ([_]types.TuneMode{ .preflight, .run, .write }) |mode| {
            const cfg = Config{
                .mode = mode,
                .pack_dir = pack_dir,
                .source_dir = source_dir,
                .plan_dir = plan_dir,
                .work_dir = work_dir,
                .out_dir = out_dir,
                .json_out = bad,
                .val_windows = 1,
                .min_free_gb = 0,
            };
            try expectError(error.InvalidTuneOutput, s.drive(&cfg));
        }
    }
    // Symlink inside pack/ pointing outside must be rejected (publication parent is inside pack/).
    const outside_target = try std.fs.path.join(ta, &.{ root, "outside.json" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "outside.json", .data = "outside-sentinel" });
    try tmp.dir.symLink(t.io, outside_target, "pack/escape.json", .{});
    const escape_cfg = Config{
        .mode = .preflight,
        .pack_dir = pack_dir,
        .source_dir = source_dir,
        .plan_dir = plan_dir,
        .work_dir = work_dir,
        .out_dir = out_dir,
        .json_out = try std.fs.path.join(ta, &.{ root, "pack/escape.json" }),
        .val_windows = 1,
        .min_free_gb = 0,
    };
    try expectError(error.OverlappingPacks, s.drive(&escape_cfg));

    // Pre-existing .tmp staging symlink pointing to a protected file must never be followed.
    try tmp.dir.symLink(t.io, try std.fs.path.join(ta, &.{ root, "pack/config.json" }), ".report.json.tmp", .{});
    const report_path = try std.fs.path.join(ta, &.{ root, "report.json" });
    try expectError(error.PathAlreadyExists, atomicWrite(t.io, report_path, "{\"overwritten\":true}"));

    // A stale regular .tmp file from an interrupted prior write does not block subsequent writes.
    try tmp.dir.writeFile(t.io, .{ .sub_path = ".recovered.json.tmp", .data = "partial" });
    const recovered_path = try std.fs.path.join(ta, &.{ root, "recovered.json" });
    try atomicWrite(t.io, recovered_path, "{\"ok\":true}");
    try t.expectEqualStrings("{\"ok\":true}", try tmp.dir.readFileAlloc(t.io, "recovered.json", ta, .limited(1024)));

    // Concurrent writers targeting the same file publish atomically without clobbering each other's staging file.
    const conc_path = try std.fs.path.join(ta, &.{ root, "concurrent.json" });
    const ConcWriter = struct {
        io: std.Io,
        path: []const u8,
        payload: []const u8,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            for (0..12) |_| {
                atomicWrite(self.io, self.path, self.payload) catch |e| {
                    self.err = e;
                    return;
                };
            }
        }
    };
    const payload_a = "{\"writer\":\"A\",\"pad\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\"}";
    const payload_b = "{\"writer\":\"B\",\"pad\":\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}";
    var cw_a = ConcWriter{ .io = t.io, .path = conc_path, .payload = payload_a };
    var cw_b = ConcWriter{ .io = t.io, .path = conc_path, .payload = payload_b };
    {
        const th_a = try std.Thread.spawn(.{}, ConcWriter.run, .{&cw_a});
        defer th_a.join();
        const th_b = try std.Thread.spawn(.{}, ConcWriter.run, .{&cw_b});
        defer th_b.join();
    }
    try t.expectEqual(@as(?anyerror, null), cw_a.err);
    try t.expectEqual(@as(?anyerror, null), cw_b.err);
    const conc_final = try tmp.dir.readFileAlloc(t.io, "concurrent.json", ta, .limited(1024));
    try t.expect(std.mem.eql(u8, conc_final, payload_a) or std.mem.eql(u8, conc_final, payload_b));

    // A directory occupying .tmp preserves error.IsDir.
    try tmp.dir.createDir(t.io, ".dir_blocked.json.tmp", .default_dir);
    try expectError(error.IsDir, atomicWrite(t.io, try std.fs.path.join(ta, &.{ root, "dir_blocked.json" }), "{\"ok\":true}"));

    // Verify originals are byte-identical.
    try t.expectEqualStrings(orig_params, try tmp.dir.readFileAlloc(t.io, "pack/config.json", ta, .limited(1024)));
    try t.expectEqualStrings("outside-sentinel", try tmp.dir.readFileAlloc(t.io, "outside.json", ta, .limited(1024)));
    try t.expectEqualStrings(orig_work, try tmp.dir.readFileAlloc(t.io, "work/run.json", ta, .limited(1024)));
    try t.expectEqualStrings(orig_work, try tmp.dir.readFileAlloc(t.io, "work/state.safetensors", ta, .limited(1024)));
    try t.expectEqualStrings(orig_work, try tmp.dir.readFileAlloc(t.io, "work/best.1.safetensors", ta, .limited(1024)));
}

test "tune_host: swapped state.safetensors from another run rejected with TuneWorkMismatch" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);

    try tmp.dir.createDir(t.io, "pack", .default_dir);
    {
        var d = try tmp.dir.openDir(t.io, "pack", .{});
        defer d.close(t.io);
        try d.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
        try d.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0)));
        try b.flush(t.io, d, "x.safetensors", &.{});
    }
    const pack_dir = try std.fs.path.join(ta, &.{ root, "pack" });
    const work_a = try std.fs.path.join(ta, &.{ root, "work_a" });
    const work_b = try std.fs.path.join(ta, &.{ root, "work_b" });
    try tmp.dir.createDir(t.io, "work_a", .default_dir);
    try tmp.dir.createDir(t.io, "work_b", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work_a/PAUSE", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work_b/PAUSE", .data = "" });

    var s_a = SyntheticArch{};
    var cfg_a = Config{ .pack_dir = pack_dir, .work_dir = work_a, .seed = 1, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
    try expectError(error.TunePaused, s_a.drive(&cfg_a));
    var s_b = SyntheticArch{};
    var cfg_b = Config{ .pack_dir = pack_dir, .work_dir = work_b, .seed = 2, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
    try expectError(error.TunePaused, s_b.drive(&cfg_b));

    // Swap work_b's state.safetensors into work_a.
    const b_state = try tmp.dir.readFileAlloc(t.io, "work_b/state.safetensors", ta, .limited(1 << 20));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work_a/state.safetensors", .data = b_state });
    try tmp.dir.deleteFile(t.io, "work_a/PAUSE");

    // Both resume and write mode must reject swapped state.safetensors with TuneWorkMismatch.
    try expectError(error.TuneWorkMismatch, s_a.drive(&cfg_a));
    cfg_a.mode = .write;
    cfg_a.out_dir = try std.fs.path.join(ta, &.{ root, "out" });
    try expectError(error.TuneWorkMismatch, run(a, t.io, &cfg_a));
}

test "tune_host: DP PAUSE waits for rank-0 checkpoint and propagates rank-0 checkpoint failure" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);
    const work_dir = try std.fs.path.join(ta, &.{ root, "work" });
    try tmp.dir.createDir(t.io, "work", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/PAUSE", .data = "" });

    const addr = try std.Io.net.IpAddress.parseIp4("127.0.0.1", 0);
    var server = try addr.listen(t.io, .{});
    defer server.deinit(t.io);
    var host_buf: [64]u8 = undefined;
    const master = try std.fmt.bufPrint(&host_buf, "127.0.0.1:{d}", .{server.socket.address.getPort()});

    const Worker1 = struct {
        master: []const u8,
        work_dir: []const u8,
        persisted_step: ?u32 = null,
        err: anyerror!void = error.Unfinished,
        fn run(self: *@This()) void {
            self.err = self.go();
        }
        fn go(self: *@This()) !void {
            var dp = try DpGroup.init(std.testing.allocator, 2, 1, self.master, 5);
            defer dp.deinit();
            var s = SyntheticArch{};
            const cfg = Config{ .work_dir = self.work_dir, .dp_world = 2, .dp_rank = 1, .dp_master = self.master, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
            const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
            const adapter = Adapter{ .ptr = &s, .vtable = &SyntheticArch.table };
            const params = try adapter.initParams(std.testing.allocator);
            defer types.freeParamBufs(std.testing.allocator, params);
            var opt = try optim.Optimizer.init(std.testing.allocator, adapter.paramSpecs(), 0);
            defer opt.deinit();
            var w_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer w_arena.deinit();
            var trainer = Trainer{ .a = std.testing.allocator, .io = std.testing.io, .cfg = &cfg, .adapter = adapter, .plan = plan, .dp = &dp, .work = try Work.init(w_arena.allocator(), ""), .params = params };
            const res = trainer.train(&opt, "");
            // By the time rank 1 exits train(), rank 0's paused step-1 state.safetensors must already be persisted.
            const state_path = try std.fs.path.join(w_arena.allocator(), &.{ self.work_dir, "state.safetensors" });
            if (opt.loadState(std.testing.io, state_path, params, null)) |loaded| {
                self.persisted_step = loaded.step;
            } else |_| {}
            _ = try res;
        }
    };
    var w1 = Worker1{ .master = master, .work_dir = work_dir };
    {
        const th = try std.Thread.spawn(.{}, Worker1.run, .{&w1});
        defer th.join();
        var dp0 = try DpGroup.initFromListener(a, 2, server.socket.handle, 5);
        defer dp0.deinit();
        var s = SyntheticArch{};
        const cfg0 = Config{ .work_dir = work_dir, .dp_world = 2, .dp_rank = 0, .dp_master = master, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
        const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
        const adapter = Adapter{ .ptr = &s, .vtable = &SyntheticArch.table };
        const params = try adapter.initParams(a);
        defer types.freeParamBufs(a, params);
        var opt = try optim.Optimizer.init(a, adapter.paramSpecs(), 0);
        defer opt.deinit();
        var trainer = Trainer{ .a = a, .io = t.io, .cfg = &cfg0, .adapter = adapter, .plan = plan, .dp = &dp0, .work = try Work.init(ta, work_dir), .params = params };
        try expectError(error.TunePaused, trainer.train(&opt, ""));
    }
    try expectError(error.TunePaused, w1.err);
    try t.expectEqual(@as(?u32, 1), w1.persisted_step);

    // Deterministic rank-0 checkpoint failure on the paused step must propagate to BOTH ranks
    // (rank 0 sees the root error, rank 1 gets error.PauseCheckpointFailed, not error.TunePaused).
    const work_fail = try std.fs.path.join(ta, &.{ root, "work_fail" });
    try tmp.dir.createDir(t.io, "work_fail", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work_fail/PAUSE", .data = "" });
    var server_fail = try addr.listen(t.io, .{});
    defer server_fail.deinit(t.io);
    var host_fail_buf: [64]u8 = undefined;
    const master_fail = try std.fmt.bufPrint(&host_fail_buf, "127.0.0.1:{d}", .{server_fail.socket.address.getPort()});
    var w1_fail = Worker1{ .master = master_fail, .work_dir = work_fail };
    {
        const th = try std.Thread.spawn(.{}, Worker1.run, .{&w1_fail});
        defer th.join();
        var dp0 = try DpGroup.initFromListener(a, 2, server_fail.socket.handle, 5);
        defer dp0.deinit();
        var s = SyntheticArch{};
        const cfg0 = Config{ .work_dir = work_fail, .dp_world = 2, .dp_rank = 0, .dp_master = master_fail, .lr = 0.25, .lr_schedule = .constant, .val_windows = 1, .batch_tokens = 1, .min_free_gb = 0 };
        const plan = Ref{ .ptr = &s, .loadBatch = SyntheticArch.load, .windowCount = SyntheticArch.count, .windowTokens = SyntheticArch.length };
        const adapter = Adapter{ .ptr = &s, .vtable = &SyntheticArch.table };
        const params = try adapter.initParams(a);
        defer types.freeParamBufs(a, params);
        var opt = try optim.Optimizer.init(a, adapter.paramSpecs(), 0);
        defer opt.deinit();
        var trainer = Trainer{
            .a = a,
            .io = t.io,
            .cfg = &cfg0,
            .adapter = adapter,
            .plan = plan,
            .dp = &dp0,
            .work = try Work.init(ta, work_fail),
            .params = params,
            .test_fail_checkpoint_step = 1,
        };
        try expectError(error.InjectedCheckpointFailure, trainer.train(&opt, ""));
    }
    try expectError(error.PauseCheckpointFailed, w1_fail.err);
    // Only the initial step-0 checkpoint succeeded before the step-1 pause failure.
    try t.expectEqual(@as(?u32, 0), w1_fail.persisted_step);
}

test "tune_host: generation-specific best snapshots survive crash before or after state publish" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);

    try tmp.dir.createDir(t.io, "pack", .default_dir);
    try tmp.dir.createDir(t.io, "work", .default_dir);
    {
        var d = try tmp.dir.openDir(t.io, "pack", .{});
        defer d.close(t.io);
        try d.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
        try d.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0)));
        try b.flush(t.io, d, "x.safetensors", &.{});
    }
    const pack_dir = try std.fs.path.join(ta, &.{ root, "pack" });
    const work_dir = try std.fs.path.join(ta, &.{ root, "work" });
    const work = try Work.init(ta, work_dir);
    const json = "{\"run\":\"test\"}";
    const rh = digest(json);

    // Gen 1 is published at best.safetensors with best = 0.5, weight = 0.25.
    const p1 = Progress{ .epoch = 0, .step = 1, .updates = 1, .target = 32, .best = 0.5, .scored = 0.5, .accepted = true, .best_gen = 1 };
    {
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0.25)));
        try p1.flush(t.io, work.best, &b, &rh);
    }
    // Gen 2 is written to best.2.safetensors with best = 0.25, weight = 0.75 (simulating pre-state-publish crash).
    const p2 = Progress{ .epoch = 0, .step = 2, .updates = 2, .target = 32, .best = 0.25, .scored = 0.25, .accepted = true, .best_gen = 2 };
    const gen2_path = try work.bestGenPath(ta, 2);
    {
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        try b.add("x", "F32", &.{1}, std.mem.asBytes(&@as(f32, 0.75)));
        try p2.flush(t.io, gen2_path, &b, &rh);
    }

    // Case A: state.safetensors still has p1 (gen 1) -> exportPack uses best.safetensors (0.25) cleanly.
    const out1 = try std.fs.path.join(ta, &.{ root, "out1" });
    try exportPack(a, t.io, &.{ .pack_dir = pack_dir, .work_dir = work_dir, .out_dir = out1, .export_which = .best }, work, p1, json);
    const bytes1 = try tmp.dir.readFileAlloc(t.io, "out1/x.safetensors", ta, .limited(4096));
    try t.expect(std.mem.endsWith(u8, bytes1, std.mem.asBytes(&@as(f32, 0.25))));

    // Case B: state.safetensors has p2 (gen 2) before best.2.safetensors was promoted -> exportPack finds best.2.safetensors (0.75) cleanly.
    const out2 = try std.fs.path.join(ta, &.{ root, "out2" });
    try exportPack(a, t.io, &.{ .pack_dir = pack_dir, .work_dir = work_dir, .out_dir = out2, .export_which = .best }, work, p2, json);
    const bytes2 = try tmp.dir.readFileAlloc(t.io, "out2/x.safetensors", ta, .limited(4096));
    try t.expect(std.mem.endsWith(u8, bytes2, std.mem.asBytes(&@as(f32, 0.75))));

    // Publishing p2 promotes best.2.safetensors -> best.safetensors, removes numeric generations
    // (best.1.safetensors, best.2.safetensors), and preserves unrelated best.backup.safetensors.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/best.1.safetensors", .data = "old-gen-1" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "work/best.backup.safetensors", .data = "keep-user-backup" });
    try work.publishSnapshots(t.io, p2);
    try t.expect(!(try exists(t.io, gen2_path)));
    try t.expect(!(try exists(t.io, try work.bestGenPath(ta, 1))));
    try t.expectEqualStrings("keep-user-backup", try tmp.dir.readFileAlloc(t.io, "work/best.backup.safetensors", ta, .limited(1024)));
    const out3 = try std.fs.path.join(ta, &.{ root, "out3" });
    try exportPack(a, t.io, &.{ .pack_dir = pack_dir, .work_dir = work_dir, .out_dir = out3, .export_which = .best }, work, p2, json);
    const bytes3 = try tmp.dir.readFileAlloc(t.io, "out3/x.safetensors", ta, .limited(4096));
    try t.expect(std.mem.endsWith(u8, bytes3, std.mem.asBytes(&@as(f32, 0.75))));
}

test "tune_host: arch_registry registers deepseek_v41 and mistral5" {
    var has_dsv41 = false;
    var has_m5 = false;
    for (arch_registry) |entry| {
        if (entry.arch == .deepseek_v41) has_dsv41 = true;
        if (entry.arch == .mistral5) has_m5 = true;
    }
    try std.testing.expect(has_dsv41 and has_m5);
}

const EigenSwaMockArch = struct {
    step_idx: usize = 0,
    eval_calls: usize = 0,
    patch_calls: usize = 0,
    pause_on_step_idx: ?usize = null,
    pause_work_dir: ?[]const u8 = null,
    fail_eval_on_call: ?usize = null,
    fail_eval_err: anyerror = error.NonfiniteTrainingLoss,
    fail_fold_on_call: ?usize = null,
    const specs = [_]types.ParamSpec{.{
        .unit_idx = 0,
        .key = "x",
        .tensor_name = "x",
        .group = .experts,
        .kind = .rel_f32,
        .shape = .{ 2, 0, 0, 0 },
        .ndim = 1,
        .numel = 2,
    }};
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
        p[0].data = try a.dupe(f32, &.{ 0.0, 0.0 });
        return p;
    }
    fn set(_: *anyopaque, _: []const f32) !void {}
    fn coverage(_: *anyopaque, _: types.PlanRef, ids: []const usize, _: usize, _: usize) !types.CoverageResult {
        return .{ .counts = try std.testing.allocator.dupe(u64, &.{ids.len}), .n_layers = 1, .n_experts = 1, .train_kl = 0, .tokens_evaluated = ids.len };
    }
    // Held-out target is (0.0, 2.0): x[0] gets a high-curvature noisy kick on the final step (v[0] >> v[1]),
    // while x[1] drifts steadily toward 2.0 with low curvature.
    fn eval(ptr: *anyopaque, p: []const types.ParamBuf, _: types.PlanRef, _: []const []const usize, _: usize) !types.EvalResult {
        const self: *EigenSwaMockArch = @ptrCast(@alignCast(ptr));
        const call = self.eval_calls;
        self.eval_calls += 1;
        if (self.fail_eval_on_call) |target| {
            if (call == target) return self.fail_eval_err;
        }
        const d0: f64 = @as(f64, p[0].data[0]) - 0.0;
        const d1: f64 = @as(f64, p[0].data[1]) - 2.0;
        return .{ .kl_sum = 40.0 * d0 * d0 + d1 * d1, .n_tokens = 1 };
    }
    fn forward(ptr: *anyopaque, _: []const types.ParamBuf, b: types.BatchView, _: usize, _: f32, g: []types.ParamBuf) !types.GradStepResult {
        const self: *EigenSwaMockArch = @ptrCast(@alignCast(ptr));
        const s = self.step_idx;
        self.step_idx += 1;
        if (self.pause_on_step_idx) |target| {
            if (s == target) {
                if (self.pause_work_dir) |wdir| {
                    var d = try cwd().openDir(std.testing.io, wdir, .{});
                    defer d.close(std.testing.io);
                    try d.writeFile(std.testing.io, .{ .sub_path = "PAUSE", .data = "" });
                }
            }
        }
        // High-magnitude spike on x[0] at the final step creates v[0] >> v[1] and kicks final x[0] away from 0,
        // while trailing ema[0] stays anchored near 0; low-curvature x[1] advances steadily toward +2.0.
        g[0].data[0] = if (s == 7) -10.0 else 0.0;
        g[0].data[1] = -0.01;
        return .{ .mean_kl = 1.0, .n_tokens = b.tokens.len };
    }
    fn patches(ptr: *anyopaque, a: std.mem.Allocator, p: []const types.ParamBuf) ![]types.OwnedPatch {
        const self: *EigenSwaMockArch = @ptrCast(@alignCast(ptr));
        const call = self.patch_calls;
        self.patch_calls += 1;
        if (self.fail_fold_on_call) |target| {
            if (call == target) return error.FoldSignOrZeroCorrupt;
        }
        const out = try a.alloc(types.OwnedPatch, 1);
        errdefer a.free(out);
        const name = try a.dupe(u8, "x");
        errdefer a.free(name);
        out[0] = .{ .tensor_name = name, .dtype = "F32", .shape = .{ 2, 0, 0, 0 }, .ndim = 1, .bytes = try a.dupe(u8, std.mem.sliceAsBytes(p[0].data)) };
        return out;
    }
    fn preflight(_: *anyopaque, _: std.mem.Allocator, _: types.PlanRef, _: usize) !types.PreflightInfo {
        return .{ .n_layers = 1, .hidden_dim = 1, .tuned_tensors_in_pack = 1, .shards_rewritten_bytes = 8 };
    }
    fn count(_: *const anyopaque) usize {
        return 9; // 8 train windows + 1 val window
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
    fn drive(self: *EigenSwaMockArch, cfg: *const types.TuneConfig) !void {
        try runWithAdapter(std.testing.allocator, std.testing.io, cfg, .{ .ptr = self, .vtable = &table }, .{ .ptr = self, .loadBatch = load, .windowCount = count, .windowTokens = length });
    }
};

test "tune_host: eigen-swa selection rules, end-to-end run, pause/resume parity, and export" {
    const t = std.testing;
    const a = t.allocator;

    // 1. Unit check of selected() across all eigen-swa promotion & fallback cases.
    {
        var sel_arena = std.heap.ArenaAllocator.init(a);
        defer sel_arena.deinit();
        const w = try Work.init(sel_arena.allocator(), "work");
        var p = Progress{ .target = 32, .best = 1.0, .accepted = true };
        try expectError(error.NoEigenSwaCheckpoint, selected(w, p, .eigen_swa));
        try t.expectEqualStrings(w.best, try selected(w, p, .auto));

        // Strictly beats best -> promoted for auto and explicit eigen-swa.
        p.eigen_swa_kl = 0.8;
        try t.expectEqualStrings(w.eigen_swa, try selected(w, p, .auto));
        try t.expectEqualStrings(w.eigen_swa, try selected(w, p, .eigen_swa));
        try t.expectEqualStrings(w.best, try selected(w, p, .best));

        // Tie or worse than best -> auto keeps best, explicit eigen-swa still selects eigen-swa.
        p.eigen_swa_kl = 1.0;
        try t.expectEqualStrings(w.best, try selected(w, p, .auto));
        try t.expectEqualStrings(w.eigen_swa, try selected(w, p, .eigen_swa));

        // Training never beat baseline (accepted == false), but eigen-swa beats baseline -> auto picks eigen-swa.
        p.accepted = false;
        p.eigen_swa_kl = 0.9;
        try t.expectEqualStrings(w.eigen_swa, try selected(w, p, .auto));
        // Neither beat baseline -> auto falls back to final.
        p.eigen_swa_kl = 1.1;
        try t.expectEqualStrings(w.final, try selected(w, p, .auto));
        try t.expect(isReservedWorkFile("eigen-swa.safetensors"));
    }

    // 2. End-to-end run with real AdamW, val scoring, --mode write --which auto / eigen-swa / best, and pause/resume parity.
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", ta);

    try tmp.dir.createDir(t.io, "source", .default_dir);
    try tmp.dir.createDir(t.io, "pack", .default_dir);
    {
        var d = try tmp.dir.openDir(t.io, "pack", .{});
        defer d.close(t.io);
        try d.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
        try d.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{}" });
        var b = pack_io.ShardBuilder.init(a);
        defer b.deinit();
        const zeros = [_]f32{ 0.0, 0.0 };
        try b.add("x", "F32", &.{2}, std.mem.sliceAsBytes(&zeros));
        try b.flush(t.io, d, "x.safetensors", &.{});
    }

    const pack_dir = try std.fs.path.join(ta, &.{ root, "pack" });
    const source_dir = try std.fs.path.join(ta, &.{ root, "source" });
    const work_cont = try std.fs.path.join(ta, &.{ root, "work_cont" });
    const work_plain = try std.fs.path.join(ta, &.{ root, "work_plain" });

    var cfg = Config{
        .pack_dir = pack_dir,
        .source_dir = source_dir,
        .work_dir = work_cont,
        .val_windows = 1,
        .batch_tokens = 1,
        .evals_per_epoch = 4,
        .lr = 0.05,
        .lr_schedule = .constant,
        .min_free_gb = 0,
        .eigen_swa = true,
    };
    var mock_cont = EigenSwaMockArch{};
    try mock_cont.drive(&cfg);

    // Verify run.json records eigen_swa: true, while a default run omits it cleanly.
    const run_eigen = try tmp.dir.readFileAlloc(t.io, "work_cont/run.json", ta, .limited(1 << 20));
    try t.expect(std.mem.indexOf(u8, run_eigen, "\"eigen_swa\":true") != null);
    // Extending --epochs on an Eigen-SWA work dir must be rejected with TuneWorkMismatch.
    {
        var cfg_ext = cfg;
        cfg_ext.epochs = 2;
        var mock_ext = EigenSwaMockArch{};
        try expectError(error.TuneWorkMismatch, mock_ext.drive(&cfg_ext));
    }
    {
        var cfg_plain = cfg;
        cfg_plain.work_dir = work_plain;
        cfg_plain.eigen_swa = false;
        var mock_plain = EigenSwaMockArch{};
        try mock_plain.drive(&cfg_plain);
        const run_plain = try tmp.dir.readFileAlloc(t.io, "work_plain/run.json", ta, .limited(1 << 20));
        try t.expect(std.mem.indexOf(u8, run_plain, "eigen_swa") == null);
        const prog_plain = try tmp.dir.readFileAlloc(t.io, "work_plain/progress.json", ta, .limited(4096));
        try t.expect(std.mem.indexOf(u8, prog_plain, "eigen_swa") == null);
        try t.expect(std.mem.indexOf(u8, prog_plain, "ema_steps") == null);
        try expectError(error.FileNotFound, tmp.dir.access(t.io, "work_plain/eigen-swa.safetensors", .{}));
    }

    // Check progress.json and eigen-swa.safetensors: Eigen-SWA strictly beats best on held-out val.
    const prog_raw = try tmp.dir.readFileAlloc(t.io, "work_cont/progress.json", ta, .limited(4096));
    const prog = try std.json.parseFromSliceLeaky(Progress, ta, prog_raw, .{});
    try t.expectEqual(@as(u32, 2), prog.ema_steps);
    try t.expect(prog.eigen_swa_kl != null);
    try t.expect(prog.eigen_swa_kl.? < prog.best);

    const eigen_snap_bytes = try tmp.dir.readFileAlloc(t.io, "work_cont/eigen-swa.safetensors", ta, .limited(64 << 10));
    var eigen_snap = try @import("../core/safetensors.zig").parse(a, eigen_snap_bytes);
    defer eigen_snap.deinit(a);
    const eigen_x = eigen_snap.tensors.get("x").?.bytes;
    try t.expectEqualStrings("eigen-swa", eigen_snap.metadata.get("tune_snapshot_kind").?);

    // --mode write with default eigen_swa == false (CLI write does not require --eigen-swa):
    // auto and eigen-swa both export eigen-swa weights; best and final export their own weights.
    const out_auto = try std.fs.path.join(ta, &.{ root, "out_auto" });
    const out_eigen = try std.fs.path.join(ta, &.{ root, "out_eigen" });
    const out_best = try std.fs.path.join(ta, &.{ root, "out_best" });
    const out_final = try std.fs.path.join(ta, &.{ root, "out_final" });
    for ([_]struct { which: types.ExportWhich, out: []const u8, sub: []const u8 }{
        .{ .which = .auto, .out = out_auto, .sub = "out_auto/x.safetensors" },
        .{ .which = .eigen_swa, .out = out_eigen, .sub = "out_eigen/x.safetensors" },
        .{ .which = .best, .out = out_best, .sub = "out_best/x.safetensors" },
        .{ .which = .final, .out = out_final, .sub = "out_final/x.safetensors" },
    }) |case| {
        var wcfg = cfg;
        wcfg.mode = .write;
        wcfg.source_dir = "";
        wcfg.eigen_swa = false;
        wcfg.export_which = case.which;
        wcfg.out_dir = case.out;
        try run(a, t.io, &wcfg);
        const shard_bytes = try tmp.dir.readFileAlloc(t.io, case.sub, ta, .limited(64 << 10));
        if (case.which == .auto or case.which == .eigen_swa) {
            try t.expect(std.mem.endsWith(u8, shard_bytes, eigen_x));
        } else {
            try t.expect(!std.mem.endsWith(u8, shard_bytes, eigen_x));
        }
    }

    // Swapping eigen-swa.safetensors and final.safetensors must be rejected at export via tune_snapshot_kind.
    {
        const final_snap_bytes = try tmp.dir.readFileAlloc(t.io, "work_cont/final.safetensors", ta, .limited(64 << 10));
        try tmp.dir.writeFile(t.io, .{ .sub_path = "work_cont/eigen-swa.safetensors", .data = final_snap_bytes });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "work_cont/final.safetensors", .data = eigen_snap_bytes });
        defer {
            tmp.dir.writeFile(t.io, .{ .sub_path = "work_cont/eigen-swa.safetensors", .data = eigen_snap_bytes }) catch {};
            tmp.dir.writeFile(t.io, .{ .sub_path = "work_cont/final.safetensors", .data = final_snap_bytes }) catch {};
        }
        var wcfg_swap = cfg;
        wcfg_swap.mode = .write;
        wcfg_swap.source_dir = "";
        wcfg_swap.eigen_swa = false;
        wcfg_swap.export_which = .eigen_swa;
        wcfg_swap.out_dir = try std.fs.path.join(ta, &.{ root, "out_swap_eigen" });
        try expectError(error.InvalidTuneCheckpoint, run(a, t.io, &wcfg_swap));
        wcfg_swap.export_which = .final;
        wcfg_swap.out_dir = try std.fs.path.join(ta, &.{ root, "out_swap_final" });
        try expectError(error.InvalidTuneCheckpoint, run(a, t.io, &wcfg_swap));
    }

    // Mid-tail pause at step 7 of 8 (ema_steps == 1) and resume reloads non-zero ema/ema_steps bit-identically.
    {
        const work_midtail = try std.fs.path.join(ta, &.{ root, "work_midtail" });
        try tmp.dir.createDir(t.io, "work_midtail", .default_dir);
        var cfg_mid = cfg;
        cfg_mid.work_dir = work_midtail;
        var mock_mid = EigenSwaMockArch{ .pause_on_step_idx = 6, .pause_work_dir = work_midtail };
        try expectError(error.TunePaused, mock_mid.drive(&cfg_mid));
        const mid_prog_raw = try tmp.dir.readFileAlloc(t.io, "work_midtail/progress.json", ta, .limited(4096));
        const mid_prog = try std.json.parseFromSliceLeaky(Progress, ta, mid_prog_raw, .{});
        try t.expectEqual(@as(u32, 7), mid_prog.step);
        try t.expectEqual(@as(u32, 1), mid_prog.ema_steps);
        try tmp.dir.deleteFile(t.io, "work_midtail/PAUSE");
        mock_mid.pause_on_step_idx = null;
        try mock_mid.drive(&cfg_mid);
        const mid_snap_bytes = try tmp.dir.readFileAlloc(t.io, "work_midtail/eigen-swa.safetensors", ta, .limited(64 << 10));
        var mid_snap = try @import("../core/safetensors.zig").parse(a, mid_snap_bytes);
        defer mid_snap.deinit(a);
        try t.expectEqualSlices(u8, eigen_x, mid_snap.tensors.get("x").?.bytes);
    }

    // Non-fatal fallback: candidate eval nonfinite error OR candidate fold corruption preserves state, best, and final.
    for ([_]struct { name: []const u8, fail_eval: ?usize, fail_fold: ?usize }{
        .{ .name = "work_eval_fail", .fail_eval = 5, .fail_fold = null },
        .{ .name = "work_fold_fail", .fail_eval = null, .fail_fold = 3 },
    }) |case| {
        const wdir = try std.fs.path.join(ta, &.{ root, case.name });
        var ccfg = cfg;
        ccfg.work_dir = wdir;
        var mock_fail = EigenSwaMockArch{
            .fail_eval_on_call = case.fail_eval,
            .fail_fold_on_call = case.fail_fold,
        };
        try mock_fail.drive(&ccfg);
        const p_sub = try std.fmt.allocPrint(ta, "{s}/progress.json", .{case.name});
        const e_sub = try std.fmt.allocPrint(ta, "{s}/eigen-swa.safetensors", .{case.name});
        const f_sub = try std.fmt.allocPrint(ta, "{s}/final.safetensors", .{case.name});
        const b_sub = try std.fmt.allocPrint(ta, "{s}/best.safetensors", .{case.name});
        const s_sub = try std.fmt.allocPrint(ta, "{s}/state.safetensors", .{case.name});
        const fp = try std.json.parseFromSliceLeaky(Progress, ta, try tmp.dir.readFileAlloc(t.io, p_sub, ta, .limited(4096)), .{});
        try t.expectEqual(@as(?f64, null), fp.eigen_swa_kl);
        try t.expect(fp.accepted);
        try expectError(error.FileNotFound, tmp.dir.access(t.io, e_sub, .{}));
        try tmp.dir.access(t.io, f_sub, .{});
        try tmp.dir.access(t.io, b_sub, .{});
        try tmp.dir.access(t.io, s_sub, .{});

        var wcfg = ccfg;
        wcfg.mode = .write;
        wcfg.source_dir = "";
        wcfg.eigen_swa = false;
        wcfg.export_which = .auto;
        wcfg.out_dir = try std.fs.path.join(ta, &.{ root, try std.fmt.allocPrint(ta, "{s}_out_auto", .{case.name}) });
        try run(a, t.io, &wcfg);
        wcfg.export_which = .final;
        wcfg.out_dir = try std.fs.path.join(ta, &.{ root, try std.fmt.allocPrint(ta, "{s}_out_final", .{case.name}) });
        try run(a, t.io, &wcfg);
        wcfg.export_which = .eigen_swa;
        wcfg.out_dir = try std.fs.path.join(ta, &.{ root, try std.fmt.allocPrint(ta, "{s}_out_eigen", .{case.name}) });
        try expectError(error.NoEigenSwaCheckpoint, run(a, t.io, &wcfg));
    }
}
