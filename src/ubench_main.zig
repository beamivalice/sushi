//! `sushi-ubench`: the microbench binary. It owns the registry, the CLI and the quiet-box steps; the bench bodies
//! are `trellis_ubench/ubench.zig` and its siblings, and the pure half (tables, JSON, compare) is ubench_report.zig. A bench
//! is never a test: the exit code says whether it measured, never how fast.
//! Docs: process-ubench.md.
const std = @import("std");
const builtin = @import("builtin");
const stamp = @import("ubench_stamp");
// pub: src/trellis and src/trellis_ubench reach mlx, log, io_util and the bench types through this host root.
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const tensor = @import("tensor.zig");
pub const metal = @import("metal.zig");
pub const timeline = @import("timeline_trace.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const engine_backend = @import("engine_backend.zig");
pub const scheduler_backend = @import("scheduler_backend.zig");
pub const model_load_billing_backend = @import("model_load_billing_backend.zig");
pub const trunk_kld_backend = @import("trunk_kld_backend.zig");
pub const text_chat_backend = if (unit_split.call_text_chat_extern) struct {} else @import("text_chat_backend.zig");
pub const engram_backend = if (unit_split.call_engram_extern) struct {} else @import("engram_backend.zig");
pub const kv_cache_io_backend = if (unit_split.call_kv_cache_io_extern) struct {} else @import("kv_cache_io_backend.zig");
pub const expert_io_tp_backend = if (unit_split.call_expert_io_tp_extern) struct {} else @import("expert_io_tp_backend.zig");
pub const media_backend = if (unit_split.call_media_extern) struct {} else @import("media_backend.zig");
pub const arch_registry_test = @import("arch/registry.zig");
pub const report = @import("ubench_report.zig");
const box = @import("bench_box.zig");
const trellis_ubench = @import("sushi_trellis_ubench").ubench;
const shared = @import("ubench_shared.zig");
const encoder = @import("sushi_bento");
const arch_registry = @import("arch/registry.zig");
const metallib_path = @import("metallib_path.zig");

comptime {
    @import("engine_digest_root.zig").exportRoot(@This(), "");
    if (unit_split.call_metallib_extern)
        _ = &@import("sushi_device").state_cell.keep
    else
        @import("metallib_resolve_root.zig").exportRoot(@This());
    if (unit_split.units_enabled) {
        @import("test_units_host.zig").exportGpuTestHost();
        @import("arch/registry.zig").exportForTestUnits();
    } else {
        @import("arch/registry.zig").exportRoot(@This());
    }
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

/// Point `SUSHI_METALLIB` at `../lib/sushi-ubench.metallib` beside `sushi-ubench` when the caller
/// has not set `SUSHI_METALLIB`, so ubench-only link kernels resolve without shipping in `sushi.metallib`.
fn initUbenchMetallib() void {
    if (std.c.getenv("SUSHI_METALLIB")) |v| if (v[0] != 0) return;
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    const exe = metallib_path.imagePath(&exe_buf) orelse return;
    const dir = std.fs.path.dirname(exe) orelse return;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const rels = [_][]const u8{ "../lib/sushi-ubench.metallib", "lib/sushi-ubench.metallib", "sushi-ubench.metallib" };
    for (rels) |rel| {
        const path = std.fmt.bufPrintSentinel(&path_buf, "{s}/{s}", .{ dir, rel }, 0) catch continue;
        if (std.c.access(path.ptr, std.c.F_OK) == 0) {
            _ = setenv("SUSHI_METALLIB", path.ptr, 0);
            return;
        }
    }
}

/// The microbenches the built archs declare (`ubench` in `arch/registry.zig`).
const arch_benches = blk: {
    var out: []const report.Bench = &.{};
    for (std.meta.tags(arch_registry.Tag)) |t| {
        const U = arch_registry.Ubench(t);
        if (@hasDecl(U, "benches")) out = out ++ U.benches;
    }
    break :blk out[0..out.len].*;
};

/// Arch `sharedFold` callbacks registered into `ubench_shared` at startup so `ubench_shared.zig`
/// stays free of `arch/registry.zig`.
const arch_shared_folds = blk: {
    var out: []const shared.SharedFoldEntry = &.{};
    for (std.meta.tags(arch_registry.Tag)) |t| {
        const U = arch_registry.Ubench(t);
        if (@hasDecl(U, "sharedFold")) {
            out = out ++ &[_]shared.SharedFoldEntry{.{ .name = @tagName(t), .run = U.sharedFold }};
        }
    }
    break :blk out[0..out.len].*;
};

const registry = [_]report.Bench{
    trellis_ubench.dsv41_experts,
    trellis_ubench.dsv41_tail_routed,
    trellis_ubench.dsv41_shared_prefill,
} ++ arch_benches ++ [_]report.Bench{
    trellis_ubench.decode_chain,
    trellis_ubench.pair1_w16_decode,
    trellis_ubench.pair1_w18_decode,
    trellis_ubench.grouped_decode,
    trellis_ubench.moe_layer,
    trellis_ubench.prefill_gemm,
    trellis_ubench.dense_i8_prefill,
    trellis_ubench.moe_i8_prefill,
    trellis_ubench.trellis_row32_i8_bench,
    trellis_ubench.trunk_rows,
    trellis_ubench.wo_pair,
    trellis_ubench.trunk_launches,
    trellis_ubench.routed_t1,
} ++ [_]report.Bench{
    trellis_ubench.exl3_rate_groups,
    trellis_ubench.exl3_rate_groups_rows,
    encoder.ubench.factor,
    encoder.ubench.search,
    encoder.ubench.pair1,
} ++ shared.benches;

comptime {
    @setEvalBranchQuota(100_000);
    if (report.duplicateName(&registry)) |name| @compileError("the bench registry lists " ++ name ++ " twice");
}

const exit_bad_args = 2;
const exit_refused = 3;
const fan_renew_s = 300;
const queue_log_s = 30;

var cancelled: std.atomic.Value(bool) = .init(false);
var fan_io: ?std.Io = null;
var fan_renew_at_ms: i64 = 0;
var fan_alloc: std.mem.Allocator = undefined;

fn onSignal(_: std.posix.SIG) callconv(.c) void {
    cancelled.store(true, .release);
    const pid = box.acquiring_pid.load(.acquire);
    if (pid > 0) std.posix.kill(pid, .TERM) catch {};
}

fn installSignals() void {
    const act: std.posix.Sigaction = .{ .handler = .{ .handler = onSignal }, .mask = std.posix.sigemptyset(), .flags = 0 };
    std.posix.sigaction(std.posix.SIG.INT, &act, null);
    std.posix.sigaction(std.posix.SIG.TERM, &act, null);
}

/// A request for max fans lasts 15 minutes; a long run renews it every 5.
fn renewFans() void {
    const io = fan_io orelse return;
    const now = io_util.nowMsMonotonic(io);
    if (now < fan_renew_at_ms) return;
    box.fansMax(fan_alloc, io);
    fan_renew_at_ms = now + fan_renew_s * 1000;
}

fn writeStdout(io: std.Io, text: []const u8) !void {
    var buf: [4096]u8 = undefined;
    var w = std.Io.File.stdout().writerStreaming(io, &buf);
    try w.interface.writeAll(text);
    try w.interface.flush();
}

fn fail(code: u8, comptime fmt: []const u8, args: anytype) noreturn {
    log.err("sushi-ubench: " ++ fmt ++ "\n", args);
    std.process.exit(code);
}

pub fn main(init: std.process.Init) !void {
    shared.shared_fold_entries = &arch_shared_folds;
    const io = init.io;
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    const a = arena_state.allocator();

    var argv: std.ArrayList([]const u8) = .empty;
    var it = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    while (it.next()) |arg| try argv.append(a, try a.dupe(u8, arg));
    const args = argv.items[1..];

    var msg: []const u8 = "";
    const cmd = report.parse(a, args, &msg) catch |e| switch (e) {
        error.BadArgs => {
            if (args.len == 0) {
                try writeStdout(io, report.USAGE);
                std.process.exit(exit_bad_args);
            }
            log.err("sushi-ubench: {s}\n\n{s}", .{ msg, report.USAGE });
            std.process.exit(exit_bad_args);
        },
        else => return e,
    };
    switch (cmd) {
        .help => try writeStdout(io, report.USAGE),
        .list => |scope| {
            var aw: std.Io.Writer.Allocating = .init(a);
            try report.writeList(&aw.writer, &registry, scope);
            try writeStdout(io, aw.written());
        },
        .compare => |files| try runCompare(a, io, files),
        .run => |ra| {
            initUbenchMetallib();
            try runBenches(a, io, ra);
        },
    }
}

fn readResult(a: std.mem.Allocator, io: std.Io, path: []const u8) report.Result {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28)) catch |e| fail(1, "{s}: {s}", .{ path, @errorName(e) });
    return report.fromJson(a, bytes) catch |e| fail(1, "{s}: not a sushi-ubench result ({s})", .{ path, @errorName(e) });
}

fn runCompare(a: std.mem.Allocator, io: std.Io, files: [2][]const u8) !void {
    const x = readResult(a, io, files[0]);
    const y = readResult(a, io, files[1]);
    var aw: std.Io.Writer.Allocating = .init(a);
    report.compare(&aw.writer, a, x, y) catch |e| switch (e) {
        error.DifferentBench => fail(1, "the results are of different benches: {s} and {s}", .{ x.bench, y.bench }),
        error.ContendedMix => fail(1, "refusing to compare a contended result with a quiet one", .{}),
        else => return e,
    };
    try writeStdout(io, aw.written());
}

const Box = struct {
    a: std.mem.Allocator,
    io: std.Io,
    repo: []const u8,
    lock_script: []const u8,
    quiet: []const u8,
    contended: bool,

    /// The facts the quiet box refuses on before it queues for the lock; a contended run reads none of them. Other GPU
    /// jobs are judged once the lock is ours (`waitForGpuJobs`), so a locked job ahead in the queue is waited for.
    fn refusal(self: Box, buf: []u8) ?[]const u8 {
        if (self.contended) return null;
        var facts: box.Facts = .{ .dirty = stamp.dirty, .pri = box.priority(self.a, self.io), .power = box.power(self.a, self.io) };
        const head = box.runOut(self.a, self.io, &.{ "git", "-C", self.repo, "rev-parse", "HEAD" });
        const now = if (head) |h| std.mem.trim(u8, h, " \n\r\t") else "unreadable";
        if (!std.mem.eql(u8, now, stamp.commit)) facts.stale = std.fmt.allocPrint(self.a, "built from {s}, HEAD is {s}", .{ shortSha(stamp.commit), shortSha(now) }) catch "commit differs";
        return box.firstRefusal(facts, buf);
    }

    /// The live GPU jobs still running after `box.gpu_job_grace_s` with the lock held, or null once none is left.
    fn waitForGpuJobs(self: Box) ?[]u8 {
        var waited: u32 = 0;
        while (!cancelled.load(.acquire)) {
            const jobs = box.liveGpuJobs(self.a, self.io);
            switch (box.gpuJobsVerdict(jobs != null, waited)) {
                .go => return null,
                .refuse => return jobs,
                .wait => {},
            }
            self.a.free(jobs.?);
            if (waited % queue_log_s == 0) log.info("[ubench] lock held, waiting for a GPU job to exit\n", .{});
            std.Io.sleep(self.io, .fromSeconds(5), .real) catch {};
            waited += 5;
        }
        return null;
    }

    fn waitForBuilds(self: Box) void {
        var waited: u32 = 0;
        while (box.buildsRunning(self.a, self.io) and !cancelled.load(.acquire)) {
            if (waited % queue_log_s == 0) log.info("[ubench] waiting for zig/clang/ld to end (QUIET is set)\n", .{});
            std.Io.sleep(self.io, .fromSeconds(5), .real) catch {};
            waited += 5;
        }
    }
};

fn shortSha(sha: []const u8) []const u8 {
    return sha[0..@min(sha.len, 8)];
}

fn runBenches(a: std.mem.Allocator, io: std.Io, ra: report.RunArgs) !void {
    if (builtin.mode != .fast) fail(exit_refused, "built in {s}: a Debug or safe build gives fake regressions, build with `zig build ubench`", .{@tagName(builtin.mode)});
    var msg: []const u8 = "";
    const selected = report.select(a, &registry, ra, &msg) catch |e| switch (e) {
        error.BadArgs => fail(exit_bad_args, "{s}", .{msg}),
        else => return e,
    };
    for (selected.skipped) |name| log.warn("[ubench] SKIPPED {s}: it needs a pack and the run has no --pack\n", .{name});

    const home = std.mem.span(std.c.getenv("HOME") orelse fail(1, "HOME is not set", .{}));
    const b: Box = .{
        .a = a,
        .io = io,
        .repo = stamp.repo,
        .lock_script = try std.fs.path.join(a, &.{ stamp.repo, "scripts", "gpu-lock.sh" }),
        .quiet = try box.quietPath(a),
        .contended = ra.contended,
    };
    var refusal_buf: [512]u8 = undefined;
    if (b.refusal(&refusal_buf)) |why| fail(exit_refused, "{s}", .{why});

    if (!tensor.streamIsGpu(tensor.gpuStream())) fail(exit_refused, "no Metal GPU stream", .{});
    installSignals();
    fan_io = io;
    fan_alloc = a;

    const out_dir = ra.out orelse try std.fs.path.join(a, &.{ home, ".sushi", "runs", "ubench" });
    var all_valid = true;
    for (selected.plans) |plan| {
        const result = runOne(a, io, b, ra, plan) catch |e| switch (e) {
            error.Interrupted => std.process.exit(130),
            else => fail(1, "{s}: {s}", .{ plan.bench.name, @errorName(e) }),
        };
        var aw: std.Io.Writer.Allocating = .init(a);
        try report.renderTable(&aw.writer, a, result);
        try aw.writer.writeByte('\n');
        try writeStdout(io, aw.written());
        const file = try std.fmt.allocPrint(a, "{s}-{s}-{s}.json", .{ result.bench, result.stamps.commit[0..@min(7, result.stamps.commit.len)], result.stamps.time });
        const path = try std.fs.path.join(a, &.{ out_dir, file });
        try io_util.makeDirPath(io, out_dir);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = try report.toJson(a, result) });
        log.info("[ubench] {s}\n", .{path});
        if (std.mem.startsWith(u8, result.validity, "invalid:")) all_valid = false;
    }
    if (!all_valid) fail(1, "an invalid run: the arms disagreed or a check failed (the JSON is kept)", .{});
}

/// One bench under the quiet box: lock, then (unless contended) QUIET, builds gone, AC, cool die, then the body.
fn runOne(a: std.mem.Allocator, io: std.Io, b: Box, ra: report.RunArgs, plan: report.Plan) !report.Result {
    const bench = plan.bench;
    const owner = try std.fmt.allocPrint(a, "ubench:{s}", .{bench.name});
    box.lockAcquire(io, b.lock_script, owner) catch |e| {
        if (cancelled.load(.acquire)) return error.Interrupted;
        return e;
    };
    defer box.lockRelease(io, b.lock_script, owner);
    if (!b.contended) if (b.waitForGpuJobs()) |jobs| {
        box.lockRelease(io, b.lock_script, owner);
        fail(exit_refused, "another GPU job is live outside the GPU lock ({s})", .{std.mem.trim(u8, jobs, " \r\n")});
    };
    if (cancelled.load(.acquire)) return error.Interrupted;

    var die_start: ?f64 = null;
    if (!b.contended) {
        try box.quietTouch(io, b.quiet);
        defer box.quietRemove(io, b.quiet);
        b.waitForBuilds();
        if (cancelled.load(.acquire)) return error.Interrupted;
        if (box.power(a, io) != .ac) fail(exit_refused, "not on AC power", .{});
        const cool = box.cooldown(a, io);
        die_start = cool.end_c;
        fan_renew_at_ms = io_util.nowMsMonotonic(io) + fan_renew_s * 1000;
        defer box.fansAuto(a, io);
        return measure(a, io, b, ra, plan, owner, die_start);
    }
    return measure(a, io, b, ra, plan, owner, box.readDie(a, io));
}

fn measure(a: std.mem.Allocator, io: std.Io, b: Box, ra: report.RunArgs, plan: report.Plan, owner: []const u8, die_start: ?f64) !report.Result {
    var run: report.Run = .{
        .a = a,
        .plan = plan,
        .rounds = ra.rounds orelse report.default_rounds,
        .steps_override = ra.steps,
        .pack = ra.pack,
        .cancel = &cancelled,
        .after_sample = if (b.contended) null else renewFans,
    };
    try plan.bench.run(&run);
    const die_end = box.readDie(a, io);
    const st = try stamps(a, io, b, owner, die_start, die_end);
    return run.finish(st);
}

fn stamps(a: std.mem.Allocator, io: std.Io, b: Box, owner: []const u8, die_start: ?f64, die_end: ?f64) !report.Stamps {
    const exe = try std.process.executablePathAlloc(io, a);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, exe, a, .limited(1 << 30));
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    const file_stat = try std.Io.Dir.cwd().statFile(io, exe, .{});
    const secs = file_stat.mtime.toSeconds();
    return .{
        .commit = try a.dupe(u8, shortSha(stamp.commit)),
        .dirty = stamp.dirty,
        .sha256 = try a.dupe(u8, hex[0..12]),
        .mtime = try report.formatTime(a, secs, true),
        .chip = try chipText(a, io),
        .qos = box.priority(a, io),
        .power = @tagName(box.power(a, io)),
        .die_start_c = die_start,
        .die_end_c = die_end,
        .lock = owner,
        .contended = b.contended,
        .time = try report.formatTime(a, io_util.nowSecs(io), false),
    };
}

fn chipText(a: std.mem.Allocator, io: std.Io) ![]const u8 {
    const brand = if (box.runOut(a, io, &.{ "sysctl", "-n", "machdep.cpu.brand_string" })) |t| std.mem.trim(u8, t, " \n") else "unknown chip";
    const mem = if (box.runOut(a, io, &.{ "sysctl", "-n", "hw.memsize" })) |t| std.fmt.parseInt(u64, std.mem.trim(u8, t, " \n"), 10) catch 0 else 0;
    const os = if (box.runOut(a, io, &.{ "sw_vers", "-productVersion" })) |t| std.mem.trim(u8, t, " \n") else "?";
    return std.fmt.allocPrint(a, "{s} {d} GB, macOS {s}", .{ brand, mem >> 30, os });
}
