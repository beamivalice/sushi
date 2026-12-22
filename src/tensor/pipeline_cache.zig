//! Makes the pipelines of a manifest's recipes on worker threads, then hands them to the engine's tables. The workers
//! call only our own Metal binding, never MLX; the tables are filled by the inference thread, in `finish`.

const std = @import("std");
const metal = @import("../metal.zig");
const manifest = @import("../pipeline_manifest.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");
const io_util = @import("../io_util.zig");
const registry = @import("pipeline_registry.zig");
const stock = @import("stock.zig");

const Recipe = manifest.Recipe;
const gpa = std.heap.c_allocator;

pub const Report = struct {
    /// Pipelines now waiting for their first launch.
    made: usize = 0,
    failed: usize = 0,
    /// Pipelines the job's archive did not hold, made from `sushi.metallib` instead.
    archive_missed: usize = 0,
    first_error: [160]u8 = undefined,
    first_error_len: usize = 0,

    pub fn firstError(r: *const Report) []const u8 {
        return r.first_error[0..r.first_error_len];
    }
};

fn zdup(bytes: []const u8) ![:0]u8 {
    const out = try gpa.allocSentinel(u8, bytes.len, 0);
    @memcpy(out, bytes);
    return out;
}

pub const Archive = metal.BinaryArchive;

var archive_temp_seq = std.atomic.Value(u32).init(0);

pub fn openArchive(path: [:0]const u8) metal.Error!Archive {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_openArchive", @TypeOf(openArchive), .{path});
    const dev = try metal.device();
    return dev.newBinaryArchive(path);
}

pub fn lastMetalError() []const u8 {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_lastMetalError", @TypeOf(lastMetalError), .{});
    return metal.lastError();
}

pub fn writeArchiveAtomic(io: std.Io, path: [:0]const u8, ctx: anytype, comptime serialize_fn: fn (@TypeOf(ctx), [:0]const u8) anyerror!void) !void {
    var tmp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_path = try std.fmt.bufPrintSentinel(&tmp_buf, "{s}.{d}-{d}.tmp", .{ path, std.c.getpid(), archive_temp_seq.fetchAdd(1, .monotonic) }, 0);
    errdefer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    try serialize_fn(ctx, tmp_path);
    try std.Io.Dir.cwd().rename(tmp_path, std.Io.Dir.cwd(), path, io);
}

fn serializeMetalArchive(archive: Archive, tmp_path: [:0]const u8) !void {
    try archive.serialize(tmp_path);
}

/// Builds and atomically writes an `MTLBinaryArchive` at `path` for every stock/specialized recipe in `recipes`.
pub fn writeArchive(io_in: std.Io, recipes: []const Recipe, path: [:0]const u8) anyerror!usize {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_writeArchive", @TypeOf(writeArchive), .{ io_in, recipes, path });
    const io = io_util.local(io_in);
    const dev = try metal.device();
    const lib = try stock.lib(dev);
    const archive = try dev.newBinaryArchive(null);
    defer archive.release();
    var added: usize = 0;
    for (recipes) |r| {
        if (r.kind != .stock and r.kind != .stock_flags) continue;
        const function = try zdup(r.function);
        defer gpa.free(function);
        dev.addComputeToArchive(archive, lib, function, r.flags, r.ints) catch continue;
        added += 1;
    }
    if (added == 0) return 0;
    try writeArchiveAtomic(io, path, archive, serializeMetalArchive);
    return added;
}

pub const Job = struct {
    recipes: []const Recipe,
    pipelines: []?metal.Pipeline,
    skip: []bool,
    lib: ?metal.Library,
    archive: ?Archive = null,
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(usize) = .init(0),
    archive_missed: std.atomic.Value(usize) = .init(0),
    error_claimed: std.atomic.Value(bool) = .init(false),
    first_error: [160]u8 = undefined,
    first_error_len: usize = 0,
    handles: []std.Thread,
    started: usize = 0,

    fn fail(job: *Job, what: []const u8) void {
        _ = job.failed.fetchAdd(1, .monotonic);
        if (job.error_claimed.swap(true, .acq_rel)) return;
        const text = metal.lastError();
        const shown = if (text.len > 0) text else what;
        const n = @min(shown.len, job.first_error.len);
        @memcpy(job.first_error[0..n], shown[0..n]);
        job.first_error_len = n;
    }

    fn work(job: *Job) void {
        const dev = metal.device() catch {
            job.fail("no Metal device");
            return;
        };
        while (true) {
            const i = job.next.fetchAdd(1, .monotonic);
            if (i >= job.recipes.len) return;
            if (job.recipes[i].kind == .marker or job.skip[i]) continue;
            job.pipelines[i] = job.make(dev, job.recipes[i]) catch {
                job.fail(job.recipes[i].function);
                continue;
            };
        }
    }

    fn make(job: *Job, dev: *const metal.Device, r: Recipe) !metal.Pipeline {
        const function = try zdup(r.function);
        defer gpa.free(function);
        switch (r.kind) {
            .source => return error.MetalCompile,
            .stock, .stock_flags => {
                const lib = job.lib orelse return error.MetalUnavailable;
                // A stock recipe carries no constants, as `writeArchive` adds it.
                const arch = job.archive orelse return dev.pipelineOfConstants(lib, function, r.flags, r.ints);
                // A miss is asked for by name: Metal would compile it in silence, and the archive would stay short.
                return dev.pipelineFromArchive(arch, lib, function, r.flags, r.ints, true) catch {
                    const p = try dev.pipelineOfConstants(lib, function, r.flags, r.ints);
                    _ = job.archive_missed.fetchAdd(1, .monotonic);
                    return p;
                };
            },
            .marker => unreachable,
        }
    }
};

/// Starts making the pipelines of `recipes` on up to `threads` threads. The recipes outlive `finish`.
pub fn start(recipes: []const Recipe, threads: usize) anyerror!*Job {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_start", @TypeOf(start), .{ recipes, threads });
    return startWithArchive(recipes, threads, null);
}

/// `start` backed by an optional `MTLBinaryArchive` (`archive` must outlive `finish`).
/// Recipes already loaded in `stock` are skipped before spawning workers so in-process reloads avoid duplicate Metal work.
pub fn startWithArchive(recipes: []const Recipe, threads: usize, archive: ?Archive) anyerror!*Job {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_startWithArchive", @TypeOf(startWithArchive), .{ recipes, threads, archive });
    const dev = try metal.device();
    const skip = try gpa.alloc(bool, recipes.len);
    errdefer gpa.free(skip);
    var needs_lib = false;
    var to_make: usize = 0;
    for (recipes, 0..) |r, i| {
        const is_stock = r.kind == .stock or r.kind == .stock_flags;
        const already = is_stock and stock.has(r.key);
        skip[i] = already;
        if (!already and r.kind != .marker) {
            to_make += 1;
            if (is_stock) needs_lib = true;
        }
    }
    const job = try gpa.create(Job);
    errdefer gpa.destroy(job);
    const results = try gpa.alloc(?metal.Pipeline, recipes.len);
    errdefer gpa.free(results);
    @memset(results, null);
    const worker_n = if (to_make == 0) 0 else @max(1, @min(threads, to_make));
    const handles = try gpa.alloc(std.Thread, worker_n);
    errdefer gpa.free(handles);
    job.* = .{ .recipes = recipes, .pipelines = results, .skip = skip, .lib = if (needs_lib) try stock.lib(dev) else null, .archive = archive, .handles = handles };
    for (handles) |*h| {
        h.* = std.Thread.spawn(.{}, Job.work, .{job}) catch break;
        job.started += 1;
    }
    // Workers that could not start leave their share to the ones that did; with none, this thread does it all.
    if (to_make > 0 and job.started == 0) Job.work(job);
    return job;
}

/// Waits for the workers and installs what they made. A recipe that did not make is counted and named, not installed.
pub fn finish(job: *Job) Report {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_finish", @TypeOf(finish), .{job});
    for (job.handles[0..job.started]) |t| t.join();
    defer {
        gpa.free(job.handles);
        gpa.free(job.pipelines);
        gpa.free(job.skip);
        gpa.destroy(job);
    }
    var report: Report = .{ .failed = job.failed.load(.acquire), .archive_missed = job.archive_missed.load(.acquire) };
    @memcpy(report.first_error[0..job.first_error_len], job.first_error[0..job.first_error_len]);
    report.first_error_len = job.first_error_len;
    for (job.recipes, job.pipelines, job.skip) |r, made, skipped| {
        if (skipped) {
            report.made += 1;
            continue;
        }
        const p = made orelse {
            if (r.kind == .marker) registry.putMarker(r) catch {
                report.failed += 1;
            };
            continue;
        };
        const kept = switch (r.kind) {
            .stock, .stock_flags => stock.preload(r, p),
            .source, .marker => unreachable,
        } catch {
            p.release();
            report.failed += 1;
            continue;
        };
        // The same pipeline was already there: this copy is not needed.
        if (!kept) p.release();
        report.made += 1;
    }
    return report;
}

/// Cancels/joins a running job without installing its pipelines (for error unwind paths).
pub fn abort(job: *Job) void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("pc_abort", @TypeOf(abort), .{job});
    for (job.handles[0..job.started]) |t| t.join();
    for (job.pipelines) |made| if (made) |p| p.release();
    gpa.free(job.handles);
    gpa.free(job.pipelines);
    gpa.free(job.skip);
    gpa.destroy(job);
}

