//! The Sushi Cooler contract's manifest cells: what a load's pipeline manifest records of its served warm, under
//! which pack, shape and settings a later load takes it, and what a request compiled late leaves for the next load.
//! The runner and the shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const arch_handle = @import("arch/handle.zig");
const test_support = @import("test_support.zig");
const cooler_lifecycle = @import("model_load/cooler_lifecycle.zig");
const load_warmup = @import("model_load/warmup.zig");
const arch_sched = @import("arch/sched.zig");
const io = std.Io.Threaded.global_single_threaded.io();
const contract = @import("cooler_contract_test.zig");
const expectError = @import("test_expect.zig").expectError;
const Load = contract.Load;
const Served = contract.Served;
const eachArch = contract.eachArch;

fn isLedgerArch(comptime C: type, dir: []const u8) !bool {
    var cfg = try contract.prepareConfig(C, dir, true);
    defer cfg.deinit(testing.allocator);
    return @import("billing/ledger_plan.zig").ledgerArch(&cfg);
}

const WarmOpts = struct {
    chunk: u32 = 0,
    no_drafter: bool = false,
    mtp_written: bool = false,

    fn apply(self: WarmOpts, config: *@import("model.zig").ModelConfig) void {
        if (self.no_drafter) {
            config.overrides.mtp = false;
            config.stream_mtp_head = false;
        }
    }
};

/// Process-local in-memory cache of manifests written by an earlier test's real cold warm (plus its optional
/// `longest_asked` reading and warmed greedy tokens), so later tests that only need a pre-existing written manifest
/// seed their fresh `tmpDir` in microseconds while remaining 100% standalone when filtered individually.
const SeedCache = struct {
    const File = struct { path: []u8, data: []u8 };
    const Entry = struct {
        dir: []u8,
        chunk: u32,
        no_drafter: bool = false,
        mtp_written: bool = false,
        files: []File,
        longest_asked: ?u64 = null,
        prompt_tokens: ?[]u32 = null,
    };
    var entries: [12]Entry = undefined;
    var count: usize = 0;

    fn find(dir: []const u8, opts: WarmOpts) ?*Entry {
        for (entries[0..count]) |*e| if (e.chunk == opts.chunk and e.no_drafter == opts.no_drafter and e.mtp_written == opts.mtp_written and std.mem.eql(u8, e.dir, dir)) return e;
        return null;
    }

    fn capture(dir: []const u8, opts: WarmOpts, src: std.Io.Dir, longest_asked: ?u64, tokens: ?[]const u32) !void {
        if (find(dir, opts) != null or count == entries.len) return;
        const a = std.heap.smp_allocator;
        var list: std.ArrayList(File) = .empty;
        errdefer {
            for (list.items) |f| {
                a.free(f.path);
                a.free(f.data);
            }
            list.deinit(a);
        }
        var walker = try src.walk(a);
        defer walker.deinit();
        while (try walker.next(io)) |e| if (e.kind == .file) {
            const path = try a.dupe(u8, e.path);
            errdefer a.free(path);
            const data = try src.readFileAlloc(io, e.path, a, .limited(64 << 20));
            errdefer a.free(data);
            try list.append(a, .{ .path = path, .data = data });
        };
        if (list.items.len == 0) return;
        const dir_copy = try a.dupe(u8, dir);
        errdefer a.free(dir_copy);
        const tok_copy: ?[]u32 = if (tokens) |t| try a.dupe(u32, t) else null;
        errdefer if (tok_copy) |t| a.free(t);
        entries[count] = .{
            .dir = dir_copy,
            .chunk = opts.chunk,
            .no_drafter = opts.no_drafter,
            .mtp_written = opts.mtp_written,
            .files = try list.toOwnedSlice(a),
            .longest_asked = longest_asked,
            .prompt_tokens = tok_copy,
        };
        count += 1;
    }

    fn setPromptTokens(dir: []const u8, opts: WarmOpts, tokens: []const u32) !void {
        const e = find(dir, opts) orelse return;
        if (e.prompt_tokens != null) return;
        e.prompt_tokens = try std.heap.smp_allocator.dupe(u32, tokens);
    }

    fn seed(dir: []const u8, opts: WarmOpts, dst: std.Io.Dir) !?*const Entry {
        const e = find(dir, opts) orelse return null;
        for (e.files) |f| {
            if (std.fs.path.dirname(f.path)) |parent| try dst.createDirPath(io, parent);
            try dst.writeFile(io, .{ .sub_path = f.path, .data = f.data });
        }
        return e;
    }

    /// Captures a single manifest key's subdirectory from `root` into `SeedCache`, isolating it from sibling packs.
    fn captureKey(dir: []const u8, opts: WarmOpts, root: std.Io.Dir, key: @import("pipeline_manifest.zig").Key) !void {
        if (find(dir, opts) != null) return;
        var isolated = testing.tmpDir(.{ .iterate = true });
        defer isolated.cleanup();
        var name_buf: [@import("pipeline_manifest.zig").Key.dir_len]u8 = undefined;
        const sub = key.dirName(&name_buf);
        var src = try root.openDir(io, sub, .{ .iterate = true });
        defer src.close(io);
        try isolated.dir.createDirPath(io, sub);
        var dst = try isolated.dir.openDir(io, sub, .{ .iterate = true });
        defer dst.close(io);
        try copyTree(src, dst);
        try capture(dir, opts, isolated.dir, null, null);
    }
};

const WarmEntered = struct { runs: u32, drafts: bool };

/// Runs the real manifest settle + `warmServed` marker check on an already-loaded `cooler`, aborting `warmServed` on
/// its first checked MLX call once `runs_for_test` increments so multi-setting checks do not reload weights or reopen
/// the D97 ledger just to verify a marker miss.
fn warmEnteredOnLoaded(cooler: *Load, drafter: ?@import("generate.zig").MtpHeadRef) !u32 {
    const cooler_warm = @import("cooler_warm.zig");
    defer mlx.fault.disarm();
    const job = cooler_lifecycle.JobTurn.begin(cooler.h, &cooler.config);
    defer job.end();
    var pipelines = cooler_lifecycle.beginPipelines(io, cooler.a, &cooler.config);
    defer if (pipelines) |*p| p.deinit();
    @import("arch/handle.zig").warmBegins(cooler.xfm);
    const before = cooler_warm.runsForTestPtr().*;
    mlx.fault.arm(1);
    const r = cooler_warm.warmServed(io, cooler.a, cooler.xfm, drafter);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    const runs = cooler_warm.runsForTestPtr().* - before;
    if (r) |_| {} else |e| {
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
        if (runs == 0 or !fired) return e;
    }
    if (mlx.errorPending()) {
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
        return error.UnexpectedLatchedError;
    }
    return runs;
}

/// Loads `dir` under the current `root_hook` and MTP/chunk settings through the real manifest settle + `warmServed`
/// marker check, aborting `warmServed` on its first checked MLX call once `runs_for_test` increments so tests verifying
/// that a marker was NOT taken do not spend seconds executing arch warmups or all 50 warm requests after proving the miss.
fn warmEnteredOpts(comptime C: type, dir: []const u8, opts: WarmOpts) !WarmEntered {
    const cooler_warm = @import("cooler_warm.zig");
    const settings = @import("settings_resolve.zig");
    const was = settings.shared().launch;
    if (opts.chunk != 0) settings.shared().launch = .{ .prefill_chunk_max = opts.chunk, .prefill_chunk_min = opts.chunk };
    defer settings.shared().launch = was;
    defer mlx.fault.disarm();

    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    opts.apply(&cooler.config);
    try cooler.load(dir);
    defer cooler.close();

    const job = cooler_lifecycle.JobTurn.begin(cooler.h, &cooler.config);
    defer job.end();
    const kv = @import("billing/policy.zig").kvCacheForLaunch(&cooler.config, null).config;
    try cooler.xfm.cache.reinit(cooler.config.num_hidden_layers, kv);
    const mtp_on = cooler.mtpOn();
    if (mtp_on) _ = try @import("arch/handle.zig").buildDraftRerank(cooler.xfm);
    const policy = @import("mtp_policy.zig");
    const verify_cap: ?u32 = if (mtp_on) @min(policy.resolveMtpDepthCapForProfile(0, .generic), policy.mtpVerifyDraftsMax(&cooler.config)) else null;
    // Settle the manifest before `openLedger` (matching `LoadTransaction.settlePipelines`) so `settledScope()` and
    // settled markers are live and `planRecord` can reload any matching `.plan.bin` envelope; skip arch/verify/spec
    // warmups since `warmServed`'s marker check depends only on settled markers, ledger chunk, config, and drafter ref.
    var pipelines = cooler_lifecycle.beginPipelines(io, cooler.a, &cooler.config);
    defer if (pipelines) |*p| p.deinit();
    try cooler_lifecycle.openLedger(&cooler.config, cooler.xfm, cooler.before, true, null);
    @import("arch/handle.zig").warmBegins(cooler.xfm);

    const drafter = @import("generate.zig").MtpHeadRef.fromModel(cooler.xfm, verify_cap != null, null);
    const before = cooler_warm.runsForTestPtr().*;
    mlx.fault.arm(1);
    const r = cooler_warm.warmServed(io, cooler.a, cooler.xfm, drafter);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    const runs = cooler_warm.runsForTestPtr().* - before;
    if (r) |_| {} else |e| {
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
        // Propagate any failure before `warmServed` entered its requests (e.g. WarmChunkDoesNotFit) or not caused by
        // the injected abort fault.
        if (runs == 0 or !fired) return e;
    }
    if (mlx.errorPending()) {
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
        return error.UnexpectedLatchedError;
    }
    return .{ .runs = runs, .drafts = drafter != null };
}

test "cooler contract: a pipeline a Cooler request compiles late is written to the load's manifest, for the next load to make ahead" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (try isLedgerArch(C, dir)) return error.SkipZigTest;
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            var cooler: Load = undefined;
            try cooler.open(C, dir, true);
            defer cooler.close();
            const key = shared.writtenKey() orelse return error.NoManifestWritten;
            // Capture the clean default-shape manifest before any request runs (so `SeedCache` can never capture a
            // late-rewritten manifest or the synthetic late op below), then record its warmed tokens.
            if (SeedCache.find(dir, .{}) == null) {
                const asked = if (cooler_warm.longestForTestPtr().*) |l| l.asked else null;
                try SeedCache.capture(dir, .{}, tmp.dir, asked, null);
                var sv: Served = undefined;
                try sv.init(&cooler, dir);
                defer sv.deinit();
                var from: u32 = 0;
                var full = try sv.request(ids[0..@min(ids.len, 20)], 12, &from);
                defer full.deinit(testing.allocator);
                try SeedCache.setPromptTokens(dir, .{}, full.items);
            }
            {
                // A kernel no warm makes: a unary op over int16, made by a cell's own ops, which a served request on
                // the ledger never asks of its closed pool.
                mlx.engine.allowLatePipelines("this cell compiles a late int16 unary op to verify manifest rewrite");
                const turn = test_support.openTurn(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                const vals = [_]i16{ -3, 4, -5, 6 };
                const x = mlx.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .int16);
                defer _ = mlx.mlx_array_free(x);
                var y = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_abs(&y, x, mlx.engine.stream()));
                try mlx.check(mlx.mlx_array_eval(y));
            }
            var found = try @import("pipeline_manifest.zig").lookup(testing.allocator, io, tmp.dir, key);
            defer found.deinit();
            const recipes = switch (found) {
                .same => |l| l.recipes,
                else => return error.NoManifestWritten,
            };
            for (recipes) |r| if ((std.mem.indexOf(u8, r.function, "un_same") != null and std.mem.indexOf(u8, r.function, "i16") != null) or
                (std.mem.indexOf(u8, r.function, "Abs") != null and std.mem.indexOf(u8, r.function, "int16") != null)) return;
            return error.LatePipelineNotWritten;
        }
    }.run);
}

/// The served warms that ran their requests in one served load of `dir` under `opts`.
/// When `out_key` is non-null, captures `writtenKey()` before `cooler.close()` clears `published`.
fn warmRunsOpts(comptime C: type, dir: []const u8, opts: WarmOpts, out_key: ?*?@import("pipeline_manifest.zig").Key) !u32 {
    const cooler_warm = @import("cooler_warm.zig");
    const before = cooler_warm.runsForTestPtr().*;
    var cooler: Load = undefined;
    try cooler.prepare(C, dir, true);
    opts.apply(&cooler.config);
    const settings = @import("settings_resolve.zig");
    const was = settings.shared().launch;
    if (opts.chunk != 0) settings.shared().launch = .{ .prefill_chunk_max = opts.chunk, .prefill_chunk_min = opts.chunk };
    defer settings.shared().launch = was;
    try cooler.loadServed(dir);
    defer cooler.close();
    if (out_key) |k| k.* = @import("arch/cooler_pipelines.zig").writtenKey();
    return cooler_warm.runsForTestPtr().* - before;
}

/// The served warms that ran their requests in one served load of `dir`, the warm's chunk pinned to `chunk` (0: not
/// pinned).
fn warmRuns(comptime C: type, dir: []const u8, chunk: u32) !u32 {
    return warmRunsOpts(C, dir, .{ .chunk = chunk }, null);
}

test "cooler contract: a served warm this build ran whole is skipped by a later load of its shape, whatever loaded in between" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            if (try isLedgerArch(C, dir)) return error.SkipZigTest;
            const shared = @import("arch/cooler_pipelines.zig");
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            // A at the default shape (seeded when already written by an earlier test, still loading its marker into
            // the process registry), B at a narrower chunk (another marker, the same manifest), A again.
            const seeded = (try SeedCache.seed(dir, .{}, tmp.dir)) != null;
            const first = try warmRuns(C, dir, 0);
            const between = try warmRuns(C, dir, 2048);
            const again = try warmRuns(C, dir, 0);
            errdefer std.debug.print("served warms that ran: first={d} between={d} again={d}\n", .{ first, between, again });
            try testing.expectEqual(@as(u32, if (seeded) 0 else 1), first);
            try testing.expectEqual(@as(u32, 1), between);
            try testing.expectEqual(@as(u32, 0), again);
        }
    }.run);
}

test "cooler contract: a load that fails after its manifest settled leaves the next load a manifest it finds, trusts and writes" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            if (try isLedgerArch(C, dir)) return error.SkipZigTest;
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            const first: u32 = if (try SeedCache.seed(dir, .{}, tmp.dir)) |entry| blk: {
                if ((entry.longest_asked orelse 1) == 0) return;
                break :blk 1;
            } else blk: {
                const r = try warmRuns(C, dir, 0);
                if ((cooler_warm.longestForTestPtr().* orelse return error.TestNoWarmReading).asked == 0) return;
                break :blk r;
            };
            // Another checkpoint stride is a warm this manifest never held on every arch (a static bill fixes its own
            // chunk), and a bill it exceeds fails the load in it.
            {
                const state = @import("runtime_state.zig");
                const stride_was = state.shared().ssm_checkpoint_stride;
                defer state.shared().ssm_checkpoint_stride = stride_was;
                state.shared().ssm_checkpoint_stride = stride_was + 1;
                cooler_warm.billForTestPtr().* = 0;
                defer cooler_warm.billForTestPtr().* = null;
                try expectError(error.WarmOverBill, warmRuns(C, dir, 2048));
            }
            var msg: [512]u8 = undefined;
            _ = mlx.takeError(&msg);
            // The next load of A's shape finds the manifest and skips the warm, and its own write lands.
            const before = cooler_warm.runsForTestPtr().*;
            var cooler: Load = undefined;
            try cooler.open(C, dir, true);
            defer cooler.close();
            const again = cooler_warm.runsForTestPtr().* - before;
            errdefer std.debug.print("served warms that ran: first={d} again={d}\n", .{ first, again });
            try testing.expectEqual(@as(u32, 1), first);
            try testing.expectEqual(@as(u32, 0), again);
            const key = shared.writtenKey() orelse return error.NoManifestWritten;
            var found = try @import("pipeline_manifest.zig").lookup(testing.allocator, io, tmp.dir, key);
            defer found.deinit();
            try testing.expect(found == .same);
        }
    }.run);
}

/// Whether the manifest of `key` holds the marker recipe `name`.
fn holdsMarker(dir: std.Io.Dir, key: @import("pipeline_manifest.zig").Key, name: []const u8) !bool {
    var found = try @import("pipeline_manifest.zig").lookup(testing.allocator, io, dir, key);
    defer found.deinit();
    const recipes = switch (found) {
        .same => |l| l.recipes,
        else => return error.NoManifest,
    };
    for (recipes) |r| if (r.kind == .marker and std.mem.eql(u8, r.key, name)) return true;
    return false;
}

test "cooler contract: a marker recorded while a load's weights loaded lands in its manifest, and one recorded after unload writes none" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            if (try isLedgerArch(C, dir)) return error.SkipZigTest;
            const shared = @import("arch/cooler_pipelines.zig");
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            mlx.engine.pipeline_registry.recordMarker("vision tower", "tower/this-load");
            var key: @import("pipeline_manifest.zig").Key = undefined;
            {
                var cooler: Load = undefined;
                try cooler.open(C, dir, true);
                defer cooler.close();
                key = shared.writtenKey() orelse return error.NoManifestWritten;
            }
            try testing.expect(try holdsMarker(tmp.dir, key, "tower/this-load"));
            // The next load's vision tower warms while its weights load, before its manifest is opened.
            mlx.engine.pipeline_registry.recordMarker("vision tower", "tower/next-load");
            shared.rewriteLate();
            try testing.expect(!try holdsMarker(tmp.dir, key, "tower/next-load"));
        }
    }.run);
}

test "cooler contract: a manifest rewritten after its root directory was removed and made again lands in the new one" {
    const shared = @import("arch/cooler_pipelines.zig");
    const pm = @import("pipeline_manifest.zig");
    try mlx.requireGpu();
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    try pm.setRootFromHome(buf[0..try tmp.dir.realPath(io, &buf)]);
    defer pm.clearRootForTest();
    defer shared.forget();
    mlx.engine.pipeline_registry.resetForTest();
    var plan = shared.beginScope(testing.allocator, io, @as([16]u8, "aaaaaaaaaaaaaaaa".*));
    defer plan.deinit();
    _ = plan.settle();
    plan.store();
    const key = shared.writtenKey() orelse return error.NoManifestWritten;
    // Another process or a cleanup removes the root; the next load makes it again.
    try tmp.dir.deleteTree(io, ".sushi");
    mlx.engine.pipeline_registry.record(.{ .kind = .source, .function = "late_kernel", .text = "kernel void late_kernel() {}\n" });
    shared.rewriteLate();
    var root = tmp.dir.openDir(io, ".sushi/cache/pipelines", .{ .iterate = true }) catch |e| {
        std.debug.print("the root was not made again: {s}\n", .{@errorName(e)});
        return e;
    };
    defer root.close(io);
    var found = try pm.lookup(testing.allocator, io, root, key);
    defer found.deinit();
    try testing.expect(found == .same);
}

/// Two DeepSeek packs whose scopes differ (the tile order does) and whose served warm has one shape.
fn twoPacks() ?struct { a: []const u8, b: []const u8 } {
    const a = std.mem.span(std.c.getenv("DSV41_STQ_TINY_PM") orelse return null);
    const b = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return null);
    return .{ .a = a, .b = b };
}

/// The process the two-pack tests share: a manifest root of its own, the engine on.
const TwoPacks = struct {
    tmp: testing.TmpDir,
    was_enabled: bool,
    packs: @TypeOf(twoPacks().?),

    fn begin(self: *TwoPacks) !void {
        try mlx.requireGpu();
        self.packs = twoPacks() orelse return error.SkipZigTest;
        self.was_enabled = mlx.engine.enabled;
        mlx.engine.enabled = true;
        self.tmp = testing.tmpDir(.{ .iterate = true });
        @import("arch/cooler_pipelines.zig").shared().root_hook = self.tmp.dir;
        mlx.engine.pipeline_registry.resetForTest();
    }

    fn end(self: *TwoPacks) void {
        const shared = @import("arch/cooler_pipelines.zig");
        shared.shared().root_hook = null;
        shared.forget();
        self.tmp.cleanup();
        test_support.restoreEngine(self.was_enabled);
    }

    /// A new process: it knows the manifests' files and nothing the last one made.
    fn restart(_: *TwoPacks) void {
        mlx.engine.pipeline_registry.resetForTest();
    }
};

/// Two smallest valid static chunk rungs shared across the TwoPacks manifest tests, with DSpark disabled
/// (manifest scope and served-warm marker isolation is identical without drafter-stage warmups).
const two_packs_opts: WarmOpts = .{ .chunk = 512, .no_drafter = true };
const two_packs_other_opts: WarmOpts = .{ .chunk = 1024, .no_drafter = true };

test "cooler contract: a pack's served warm is skipped by its next load in the process, whatever pack of another scope loaded in between" {
    const C = @import("dsv41/arch.zig").cooler_contract;
    var two: TwoPacks = undefined;
    try two.begin();
    defer two.end();
    const a_first = try warmRunsOpts(C, two.packs.a, two_packs_opts, null);
    // Capture pack A's manifest alone before pack B writes beside it.
    try SeedCache.capture(two.packs.a, two_packs_opts, two.tmp.dir, null, null);
    var b_key: ?@import("pipeline_manifest.zig").Key = null;
    const b_between = try warmRunsOpts(C, two.packs.b, two_packs_opts, &b_key);
    if (b_key) |k| try SeedCache.captureKey(two.packs.b, two_packs_opts, two.tmp.dir, k);
    const a_again = try warmRunsOpts(C, two.packs.a, two_packs_opts, null);
    errdefer std.debug.print("served warms that ran: a_first={d} b_between={d} a_again={d}\n", .{ a_first, b_between, a_again });
    try testing.expectEqual(@as(u32, 1), a_first);
    try testing.expectEqual(@as(u32, 1), b_between);
    try testing.expectEqual(@as(u32, 0), a_again);
}

test "cooler contract: a served-warm marker one pack's warm recorded is not written into another pack's manifest" {
    const C = @import("dsv41/arch.zig").cooler_contract;
    const cooler_warm = @import("cooler_warm.zig");
    var two: TwoPacks = undefined;
    try two.begin();
    defer two.end();
    // Process 1: A at `two_packs_opts` (seeded when already cached so its marker still enters the process registry),
    // then B at `two_packs_other_opts` (cold warm + real manifest write while A's marker is in the registry).
    const a_seeded = (try SeedCache.seed(two.packs.a, two_packs_opts, two.tmp.dir)) != null;
    const a_first = try warmRunsOpts(C, two.packs.a, two_packs_opts, null);
    var b_key: ?@import("pipeline_manifest.zig").Key = null;
    const b_other = try warmRunsOpts(C, two.packs.b, two_packs_other_opts, &b_key);
    if (b_key) |k| try SeedCache.captureKey(two.packs.b, two_packs_other_opts, two.tmp.dir, k);
    // Process 2: B at `two_packs_opts` enters its warm instead of skipping (aborted on 1st warm op on-ledger, tiny bill off-ledger).
    two.restart();
    if (try isLedgerArch(C, two.packs.b)) {
        try testing.expectEqual(@as(u32, 1), (try warmEnteredOpts(C, two.packs.b, two_packs_opts)).runs);
    } else {
        cooler_warm.billForTestPtr().* = 1 << 20;
        defer cooler_warm.billForTestPtr().* = null;
        try expectError(error.WarmOverBill, warmRunsOpts(C, two.packs.b, two_packs_opts, null));
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
    }
    errdefer std.debug.print("served warms that ran: a_first={d} b_other={d}\n", .{ a_first, b_other });
    try testing.expectEqual(@as(u32, if (a_seeded) 0 else 1), a_first);
    try testing.expectEqual(@as(u32, 1), b_other);
}

test "cooler contract: two packs whose served warms have one shape and one bill each measure their widest request against it" {
    const C = @import("dsv41/arch.zig").cooler_contract;
    const cooler_warm = @import("cooler_warm.zig");
    var two: TwoPacks = undefined;
    try two.begin();
    defer two.end();
    // Process 1: B at `two_packs_other_opts`, then A at `two_packs_opts` (the shared shape), each seeded when cached
    // by earlier tests while remaining 100% standalone under `-Dtest-filter`.
    const b_seeded = (try SeedCache.seed(two.packs.b, two_packs_other_opts, two.tmp.dir)) != null;
    const b_other = try warmRunsOpts(C, two.packs.b, two_packs_other_opts, null);
    const a_seeded = (try SeedCache.seed(two.packs.a, two_packs_opts, two.tmp.dir)) != null;
    const a_first = try warmRunsOpts(C, two.packs.a, two_packs_opts, null);
    try testing.expectEqual(@as(u32, if (b_seeded) 0 else 1), b_other);
    try testing.expectEqual(@as(u32, if (a_seeded) 0 else 1), a_first);
    // Process 2: A skips its warm, as its own manifest says. B, whose manifest holds no warm of this shape, runs it, and
    // off-ledger the measure of its widest request runs with it: a bill it exceeds is refused by name.
    two.restart();
    try testing.expectEqual(@as(u32, 0), try warmRunsOpts(C, two.packs.a, two_packs_opts, null));
    if (try isLedgerArch(C, two.packs.b)) {
        try testing.expectEqual(@as(u32, 1), (try warmEnteredOpts(C, two.packs.b, two_packs_opts)).runs);
    } else {
        cooler_warm.billForTestPtr().* = 1 << 20;
        defer cooler_warm.billForTestPtr().* = null;
        try expectError(error.WarmOverBill, warmRunsOpts(C, two.packs.b, two_packs_opts, null));
        var msg: [512]u8 = undefined;
        _ = mlx.takeError(&msg);
    }
}

const mtp_settings = .{ LookupSetting, MaxMtpCtxSetting, MtpMaxDepthSetting, MtpLookupMaxDepthSetting };

/// Every MTP setting a warm reads at its `written` value, or at `loaded` for the one `flipped` names.
fn setMtpSettings(comptime flipped: ?type) void {
    inline for (mtp_settings) |Setting| Setting.set(if (flipped == Setting) Setting.loaded else Setting.written);
}

/// The files under `src`, copied into `dst`: a manifest's directory as one process left it.
fn copyTree(src: std.Io.Dir, dst: std.Io.Dir) !void {
    var walker = try src.walk(testing.allocator);
    defer walker.deinit();
    while (try walker.next(io)) |e| switch (e.kind) {
        .directory => try dst.createDirPath(io, e.path),
        .file => {
            const bytes = try src.readFileAlloc(io, e.path, testing.allocator, .limited(1 << 30));
            defer testing.allocator.free(bytes);
            try dst.writeFile(io, .{ .sub_path = e.path, .data = bytes });
        },
        else => {},
    };
}

/// `--no-mtp-lookup`: the manifest's process ran with it, the loading one with prompt lookup on.
const LookupSetting = struct {
    const written = true;
    const loaded = false;
    fn get() bool {
        return @import("generate.zig").shared().mtp_lookup_disabled;
    }
    fn set(v: bool) void {
        @import("generate.zig").shared().mtp_lookup_disabled = v;
    }
};

/// `--max-mtp-ctx 24`: the manifest's process ran with it, the loading one with no ceiling.
const MaxMtpCtxSetting = struct {
    const written: u32 = 24;
    const loaded: u32 = 0;
    fn get() u32 {
        return @import("generate.zig").shared().max_mtp_ctx;
    }
    fn set(v: u32) void {
        @import("generate.zig").shared().max_mtp_ctx = v;
    }
};

/// `--mtp-max-depth 2`: the manifest's process ran with it, the loading one with the planner's own cap.
const MtpMaxDepthSetting = struct {
    const written: u32 = 2;
    const loaded: u32 = 0;
    fn get() u32 {
        return @import("mtp_depth_bounds.zig").shared().active.max;
    }
    fn set(v: u32) void {
        @import("mtp_depth_bounds.zig").shared().active.max = v;
    }
};

/// `--mtp-lookup-max-depth 7`: the manifest's process ran with it, the loading one without an explicit lookup cap.
const MtpLookupMaxDepthSetting = struct {
    const written: u32 = 7;
    const loaded: u32 = 0;
    fn get() u32 {
        return @import("mtp_depth_bounds.zig").shared().active.lookup_max;
    }
    fn set(v: u32) void {
        @import("mtp_depth_bounds.zig").shared().active.lookup_max = v;
    }
};

test "cooler contract: a manifest's served-warm marker written under one MTP setting is not taken under another the warm reads" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, _: []const u32) !void {
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            const settings = @import("settings_resolve.zig");
            const reg = mlx.engine.pipeline_registry;
            const saved = .{ LookupSetting.get(), MaxMtpCtxSetting.get(), MtpMaxDepthSetting.get(), MtpLookupMaxDepthSetting.get() };
            defer LookupSetting.set(saved[0]);
            defer MaxMtpCtxSetting.set(saved[1]);
            defer MtpMaxDepthSetting.set(saved[2]);
            defer MtpLookupMaxDepthSetting.set(saved[3]);
            // Pin the smallest valid chunk rung (`512`) while keeping MTP active: `warmMarker` hashes all three MTP
            // settings identically regardless of chunk size, avoiding 4096-row chunk + interleave warm overhead.
            const was_launch = settings.shared().launch;
            settings.shared().launch = .{ .prefill_chunk_max = 512, .prefill_chunk_min = 512 };
            defer settings.shared().launch = was_launch;
            // One process writes the manifest under every setting's `written` value; each later probe loads a copy.
            var written = testing.tmpDir(.{ .iterate = true });
            defer written.cleanup();
            {
                defer shared.shared().root_hook = null;
                defer shared.forget();
                shared.shared().root_hook = written.dir;
                reg.resetForTest();
                setMtpSettings(null);
                var first: Load = undefined;
                try first.open(Q, dir, true);
                defer first.close();
                try SeedCache.capture(dir, .{ .chunk = 512, .mtp_written = true }, written.dir, null, null);
                // A load with no drafter: its warm reads no MTP setting, so there is nothing for its marker to keep apart.
                if (@import("generate.zig").MtpHeadRef.fromModel(first.xfm, true, null) == null) return error.SkipZigTest;
            }
            // The control load (also reused across the 3 flipped-setting marker checks so weights and D97 ledger load once).
            var copy = testing.tmpDir(.{ .iterate = true });
            defer copy.cleanup();
            try copyTree(written.dir, copy.dir);
            var fresh = testing.tmpDir(.{ .iterate = true });
            defer fresh.cleanup();
            defer shared.shared().root_hook = null;
            defer shared.forget();
            shared.shared().root_hook = copy.dir;
            reg.resetForTest();
            setMtpSettings(null);
            const before = cooler_warm.runsForTestPtr().*;
            var cooler: Load = undefined;
            try cooler.open(Q, dir, true);
            defer cooler.close();
            const control_runs = cooler_warm.runsForTestPtr().* - before;
            const drafter = @import("generate.zig").MtpHeadRef.fromModel(cooler.xfm, cooler.mtpOn(), null);
            const control_drafts = drafter != null;
            var control_late: u64 = 0;
            if (control_runs == 0) {
                shared.shared().root_hook = fresh.dir;
                reg.settleMarkers(false);
                const late = mlx.engine.latePipelines();
                mlx.engine.late_names.clear();
                {
                    const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                    defer turn.end();
                    const policy = @import("mtp_policy.zig");
                    const verify_cap: ?u32 = if (@hasDecl(Q, "specTokens")) @min(policy.resolveMtpDepthCapForProfile(0, .generic), policy.mtpVerifyDraftsMax(&cooler.config)) else null;
                    try load_warmup.warmLoad(io, testing.allocator, &cooler.config, cooler.xfm, verify_cap, null, cooler.xfm.cache.config);
                }
                control_late = mlx.engine.latePipelines() - late;
                if (control_late > 0) std.debug.print("the control left {d} kernels late:\n{f}\n", .{ control_late, mlx.engine.late_names.snapshot() });
            }
            try testing.expectEqual(@as(u32, 0), control_runs);
            try testing.expectEqual(@as(u64, 0), control_late);
            inline for (mtp_settings) |Setting| {
                var flip_copy = testing.tmpDir(.{ .iterate = true });
                defer flip_copy.cleanup();
                try copyTree(written.dir, flip_copy.dir);
                shared.forget();
                shared.shared().root_hook = flip_copy.dir;
                reg.resetForTest();
                setMtpSettings(Setting);
                const flipped_runs = try warmEnteredOnLoaded(&cooler, drafter);
                errdefer std.debug.print("{s}: drafts={}; control runs={d} late={d}; flipped runs={d}\n", .{ @typeName(Setting), control_drafts, control_runs, control_late, flipped_runs });
                // Only a drafter's rounds read these settings (`cooler_warm.warmMarker`): a load with none takes its
                // marker under any, and the warm's requests made nothing late under it.
                try testing.expectEqual(@as(u32, if (control_drafts) 1 else 0), flipped_runs);
            }
        }
    }.run);
}

test "cooler contract: a Cooler load whose manifest holds a served warm of another shape or another scope still runs it in full" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, _: []const u32) !void {
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            const settings = @import("settings_resolve.zig");
            const dir_len = @import("pipeline_manifest.zig").Key.dir_len;
            // Placed after the MTP-setting test above so the scope-mismatch check reuses its cached chunk=512
            // manifest via `SeedCache` (falling back to a real cold warm when filtered standalone).
            const opts: WarmOpts = .{ .chunk = 512, .mtp_written = true };
            const saved = .{ LookupSetting.get(), MaxMtpCtxSetting.get(), MtpMaxDepthSetting.get(), MtpLookupMaxDepthSetting.get() };
            defer LookupSetting.set(saved[0]);
            defer MaxMtpCtxSetting.set(saved[1]);
            defer MtpMaxDepthSetting.set(saved[2]);
            defer MtpLookupMaxDepthSetting.set(saved[3]);
            setMtpSettings(null);
            const was_launch = settings.shared().launch;
            settings.shared().launch = .{ .prefill_chunk_max = opts.chunk, .prefill_chunk_min = opts.chunk };
            defer settings.shared().launch = was_launch;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            var cooler: Load = undefined;
            var runs: [2]u32 = .{ 1, 0 };
            if ((try SeedCache.seed(dir, opts, tmp.dir)) != null) {
                try cooler.prepare(Q, dir, true);
                opts.apply(&cooler.config);
                try cooler.loadServed(dir);
            } else {
                const before = cooler_warm.runsForTestPtr().*;
                try cooler.prepare(Q, dir, true);
                opts.apply(&cooler.config);
                try cooler.loadServed(dir);
                runs[0] = cooler_warm.runsForTestPtr().* - before;
                const asked = if (cooler_warm.longestForTestPtr().*) |l| l.asked else null;
                try SeedCache.capture(dir, opts, tmp.dir, asked, null);
            }
            defer cooler.close();
            // The manifest of another scope: the build stays, what selects the pack's kernels does not.
            var it = tmp.dir.iterate();
            var from: [dir_len]u8 = undefined;
            while (try it.next(io)) |e| if (e.kind == .directory and e.name.len == dir_len) @memcpy(&from, e.name);
            var to = from;
            @memset(to[0..16], '0');
            try tmp.dir.rename(&from, tmp.dir, &to, io);
            shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            const drafter = @import("generate.zig").MtpHeadRef.fromModel(cooler.xfm, cooler.mtpOn(), null);
            runs[1] = try warmEnteredOnLoaded(&cooler, drafter);
            try testing.expectEqual(@as(u32, 1), runs[0]);
            try testing.expectEqual(@as(u32, 1), runs[1]);
        }
    }.run);
}

test "cooler contract: a reload of a pack in its own scope skips its served warm, answers as a warmed load does and leaves its warm's requests no kernel to compile" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const shared = @import("arch/cooler_pipelines.zig");
            const cooler_warm = @import("cooler_warm.zig");
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            var empty = testing.tmpDir(.{ .iterate = true });
            defer empty.cleanup();
            shared.shared().root_hook = tmp.dir;
            defer shared.shared().root_hook = null;
            defer shared.forget();
            mlx.engine.pipeline_registry.resetForTest();
            const prompt = ids[0..@min(ids.len, 20)];
            var full: std.ArrayList(u32) = .empty;
            defer full.deinit(a);
            if (try SeedCache.seed(dir, .{}, tmp.dir)) |entry| {
                if (entry.prompt_tokens) |toks| {
                    try full.appendSlice(a, toks);
                } else {
                    var cooler: Load = undefined;
                    try cooler.openLight(C, dir, true);
                    defer cooler.close();
                    var sv: Served = undefined;
                    try sv.init(&cooler, dir);
                    defer sv.deinit();
                    var from: u32 = 0;
                    full = try sv.request(prompt, 12, &from);
                }
            } else {
                var cooler: Load = undefined;
                const before = cooler_warm.runsForTestPtr().*;
                try cooler.open(C, dir, true);
                defer cooler.close();
                try testing.expectEqual(@as(u32, 1), cooler_warm.runsForTestPtr().* - before);
                var sv: Served = undefined;
                try sv.init(&cooler, dir);
                defer sv.deinit();
                var from: u32 = 0;
                full = try sv.request(prompt, 12, &from);
            }
            // The reload runs as a fresh process: it knows only the manifest's file and nothing the first made.
            mlx.engine.pipeline_registry.resetForTest();
            var cooler: Load = undefined;
            const before = cooler_warm.runsForTestPtr().*;
            try cooler.open(C, dir, true);
            defer cooler.close();
            try testing.expectEqual(@as(u32, 0), cooler_warm.runsForTestPtr().* - before);
            {
                const late = mlx.engine.latePipelines();
                var sv: Served = undefined;
                try sv.init(&cooler, dir);
                defer sv.deinit();
                var from: u32 = 0;
                var skipped = try sv.request(prompt, 12, &from);
                defer skipped.deinit(a);
                try testing.expectEqualSlices(u32, full.items, skipped.items);
                try testing.expectEqual(late, mlx.engine.latePipelines());
            }
            // The skipped warm's own requests, run now: the pipelines the manifest made are all they ask for.
            shared.shared().root_hook = empty.dir;
            mlx.engine.pipeline_registry.settleMarkers(false);
            const late = mlx.engine.latePipelines();
            mlx.engine.late_names.clear();
            {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                const policy = @import("mtp_policy.zig");
                const verify_cap: ?u32 = if (@hasDecl(C, "specTokens")) @min(policy.resolveMtpDepthCapForProfile(0, .generic), policy.mtpVerifyDraftsMax(&cooler.config)) else null;
                try load_warmup.warmLoad(io, a, &cooler.config, cooler.xfm, verify_cap, null, cooler.xfm.cache.config);
            }
            errdefer std.debug.print("the skipped warm left these to its requests:\n{f}", .{mlx.engine.late_names.snapshot()});
            try testing.expectEqual(late, mlx.engine.latePipelines());
        }
    }.run);
}
