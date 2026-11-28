//! The Sushi Cooler contract's load fault sweeps: a load or warm failed or refused at each of its sites leaves the
//! engine and the pool as they were. A step of its own beside `cooler_load_test.zig`'s; the runner and the shared
//! helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const arch_handle = @import("arch/handle.zig");
const contract = @import("cooler_contract_test.zig");
const Load = contract.Load;
const Sheet = contract.Sheet;
const eachArch = contract.eachArch;
const eachLayout = contract.eachLayout;
const eachResidency = contract.eachResidency;
const firstAsks = contract.firstAsks;
const greedy = contract.greedy;
const io = std.Io.Threaded.global_single_threaded.io();

/// Returns a copy of `manifest.bin` with every warm marker except `"served warm"` removed, so a cached `.serve`
/// recording still runs `xfm.warmup()` and `warmVerify()` (recording `warmLoad`'s exact first call on every arch)
/// while skipping `warmServed`'s 50 redundant requests.
fn keepOnlyServedWarmMarker(a: std.mem.Allocator, raw: []const u8) ![]u8 {
    const pm = @import("pipeline_manifest.zig");
    var loaded = try pm.decode(a, raw);
    defer loaded.deinit();
    var filtered: std.ArrayList(pm.Recipe) = .empty;
    defer filtered.deinit(a);
    try filtered.ensureTotalCapacity(a, loaded.recipes.len);
    for (loaded.recipes) |r| {
        if (r.kind == .marker and !std.mem.eql(u8, r.function, "served warm")) continue;
        filtered.appendAssumeCapacity(r);
    }
    return pm.encode(a, loaded.key, filtered.items);
}

/// Process-local in-memory snapshot of each fixture's written pipeline manifest (with only the `"served warm"` marker
/// kept) so `L234`'s `.serve` recording skips repeating the 50 redundant `warmServed` requests while still running
/// `xfm.warmup()`/`warmVerify()` to record every step's exact first call and sweeping every point against a full
/// uncached `serve()`.
const ManifestCache = struct {
    const File = struct { path: []u8, data: []u8 };
    const Entry = struct { dir: []u8, files: []File };
    var entries: [12]Entry = undefined;
    var count: usize = 0;
    var loaded_dirs: [12][]u8 = undefined;
    var loaded_count: usize = 0;

    fn wasLoaded(dir: []const u8) bool {
        for (loaded_dirs[0..loaded_count]) |d| if (std.mem.eql(u8, d, dir)) return true;
        return false;
    }

    fn markLoaded(dir: []const u8) !void {
        if (wasLoaded(dir) or loaded_count == loaded_dirs.len) return;
        loaded_dirs[loaded_count] = try std.heap.smp_allocator.dupe(u8, dir);
        loaded_count += 1;
    }

    fn find(dir: []const u8) ?*const Entry {
        for (entries[0..count]) |*e| if (std.mem.eql(u8, e.dir, dir)) return e;
        return null;
    }

    fn capture(dir: []const u8, src: std.Io.Dir) !void {
        if (find(dir) != null or count == entries.len) return;
        const a = std.heap.smp_allocator;
        const pm = @import("pipeline_manifest.zig");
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
            const raw = try src.readFileAlloc(io, e.path, a, .limited(64 << 20));
            const data = if (std.mem.eql(u8, std.fs.path.basename(e.path), pm.file_name)) blk: {
                defer a.free(raw);
                break :blk try keepOnlyServedWarmMarker(a, raw);
            } else raw;
            errdefer a.free(data);
            try list.append(a, .{ .path = path, .data = data });
        };
        if (list.items.len == 0) return;
        const dir_copy = try a.dupe(u8, dir);
        errdefer a.free(dir_copy);
        entries[count] = .{ .dir = dir_copy, .files = try list.toOwnedSlice(a) };
        count += 1;
    }

    fn seed(dir: []const u8, dst: std.Io.Dir) !bool {
        const e = find(dir) orelse return false;
        for (e.files) |f| {
            if (std.fs.path.dirname(f.path)) |parent| try dst.createDirPath(io, parent);
            try dst.writeFile(io, .{ .sub_path = f.path, .data = f.data });
        }
        return true;
    }
};

test "cooler contract: a Cooler load refused at a pool buffer where its cleanup changes frees what it made, and the next load serves the same tokens" {
    try eachLayout(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            defer mlx.engine.fault.disarm();
            const prompt = ids[0..@min(ids.len, 30)];
            // One light load first settles process-global one-time asks (e.g. NAX trials / shared tables) so
            // `asks[0]` matches every subsequent load's exact bring-up count and `base` is read after them.
            var want: std.ArrayList(u32) = .empty;
            defer want.deinit(testing.allocator);
            {
                var first: Load = undefined;
                try first.openLight(C, dir, true);
                defer _ = first.close();
                try ManifestCache.markLoaded(dir);
                want = try greedy(&first, prompt, 8);
            }
            const base = Sheet.now();
            // The asks of the trunk's bring-up (`Load.load`, whose errdefers free the weights and the trunk) and of the
            // served warm (`serve`, whose failure closes the whole load), counted on a clean load after the first.
            var asks: [2]u64 = .{ 0, 0 };
            var check_serve = false;
            {
                const shared = @import("arch/cooler_pipelines.zig");
                var tmp = testing.tmpDir(.{ .iterate = true });
                defer tmp.cleanup();
                var counted: Load = undefined;
                try counted.prepare(C, dir, true);
                check_serve = !(@import("arch/config.zig").isOf(&counted.config, "dsv41") and counted.config.expert_tile_order == .pair_major);
                if (check_serve) {
                    shared.root_hook = tmp.dir;
                    mlx.engine.pipeline_registry.resetForTest();
                }
                defer if (check_serve) {
                    shared.root_hook = null;
                    shared.forget();
                };
                const c0 = mlx.engine.fault.count();
                try counted.load(dir);
                defer _ = counted.close();
                const c1 = mlx.engine.fault.count();
                if (check_serve) {
                    try counted.serve();
                    asks = .{ c1 - c0, mlx.engine.fault.count() - c1 };
                    try ManifestCache.capture(dir, tmp.dir);
                } else {
                    asks = .{ c1 - c0, 0 };
                }
            }
            try testing.expectEqual(base, Sheet.now());
            try testing.expect(asks[0] > 0);
            if (check_serve) try testing.expect(asks[1] > 0);
            // The bring-up's first and last ask (nothing of it made yet; all of it but one buffer), on every layout.
            var points_buf: [4]u64 = undefined;
            var n_points: usize = 2;
            points_buf[0] = 1;
            points_buf[1] = asks[0];
            // And on each residency/drafter layout, the warm's first ask and a mid-warm point: a warm failed anywhere closes
            // the whole load. Cap the mid-warm ask so huge multi-hundred-thousand-ask warms still fail deep inside
            // warmServed without spending seconds re-running half of every warm request.
            if (check_serve) {
                points_buf[n_points] = asks[0] + 1;
                n_points += 1;
                const mid = @min(asks[1] / 2, 65_536);
                if (asks[1] >= 2 and mid > 1) {
                    points_buf[n_points] = asks[0] + mid;
                    n_points += 1;
                }
            }
            var msg: [300]u8 = undefined;
            for (points_buf[0..n_points], 0..) |k, idx| {
                const is_serve = idx >= 2;
                mlx.engine.close();
                const before_pool = mlx.engine.stats().pool_bytes;
                var fx: Load = undefined;
                try fx.prepare(C, dir, true);
                mlx.engine.fault.arm(k);
                const r = fx.loadServed(dir);
                const fired = !mlx.engine.fault.armed();
                mlx.engine.fault.disarm();
                errdefer std.debug.print("cooler contract: the load refused at pool buffer {d} of {d} ({s}) left {any} -> {any}\n", .{ k, asks[0] + asks[1], if (r) |_| "it loaded" else |_| "it failed", base, Sheet.now() });
                if (r) |_| {
                    _ = fx.close();
                    try testing.expect(!mlx.errorPending());
                } else |_| _ = mlx.takeError(&msg);
                try testing.expect(fired);
                if (is_serve) {
                    try testing.expect(std.meta.isError(r));
                    mlx.engine.close();
                    try testing.expect(mlx.engine.stats().pool_bytes <= before_pool);
                }
                try testing.expect(!mlx.engine.holding());
                try testing.expectEqual(base, Sheet.now());
            }
            var after: Load = undefined;
            try after.openLight(C, dir, true);
            defer _ = after.close();
            var got = try greedy(&after, prompt, 8);
            defer got.deinit(testing.allocator);
            try testing.expectEqualSlices(u32, want.items, got.items);
        }
    }.run);
}

test "cooler contract: a Cooler warm's image splice refused at any of its pool buffer sites frees what it made" {
    try eachArch(struct {
        fn go(ld: *Load) anyerror!void {
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            return @import("cooler_warm.zig").spliceAhead(ld.xfm);
        }

        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            const a = testing.allocator;
            defer mlx.engine.fault.disarm();
            var ld: Load = undefined;
            try ld.prepare(C, dir, true);
            if (ld.config.image_token_id == 0) {
                ld.config.deinit(a);
                return error.SkipZigTest;
            }
            try ld.loadLight(dir);
            defer _ = ld.close();
            // The splice is a step of the warm, which asks the pool by design (D64); the sealed load's gate opens as a warm's does.
            @import("arch/cooler.zig").warmBegins(ld.xfm);
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            const points = try firstAsks(a, &seen, C, &ld, go);
            defer a.free(points);
            try testing.expect(points.len > 1);
            const base = Sheet.now();
            var msg: [300]u8 = undefined;
            for (points, 0..) |pt, at| {
                mlx.engine.fault.armAt(pt);
                const r = go(&ld);
                const fired = !mlx.engine.fault.armed();
                mlx.engine.fault.disarm();
                _ = mlx.takeError(&msg);
                errdefer std.debug.print("cooler contract: the image splice refused at point {d} of {d} left {any} -> {any}\n", .{ at, points.len, base, Sheet.now() });
                try testing.expect(fired);
                try testing.expect(std.meta.isError(r));
                // What the refused splice encoded is lazy, not held: the next splice runs it.
                try go(&ld);
                try testing.expectEqual(base, Sheet.now());
            }
        }
    }.run);
}

test "cooler contract: a Cooler load failed at the first checked MLX call of any step, or the last of a bring-up step, leaves nothing of it behind" {
    var paths = std.AutoHashMap(u64, void).init(testing.allocator);
    defer paths.deinit();
    const S = struct {
        var seen: *std.AutoHashMap(u64, void) = undefined;
        fn sweep(phase: Phase) fn (comptime type, []const u8, []const u32) anyerror!void {
            return struct {
                fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
                    defer mlx.fault.disarm();
                    defer mlx.fault.sites = .{};
                    const shared = @import("arch/cooler_pipelines.zig");
                    var tmp = testing.tmpDir(.{ .iterate = true });
                    defer tmp.cleanup();
                    // For `.load`, a one-time light load settles process-global probes (e.g. DeepSeek NAX trials)
                    // when this test runs standalone via `--test-filter`; skipped when L18 already loaded `dir`.
                    // For `.serve`, ensure one warm has populated the Metal cache and captured its manifest so
                    // recording skips the 50 redundant warmServed requests (all under the same `warmLoad` site)
                    // without losing any step's first call.
                    var have_manifest = false;
                    if (phase == .load and !ManifestCache.wasLoaded(dir)) {
                        var light: Load = undefined;
                        try light.openLight(C, dir, true);
                        _ = light.close();
                        try ManifestCache.markLoaded(dir);
                    } else if (phase == .serve) {
                        have_manifest = try ManifestCache.seed(dir, tmp.dir);
                        if (!have_manifest) {
                            shared.root_hook = tmp.dir;
                            defer shared.root_hook = null;
                            defer shared.forget();
                            mlx.engine.pipeline_registry.resetForTest();
                            var warm: Load = undefined;
                            try warm.open(C, dir, true);
                            _ = warm.close();
                            try ManifestCache.markLoaded(dir);
                            try ManifestCache.capture(dir, tmp.dir);
                            // Re-seed `tmp.dir` with the filtered manifest (keeping only the `"served warm"` marker)
                            // so `.serve` recording still runs `xfm.warmup()` and `warmVerify()`.
                            have_manifest = try ManifestCache.seed(dir, tmp.dir);
                        }
                    }
                    var left: usize = 0;
                    // One clean load records the phase's steps; each is failed at its first call (nothing of it made), and a
                    // bring-up step at its last too (all of it made but that call); the warm's tail varies by a call from load
                    // to load. A fixture whose phase makes the very calls another's did is that path again, and is not swept
                    // twice.
                    const R = struct {
                        dir: []const u8,
                        phase: Phase,
                        keep_dsv41_warm: bool,
                        fn go(r: @This()) anyerror!void {
                            if ((try faultedLoadImpl(C, r.dir, r.phase, 0, r.keep_dsv41_warm)).left) return error.CleanLoadLeft;
                        }
                    };
                    const points = blk: {
                        if (phase == .serve and have_manifest) {
                            shared.root_hook = tmp.dir;
                            mlx.engine.pipeline_registry.resetForTest();
                        }
                        defer if (phase == .serve and have_manifest) {
                            shared.root_hook = null;
                            shared.forget();
                        };
                        mlx.fault.sites = .{ .from = .root, .frames = load_sweep_frames.get(phase), .lasts = phase == .load };
                        break :blk try mlx.sweepPoints(testing.allocator, &mlx.fault.sites, R{ .dir = dir, .phase = phase, .keep_dsv41_warm = phase == .serve and have_manifest }, R.go);
                    };
                    defer testing.allocator.free(points);
                    try testing.expect(points.len > 0);
                    const path = std.hash.Wyhash.hash(@backingInt(phase), std.mem.sliceAsBytes(points));
                    if ((try seen.getOrPut(path)).found_existing) return;
                    for (points) |k| {
                        const r = try faultedLoad(C, dir, phase, k);
                        if (!r.fired) {
                            std.debug.print("cooler contract: the load's {s} never reached its checked call {d}: it makes other calls than the one recorded\n", .{ @tagName(phase), k });
                            return error.TestUnexpectedResult;
                        }
                        if (r.left) {
                            left += 1;
                            mlx.fault.trace = true;
                            defer mlx.fault.trace = false;
                            _ = try faultedLoad(C, dir, phase, k);
                        }
                    }
                    try testing.expectEqual(@as(usize, 0), left);
                }
            }.run;
        }
    };
    S.seen = &paths;
    try eachLayout(S.sweep(.load));
    try eachResidency(S.sweep(.serve));
}

test "cooler contract: a second Cooler load beside a sealed one whose warm fails leaves the engine sealed, as the second load's success would" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            defer mlx.engine.fault.disarm();
            var first: Load = undefined;
            try first.openLight(C, dir, true);
            defer _ = first.close();
            try testing.expect(mlx.engine.sealed());
            // Beside a load on the ledger the second is refused by name (D90), and the first stays sealed.
            if (first.config.static_ledger != null) {
                try contract.expectRefusedBesideLedger(C, dir);
                return testing.expect(mlx.engine.sealed());
            }
            var fx: Load = undefined;
            try fx.prepare(C, dir, true);
            try fx.load(dir);
            try testing.expect(!mlx.engine.sealed());
            mlx.engine.fault.arm(1);
            const r = fx.serve();
            mlx.engine.fault.disarm();
            if (r) |_| {
                _ = fx.close();
                return error.SkipZigTest;
            } else |_| {}
            var msg: [300]u8 = undefined;
            _ = mlx.takeError(&msg);
            fx.discard();
            errdefer std.debug.print("{s}: the first load serves on with the engine unsealed after a second load's warm failed at pool buffer 1\n", .{std.fs.path.basename(dir)});
            try testing.expect(mlx.engine.sealed());
        }
    }.run);
}

const FaultedLoadResult = struct { fired: bool, left: bool };

/// A served load whose `phase` fails at its checked call `k` from the phase's start (0: none fails), on an allocator that
/// counts leaks: whether the fault fired, and whether anything of the load was left.
fn faultedLoad(comptime C: type, dir: []const u8, phase: Phase, k: u64) !FaultedLoadResult {
    return faultedLoadImpl(C, dir, phase, k, false);
}

fn faultedLoadImpl(comptime C: type, dir: []const u8, phase: Phase, k: u64, keep_dsv41_warm: bool) !FaultedLoadResult {
    // Safety on whatever the build: it is what counts a leak at `deinit`, and ReleaseFast turns it off by default.
    var gpa: std.heap.DebugAllocator(.{ .safety = true }) = .init;
    const base = Sheet.now();
    var fx: Load = undefined;
    try fx.prepareOn(gpa.allocator(), C, dir, true);
    if (phase == .load) mlx.fault.arm(k);
    const loaded = fx.load(dir);
    if (phase == .load) mlx.fault.disarm();
    const r: anyerror!void = if (loaded) |_| blk: {
        if (phase == .serve) {
            // When recording with a cached manifest on DeepSeek, keep `warm_scope = .all` so `xfm.warmup()` still
            // hits the `warmLoad` site on its exact first call while `warmServed` skips its 50 redundant requests.
            if (keep_dsv41_warm and @hasField(@TypeOf(fx.xfm.arch_state), "dsv41") and fx.xfm.arch_state.dsv41.warm_deferred) {
                fx.xfm.arch_state.dsv41.warm_scope = .all;
            }
            mlx.fault.arm(k);
            const served = fx.serve();
            mlx.fault.disarm();
            if (served) |_| {} else |_| fx.discard();
            break :blk served;
        }
        break :blk {};
    } else |e| e;
    const fired = mlx.fault.didFire();
    if (r) {
        _ = fx.close();
    } else |_| {
        var msg: [300]u8 = undefined;
        _ = mlx.takeError(&msg);
    }
    const leaked = gpa.deinit() == .leak;
    const after = Sheet.now();
    const left = leaked or mlx.engine.holding() or !std.meta.eql(base, after);
    if (left) std.debug.print("cooler contract: the load failed at checked MLX call {d} of its {s} left: allocator {}, hold {}, {any} -> {any}\n", .{ k, @tagName(phase), leaked, mlx.engine.holding(), base, after });
    return .{ .fired = fired, .left = left };
}

/// Frames from each phase's root a load's sweep tells sites by: one site per step of the phase. `load`: the weights,
/// the trunk's init, its closures, the handle. `serve`: the cache, the draft rerank, the warm; what runs inside a step
/// unwinds through that step's cleanup, and the forwards inside the warm are the request sweeps'.
const load_sweep_frames = std.enums.EnumArray(Phase, usize).init(.{ .load = 3, .serve = 3 });

/// One Cooler load of `dir` with its `k`-th checked MLX call failed, on an allocator of its own: whether anything of it
/// stays (the allocator's, the engine's or a hold), and whether the fault fired.
/// A served load's two phases, each swept from its own root: `load` brings the trunk up, `serve` warms it.
const Phase = enum { load, serve };
