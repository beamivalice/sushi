//! `litegpu-test` — Zero-MLX, pure-Metal GPU shader correctness runner for Sushi Cooler.
//!
//! Designed to run safely alongside a live 205+ GB serving server:
//! - Links zero `libmlx`/`libmlxc`/`libc++` (uses `src/metal.zig` + `sushi.metallib`)
//! - Hard 32 MiB GPU buffer cap + 64B leading/trailing canary OOB guards on every buffer
//! - Lightweight POSIX `flock` serialization around the Metal dispatch phase
//! - Per-suite (`shared`, `dsv41`, `qwen4`) and substring (`--filter`) selection
const std = @import("std");
const metal = @import("../metal.zig");
const cli = @import("cli.zig");
const canary = @import("canary.zig");
const harness = @import("harness.zig");
const memo = @import("memo.zig");
const registry = @import("registry.zig");

const SuiteTally = struct {
    name: []const u8,
    passed: usize = 0,
    failed: usize = 0,
};

fn matchesFilter(filter_opt: ?[]const u8, full_name: []const u8) bool {
    const f = filter_opt orelse return true;
    return std.mem.indexOf(u8, full_name, f) != null;
}

pub fn main(init: std.process.Init) !void {
    var arg_arena = std.heap.ArenaAllocator.init(init.gpa);
    defer arg_arena.deinit();
    const a = arg_arena.allocator();

    var arg_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, a);
    _ = arg_it.next(); // argv[0]
    var argv_list: std.ArrayList([]const u8) = .empty;
    while (arg_it.next()) |arg| try argv_list.append(a, arg);

    const opts = switch (cli.parseArgs(argv_list.items)) {
        .ok => |o| o,
        .err => |e| {
            std.debug.print("litegpu-test: {s}: '{s}'\n\n{s}", .{ @errorName(e.code), e.arg, cli.usageText() });
            std.process.exit(2);
        },
    };

    if (opts.help) {
        harness.writeStdout(cli.usageText());
        return;
    }

    if (opts.list) {
        var count: usize = 0;
        for (registry.suites) |s| {
            if (!opts.arch.includes(s.name)) continue;
            for (s.cases) |tc| {
                if (!matchesFilter(opts.filter, tc.name)) continue;
                harness.printStdout("{s}\n", .{tc.name});
                count += 1;
            }
        }
        harness.printStdout("# {d} test(s) selected (arch={s})\n", .{ count, @tagName(opts.arch) });
        return;
    }

    // Fail-closed local memo check before acquiring the GPU lock or initializing Metal.
    const memo_state = memo.Memo.init(init.io, init.gpa, init.minimal.environ, .{
        .arch = @tagName(opts.arch),
        .filter = opts.filter,
        .metallib_override = opts.metallib,
        .default_metallib = opts.default_metallib,
        .no_test_cache = opts.no_test_cache,
        .help = opts.help,
        .list = opts.list,
        .self_test = opts.self_test,
    });
    if (memo_state) |m| {
        if (m.hit) {
            harness.printStdout("litegpu-test: [cached] arch={s} filter={s}\n", .{
                @tagName(opts.arch),
                opts.filter orelse "*",
            });
            return;
        }
    }

    const wall_t0 = harness.nowNs();

    // Serialize GPU dispatch phase across concurrent workers via lightweight POSIX flock.
    const lock_env: ?[]const u8 = if (std.c.getenv("SUSHI_LITEGPU_LOCK")) |v| std.mem.span(v) else null;
    const lock_path = cli.resolveLockPath(lock_env);
    var gpu_lock = harness.runLock(lock_path) catch |err| {
        std.debug.print("litegpu-test: failed to acquire lock '{s}': {s}\n", .{ lock_path orelse "none", @errorName(err) });
        std.process.exit(1);
    };
    defer gpu_lock.release();

    var ctx = harness.Context.init(init.gpa, opts.metallib, opts.default_metallib) catch |err| {
        std.debug.print("litegpu-test: init failed: {s}\n", .{@errorName(err)});
        std.process.exit(1);
    };
    defer ctx.deinit();

    if (opts.self_test) {
        harness.runCanarySelfTest(&ctx) catch |err| {
            std.debug.print("litegpu-test: self-test failed: {s}\n", .{@errorName(err)});
            std.process.exit(1);
        };
        return;
    }

    harness.printStdout("litegpu-test: backend={s} arch={s} filter={s} cap={d}MiB\n", .{
        if (ctx.dev.metal4Active()) "Metal4" else "Metal3",
        @tagName(opts.arch),
        opts.filter orelse "*",
        ctx.tracker.cap_bytes / (1024 * 1024),
    });

    var tallies: [registry.suites.len]SuiteTally = undefined;
    for (registry.suites, 0..) |s, i| tallies[i] = .{ .name = s.name };

    var total_pass: usize = 0;
    var total_fail: usize = 0;
    var total_selected: usize = 0;

    for (registry.suites, 0..) |s, si| {
        if (!opts.arch.includes(s.name)) continue;
        for (s.cases) |tc| {
            if (!matchesFilter(opts.filter, tc.name)) continue;
            total_selected += 1;
            ctx.resetForTest();
            const t0 = harness.nowNs();
            const live_before = ctx.tracker.live_bytes;
            const res = tc.run(&ctx);
            const dt_ms = @as(f64, @floatFromInt(harness.nowNs() - t0)) / 1e6;
            const leaked = ctx.tracker.live_bytes != live_before;
            metal.commitResident();

            if (res) |_| {
                if (leaked) {
                    total_fail += 1;
                    tallies[si].failed += 1;
                    harness.printStdout(
                        "FAIL  {s:<34}  kernel={s}  tg_sram={d}B  detail=GPU buffer leak ({d}B live)\n",
                        .{ tc.name, ctx.curKernel(), ctx.cur_pso_tg_bytes, ctx.tracker.live_bytes },
                    );
                } else {
                    total_pass += 1;
                    tallies[si].passed += 1;
                    harness.printStdout(
                        "PASS  {s:<34}  tg_sram={d:>5}B  max_err={e:.2}  gpu={d:.2}ms  wall={d:.1}ms  [{s}]\n",
                        .{ tc.name, ctx.cur_pso_tg_bytes, ctx.cur_max_abs_err, ctx.cur_gpu_ms, dt_ms, ctx.curKernel() },
                    );
                }
            } else |err| {
                total_fail += 1;
                tallies[si].failed += 1;
                const detail = if (ctx.failDetail().len > 0) ctx.failDetail() else @errorName(err);
                harness.printStdout(
                    "FAIL  {s:<34}  tg_sram={d:>5}B  err={s}  detail={s}  [{s}]\n",
                    .{ tc.name, ctx.cur_pso_tg_bytes, @errorName(err), detail, ctx.curKernel() },
                );
            }
        }
    }

    const wall_ms = @as(f64, @floatFromInt(harness.nowNs() - wall_t0)) / 1e6;
    const peak_kib = (ctx.tracker.peak_bytes + 1023) / 1024;
    const budget_ok = ctx.tracker.peak_bytes <= canary.default_gpu_cap_bytes;

    harness.printStdout("\nSUMMARY:", .{});
    for (tallies) |st| {
        if (!opts.arch.includes(st.name)) continue;
        harness.printStdout("  {s}={d}/{d}", .{ st.name, st.passed, st.passed + st.failed });
    }
    harness.printStdout(
        "  total={d}/{d}  dispatches={d}  gpu={d:.2}ms  wall={d:.1}ms  peak_gpu_buf={d}KiB/{d}MiB\n",
        .{
            total_pass,
            total_pass + total_fail,
            ctx.total_dispatches,
            ctx.total_gpu_ms,
            wall_ms,
            peak_kib,
            ctx.tracker.cap_bytes / (1024 * 1024),
        },
    );

    if (total_selected == 0) {
        std.debug.print("litegpu-test: no tests matched arch={s} filter={s}\n", .{ @tagName(opts.arch), opts.filter orelse "*" });
        std.process.exit(1);
    }
    if (total_fail > 0 or !budget_ok) {
        std.process.exit(1);
    }
    if (memo_state) |m| {
        if (memo.shouldStamp(total_selected, total_fail, budget_ok)) {
            m.recordPass(init.io, init.gpa);
        }
    }
}
