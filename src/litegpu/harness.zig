//! Pure-Metal, zero-MLX execution harness for `litegpu-test`.
//!
//! Wraps `src/metal.zig` with:
//! - Canonical kernel & function-constant resolution through `src/metallib_catalog.zig` / `src/tensor/metallib_spec.zig`
//! - Mandatory canary-guarded buffers and a hard 32 MiB GPU buffer cap (`canary.zig`)
//! - Per-dispatch command-buffer error checking + hardware `gpuSpan()` timing
//! - Lightweight POSIX `flock` serialization around the Metal dispatch phase
const std = @import("std");
const metal = @import("../metal.zig");
const metallib_path = @import("../metallib_path.zig");
const catalog = @import("../metallib_catalog.zig");
const spec = @import("../tensor/metallib_spec.zig");
const timeline = @import("../timeline_trace.zig");
const canary = @import("canary.zig");
const math = @import("math.zig");
const cli = @import("cli.zig");

pub const Dtype = catalog.Dtype;
pub const RuntimeInput = catalog.RuntimeInput;
pub const RuntimeTarg = catalog.RuntimeTarg;
pub const Resolved = catalog.Resolved;
pub const GuardedBuffer = canary.GuardedBuffer;
pub const CompareStats = math.CompareStats;

pub const TestFn = *const fn (*Context) anyerror!void;

pub const TestCase = struct {
    suite: []const u8,
    name: []const u8,
    run: TestFn,
};

pub const SuiteSpec = struct {
    name: []const u8,
    description: []const u8,
    cases: []const TestCase,
};

/// POSIX `flock` guard serializing GPU execution across concurrent factory workers.
pub const FileLock = struct {
    fd: ?c_int = null,

    pub fn acquire(path_opt: ?[]const u8) !FileLock {
        const path = path_opt orelse return .{ .fd = null };
        var zbuf: [std.fs.max_path_bytes]u8 = undefined;
        const path_z = std.fmt.bufPrintSentinel(&zbuf, "{s}", .{path}, 0) catch return error.LockPathTooLong;
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true }, @as(std.c.mode_t, 0o666));
        if (fd < 0) return error.LockOpenFailed;
        errdefer _ = std.c.close(fd);
        while (true) {
            if (std.c.flock(fd, std.c.LOCK.EX) == 0) break;
            if (std.c._errno().* == @intFromEnum(std.c.E.INTR)) continue;
            return error.LockFailed;
        }
        return .{ .fd = fd };
    }

    pub fn release(self: *FileLock) void {
        if (self.fd) |fd| {
            _ = std.c.flock(fd, std.c.LOCK.UN);
            _ = std.c.close(fd);
            self.fd = null;
        }
    }
};

pub const Context = struct {
    dev: *const metal.Device,
    lib: metal.Library,
    tracker: canary.BudgetTracker = .{ .cap_bytes = canary.default_gpu_cap_bytes },
    arena_state: std.heap.ArenaAllocator,

    // Per-test telemetry reset before each test case.
    cur_kernel_buf: [256]u8 = undefined,
    cur_kernel_len: usize = 0,
    cur_pso_tg_bytes: usize = 0,
    cur_pso_max_threads: usize = 0,
    cur_max_abs_err: f32 = 0.0,
    cur_gpu_ms: f64 = 0.0,
    cur_dispatches: usize = 0,
    fail_buf: [512]u8 = undefined,
    fail_len: usize = 0,

    // Cumulative totals.
    total_gpu_ms: f64 = 0.0,
    total_dispatches: usize = 0,

    pub fn init(gpa: std.mem.Allocator, metallib_override: ?[]const u8, default_metallib: ?[]const u8) !Context {
        const dev = try metal.device();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const resolved_path = try resolveMetallibPath(&path_buf, metallib_override, default_metallib);
        const lib = dev.load(resolved_path) catch |err| {
            std.debug.print("litegpu-test: failed to load metallib '{s}': {s} ({s})\n", .{
                resolved_path, @errorName(err), metal.lastError(),
            });
            return err;
        };
        return .{
            .dev = dev,
            .lib = lib,
            .arena_state = std.heap.ArenaAllocator.init(gpa),
        };
    }

    pub fn deinit(self: *Context) void {
        self.lib.release();
        metal.commitResident();
        self.arena_state.deinit();
    }

    pub fn alloc(self: *Context) std.mem.Allocator {
        return self.arena_state.allocator();
    }

    pub fn resetForTest(self: *Context) void {
        _ = self.arena_state.reset(.retain_capacity);
        self.cur_kernel_len = 0;
        self.cur_pso_tg_bytes = 0;
        self.cur_pso_max_threads = 0;
        self.cur_max_abs_err = 0.0;
        self.cur_gpu_ms = 0.0;
        self.cur_dispatches = 0;
        self.fail_len = 0;
    }

    pub fn curKernel(self: *const Context) []const u8 {
        if (self.cur_kernel_len == 0) return "-";
        return self.cur_kernel_buf[0..self.cur_kernel_len];
    }

    pub fn failDetail(self: *const Context) []const u8 {
        return self.fail_buf[0..self.fail_len];
    }

    pub fn setFail(self: *Context, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.fail_buf, fmt, args) catch self.fail_buf[0..0];
        self.fail_len = s.len;
    }

    pub fn noteKernel(self: *Context, fn_name: []const u8, pipe: metal.Pipeline) void {
        const n = @min(fn_name.len, self.cur_kernel_buf.len);
        @memcpy(self.cur_kernel_buf[0..n], fn_name[0..n]);
        self.cur_kernel_len = n;
        if (pipe.static_tg_mem >= self.cur_pso_tg_bytes) {
            self.cur_pso_tg_bytes = pipe.static_tg_mem;
        }
        if (pipe.max_threads > self.cur_pso_max_threads) {
            self.cur_pso_max_threads = pipe.max_threads;
        }
    }

    pub fn noteErr(self: *Context, err_val: f32) void {
        if (err_val > self.cur_max_abs_err) self.cur_max_abs_err = err_val;
    }

    /// Resolves a catalogued Sushi Cooler custom kernel to its exact metallib symbol and FC bindings.
    pub fn resolveCatalog(
        self: *Context,
        name: []const u8,
        inputs: []const RuntimeInput,
        out_dtypes: []const Dtype,
        targs: []const RuntimeTarg,
    ) !Resolved {
        var res: Resolved = .{};
        if (!catalog.resolve(name, inputs, out_dtypes, targs, &res)) {
            self.setFail("catalog.resolve rejected kernel '{s}'", .{name});
            return error.CatalogResolveFailed;
        }
        return res;
    }

    /// Compiles a PSO from a catalog `Resolved` entry using the loaded `sushi.metallib`.
    pub fn pipelineFromResolved(self: *Context, res: *const Resolved) !metal.Pipeline {
        var name_z_buf: [513]u8 = undefined;
        const fn_name = res.fnName();
        const name_z = std.fmt.bufPrintSentinel(&name_z_buf, "{s}", .{fn_name}, 0) catch return error.NameTooLong;
        var flags: [catalog.max_fc_bools]metal.Flag = undefined;
        for (res.flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
        var ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
        for (res.intSlice(), 0..) |c, i| ints[i] = .{ .index = c.index, .value = c.value };
        const pipe = self.dev.pipelineOfConstants(
            self.lib,
            name_z,
            flags[0..res.n_flags],
            ints[0..res.n_ints],
        ) catch |err| {
            self.setFail("PSO compile failed for '{s}': {s} ({s})", .{ fn_name, @errorName(err), metal.lastError() });
            return err;
        };
        self.noteKernel(fn_name, pipe);
        return pipe;
    }

    /// Compiles a PSO for an `ops_all` kernel resolved via `metallib_spec.resolveElem` or direct name.
    pub fn pipelineOp(
        self: *Context,
        fn_name: [:0]const u8,
        flags: []const metal.Flag,
        ints: []const metal.IntConstant,
    ) !metal.Pipeline {
        const pipe = self.dev.pipelineOfConstants(self.lib, fn_name, flags, ints) catch |err| {
            self.setFail("PSO compile failed for op '{s}': {s} ({s})", .{ fn_name, @errorName(err), metal.lastError() });
            return err;
        };
        self.noteKernel(fn_name, pipe);
        return pipe;
    }

    pub fn allocInput(self: *Context, bytes: usize) !GuardedBuffer {
        return canary.allocInput(self.dev, &self.tracker, bytes) catch |err| {
            self.setFail("allocInput({d}B) failed: {s} (live={d}B cap={d}B)", .{
                bytes, @errorName(err), self.tracker.live_bytes, self.tracker.cap_bytes,
            });
            return err;
        };
    }

    pub fn allocInputSlice(self: *Context, comptime T: type, data: []const T) !GuardedBuffer {
        const bytes = data.len * @sizeOf(T);
        const gb = try self.allocInput(bytes);
        if (bytes > 0) @memcpy(gb.payloadBytes(), std.mem.sliceAsBytes(data));
        return gb;
    }

    pub fn allocOutput(self: *Context, bytes: usize) !GuardedBuffer {
        return canary.allocOutput(self.dev, &self.tracker, bytes) catch |err| {
            self.setFail("allocOutput({d}B) failed: {s} (live={d}B cap={d}B)", .{
                bytes, @errorName(err), self.tracker.live_bytes, self.tracker.cap_bytes,
            });
            return err;
        };
    }

    pub fn bindBuffer(pass: metal.Pass, gb: GuardedBuffer, slot: usize) void {
        pass.buffer(gb.buf, gb.offset(), slot);
    }

    /// Commits `pass` with hardware GPU timing, checks Metal command-buffer status/errors,
    /// and verifies leading + trailing canaries on EVERY buffer in `verify_bufs`.
    pub fn commitAndVerify(self: *Context, pass: metal.Pass, verify_bufs: []const GuardedBuffer) !f64 {
        const committed = pass.commitWithTiming(true);
        defer committed.release();
        committed.waitDone();
        if (committed.failed()) {
            self.setFail("MTLCommandBuffer failed on '{s}': {s}", .{ self.curKernel(), metal.lastError() });
            return error.MetalCommand;
        }
        const span = committed.gpuSpan();
        const gpu_ms: f64 = if (std.math.isFinite(span[0]) and std.math.isFinite(span[1]) and span[0] > 0 and span[1] >= span[0])
            (span[1] - span[0]) * 1000.0
        else
            0.0;
        self.cur_gpu_ms += gpu_ms;
        self.total_gpu_ms += gpu_ms;
        self.cur_dispatches += 1;
        self.total_dispatches += 1;

        for (verify_bufs, 0..) |gb, idx| {
            if (gb.verify()) |v| {
                self.setFail(
                    "CANARY OOB on '{s}' buf#{d} ({s} oob_byte={d} raw_off={d} want=0x{X:0>2} got=0x{X:0>2})",
                    .{ self.curKernel(), idx, @tagName(v.side), v.oob_offset, v.raw_offset, v.expected, v.actual },
                );
                return error.CanaryCorrupted;
            }
        }
        return gpu_ms;
    }

    pub fn expectStats(self: *Context, stats: CompareStats, label: []const u8) !void {
        self.noteErr(stats.max_abs_err);
        if (stats.ok()) return;
        const idx = stats.first_mismatch_idx orelse 0;
        self.setFail(
            "{s}: mismatch_count={d} nan_count={d} max_err={e:.3} first_idx={d} got={d:.6} want={d:.6}",
            .{ label, stats.mismatch_count, stats.nan_count, stats.max_abs_err, idx, stats.got_at_mismatch, stats.want_at_mismatch },
        );
        return error.NumericMismatch;
    }

    pub fn expectEqualBytes(self: *Context, got: []const u8, want: []const u8, label: []const u8) !void {
        if (std.mem.eql(u8, got, want)) return;
        for (got, want, 0..) |g, w, i| {
            if (g != w) {
                self.setFail("{s}: byte mismatch at idx={d} got=0x{X:0>2} want=0x{X:0>2}", .{ label, i, g, w });
                return error.NumericMismatch;
            }
        }
        self.setFail("{s}: length mismatch got={d} want={d}", .{ label, got.len, want.len });
        return error.NumericMismatch;
    }
};

fn resolveMetallibPath(buf: []u8, cli_override: ?[]const u8, default_build_path: ?[]const u8) ![:0]const u8 {
    if (cli_override) |p| {
        if (p.len > 0) return std.fmt.bufPrintSentinel(buf, "{s}", .{p}, 0) catch error.MetallibNotFound;
    }
    if (std.c.getenv("SUSHI_METALLIB")) |env_z| {
        const env_s = std.mem.span(env_z);
        if (env_s.len > 0) return std.fmt.bufPrintSentinel(buf, "{s}", .{env_s}, 0) catch error.MetallibNotFound;
    }
    if (default_build_path) |p| {
        if (p.len > 0) return std.fmt.bufPrintSentinel(buf, "{s}", .{p}, 0) catch error.MetallibNotFound;
    }
    return metallib_path.forThisProcess(buf);
}

/// Self-test proving both host and live Metal GPU canary guards catch an intentional 1-byte OOB write.
pub fn runCanarySelfTest(ctx: *Context) !void {
    // 1. Host CanaryRegion 1-byte leading & trailing check.
    var raw: [canary.CanaryRegion.totalBytes(19)]u8 = undefined;
    const reg = canary.CanaryRegion.init(&raw, 19, true);
    if (reg.verify() != null) return error.SelfTestFailed;
    raw[canary.guard_bytes + 19] ^= 0x01;
    const v_host = reg.verify() orelse return error.SelfTestFailed;
    if (v_host.side != .trailing or v_host.oob_offset != 0) return error.SelfTestFailed;

    // 2. Real Metal GPU buffer 1-byte OOB write check: if `sushi_ops_zeros_v_w1` is compiled into the
    //    loaded metallib, dispatch a real kernel that intentionally writes payload_bytes + 1 bytes;
    //    otherwise mutate the shared MTLBuffer byte directly to exercise GuardedBuffer end-to-end.
    const payload_len: usize = 17;
    const out = try ctx.allocOutput(payload_len);
    defer out.release();

    var used_gpu_kernel = false;
    if (ctx.dev.pipelineOf(ctx.lib, "sushi_ops_zeros_v_w1")) |pipe| {
        defer pipe.release();
        used_gpu_kernel = true;
        const pass = ctx.dev.begin();
        pass.pipeline(pipe);
        Context.bindBuffer(pass, out, 0);
        pass.constant(@as(u32, @intCast(payload_len + 1)), 1); // intentional 1-byte trailing OOB write!
        pass.dispatch(.{ .x = 8 }, .{ .x = 8 });
        const committed = pass.commitWithTiming(true);
        defer committed.release();
        committed.waitDone();
        if (committed.failed()) return error.MetalCommand;
    } else |_| {
        out.rawSlice()[canary.guard_bytes + payload_len] = 0x00;
    }

    const violation = out.verify() orelse {
        std.debug.print("SELF-TEST FAIL: canary guard missed intentional 1-byte trailing OOB write!\n", .{});
        return error.SelfTestFailed;
    };
    if (violation.side != .trailing or violation.oob_offset != 0) {
        std.debug.print("SELF-TEST FAIL: unexpected violation side={s} oob_offset={d}\n", .{
            @tagName(violation.side), violation.oob_offset,
        });
        return error.SelfTestFailed;
    }
    var stdout_buf: [512]u8 = undefined;
    const msg = std.fmt.bufPrint(
        &stdout_buf,
        "SELF-TEST PASS: canary guard caught intentional 1-byte trailing OOB write ({s}, oob_byte={d}, want=0x{X:0>2}, got=0x{X:0>2})\n",
        .{ if (used_gpu_kernel) "Metal GPU kernel sushi_ops_zeros_v_w1" else "MTLBuffer shared memory", violation.oob_offset, violation.expected, violation.actual },
    ) catch return;
    _ = std.c.write(1, msg.ptr, msg.len);
}

pub fn nowNs() u64 {
    return timeline.nowNs();
}

pub fn writeStdout(text: []const u8) void {
    var off: usize = 0;
    while (off < text.len) {
        const n = std.c.write(1, text[off..].ptr, text.len - off);
        if (n <= 0) break;
        off += @intCast(n);
    }
}

pub fn printStdout(comptime fmt: []const u8, args: anytype) void {
    var buf: [2048]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeStdout(s);
}

pub fn runLock(lock_opt: ?[]const u8) !FileLock {
    return FileLock.acquire(lock_opt);
}

pub const CliOptions = cli.Options;
pub const SpecOp = spec;
