//! Load-time warmup orchestration, prefill metering, and diagnostic prefill/decode microbenchmark
//! drivers (`SUSHI_PREFILL_UBENCH`, `SUSHI_DECODE_FWD_UBENCH`).
const std = @import("std");
const settings = @import("settings.zig");
const cooler_lifecycle = @import("cooler_lifecycle.zig");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const generate_mod = @import("../generate.zig");
const cooler_warm = @import("../cooler_warm.zig");
const gpu_mem = @import("../gpu_mem.zig");
const io_util = @import("../io_util.zig");
const load_clock = @import("../load_clock.zig");
const log = @import("../log.zig");
const tp = @import("../tp.zig");
const services_mod = @import("../scheduler/services.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_load = @import("../arch/handle.zig");
const arch_state = @import("../arch/handle.zig");
const arch_cooler = @import("../arch/handle.zig");
const cooler_pipelines = @import("../arch/cooler_pipelines.zig");

const exl3_kernels = @import("sushi_exl3").kernels;
const ModelConfig = model_mod.ModelConfig;
const Trunk = trunk.Trunk;
const Tokenizer = tokenizer_mod.Tokenizer;

/// CPU time of every thread of this process, user and system.
fn processCpuNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.PROCESS_CPUTIME_ID, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn logWarmFailure(prefix: []const u8, err: anyerror, suffix: []const u8) void {
    var cause: [512]u8 = undefined;
    if (mlx.peekErrorMessage(&cause)) |msg| if (msg.len > 0) {
        log.err("{s} ({s}: {s}); {s}\n", .{ prefix, @errorName(err), msg, suffix });
        return;
    };
    log.err("{s} ({s}); {s}\n", .{ prefix, @errorName(err), suffix });
}

fn logWarmWarning(prefix: []const u8, err: anyerror, suffix: []const u8) void {
    var cause: [512]u8 = undefined;
    if (mlx.peekErrorMessage(&cause)) |msg| if (msg.len > 0) {
        log.warn("{s} ({s}: {s}); {s}\n", .{ prefix, @errorName(err), msg, suffix });
        return;
    };
    log.warn("{s} ({s}); {s}\n", .{ prefix, @errorName(err), suffix });
}

/// The load's warm: faults weight pages and compiles the decode path's kernels with throwaway forwards on this thread's
/// stream (~600-900 ms at boot, so the first request skips a cold path), then the verify widths up to `verify_cap` when
/// MTP is on, then the arch's spec warm; on Sushi Cooler then served requests at every templated width
/// (`cooler_warm.warmServed`). On MLX a failed step warns and the load serves. On Sushi Cooler a forward that fails in
/// the warm fails in a request, so the load does not serve; a warm that ends seals the engine.
pub fn warmLoad(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig, xfm: *Trunk, verify_cap: ?u32, aux_head: ?*anyopaque, kv: trunk.KVQuantConfig) !void {
    if (comptime @import("builtin").is_test) {
        if (config.test_skip_warm) {
            // A light load still ends with the plans and the seal a served load's warm leaves.
            if (arch_handle.onEngine(null, config)) {
                try arch_cooler.planLoad(xfm);
                arch_cooler.warmEnded(xfm);
                if (!xfm.warm_skipped) mlx.engine.warmSkipped();
                xfm.warm_skipped = true;
            }
            return;
        }
    }
    var pipelines = cooler_lifecycle.beginPipelines(io, a, config);
    defer if (pipelines) |*p| p.deinit();
    return warmLoadWith(io, a, config, xfm, verify_cap, aux_head, kv, if (pipelines) |*p| p else null);
}

/// `warmLoad` over the manifest `pipelines` the load opened (`cooler_lifecycle.beginPipelines`).
pub fn warmLoadWith(io: std.Io, a: std.mem.Allocator, config: *const ModelConfig, xfm: *Trunk, verify_cap: ?u32, aux_head: ?*anyopaque, kv: trunk.KVQuantConfig, pipelines: ?*cooler_pipelines.Plan) !void {
    if (comptime @import("builtin").is_test) {
        if (config.test_skip_warm) {
            if (arch_handle.onEngine(null, config)) {
                try arch_cooler.planLoad(xfm);
                arch_cooler.warmEnded(xfm);
                if (!xfm.warm_skipped) mlx.engine.warmSkipped();
                xfm.warm_skipped = true;
            }
            return;
        }
    }
    // Every step below is the load's warm; an arch's own warm inside it charges itself (`load_clock.warmDone`).
    const warm_clock = load_clock.outer();
    const made_before = mlx.engine.pipelinesMade();
    defer {
        const made = mlx.engine.pipelinesMade();
        load_clock.outerWarmDone(warm_clock, made.ns -| made_before.ns, made.count -| made_before.count);
    }
    const warmup_start = std.Io.Timestamp.now(io, .awake);
    const on_engine = arch_handle.onEngine(null, config);
    const plan = pipelines;
    // Any early error before `.warm` completion is exchanged must abort TP warm symmetrically
    // so peer ranks parked in `followUntilWarmDone` fail fast instead of hanging in a collective.
    var tp_warm_done = false;
    errdefer if (!tp_warm_done) tp.abortWarm();
    // Gate `bias_adaptive` off across every warmup stage (Cooler including unclamped `longest`,
    // verify/spec, and legacy MLX early return) so synthetic boot forwards never mutate or log.
    const prev_warming = if (xfm.expert_stream) |eng| eng.warming else false;
    if (xfm.expert_stream) |eng| eng.setWarming(true);
    defer if (xfm.expert_stream) |eng| eng.setWarming(prev_warming);
    if (on_engine) arch_cooler.warmBegins(xfm);
    xfm.warmup() catch |err| {
        if (on_engine) {
            logWarmFailure("Warmup failed", err, "a load on Sushi Cooler does not serve without it");
            return err;
        }
        logWarmWarning("Warmup failed", err, "continuing without it — first request may be slow.");
    };
    const warmup_ns: u64 = @intCast(warmup_start.untilNow(io, .awake).nanoseconds);
    log.info("Warmup complete ({d} ms).\n", .{warmup_ns / std.time.ns_per_ms});
    if (tp.on() and tp.isFollower()) {
        try arch_load.followUntilWarmDone(xfm);
        tp_warm_done = true;
    } else {
        if (verify_cap) |cap| arch_load.warmVerify(config, xfm, cap, kv) catch |err| {
            if (on_engine) {
                logWarmFailure("[spec-warmup] failed", err, "a load on Sushi Cooler does not serve without it");
                return err;
            }
            logWarmWarning("[spec-warmup] failed", err, "the first round at each width pays its kernel compile inside the round.");
        };
        arch_load.warmSpec(io, config, xfm, aux_head, kv);
        if (!on_engine) {
            if (tp.on() and tp.isLead()) try tp.lead(.warm, .{ .arg = 1 }, &.{});
            tp_warm_done = true;
            return;
        }
        // The served warm runs to make pipelines: a manifest that holds the marker of a warm that ran whole under this load's
        // shape has made every one, and the warm skips its requests (`cooler_warm.warmServed`); a request that compiles one
        // late writes it in for the next load.
        cooler_warm.warmServed(io, a, xfm, generate_mod.MtpHeadRef.fromModel(xfm, verify_cap != null, aux_head)) catch |err| {
            logWarmFailure("[warm] a served request failed", err, "a load on Sushi Cooler does not serve without it");
            return err;
        };
        if (tp.on() and tp.isLead()) try tp.lead(.warm, .{ .arg = 1 }, &.{});
        tp_warm_done = true;
    }
    if (!on_engine) return;
    arch_cooler.planLoad(xfm) catch |err| {
        logWarmFailure("[plan] the load's plans were not built", err, "a load on the static bill does not serve without them");
        return err;
    };
    arch_cooler.warmEnded(xfm);
    if (plan) |p| p.storeAsync() else cooler_pipelines.finalizeLate();
}

/// The decode meter's context: `tokens` ids through the model in chunks of 2048, as a served prefill runs them. No
/// row of a chunk is sampled, so none reads out its logits (`skip_lm_head`).
pub fn meterPrefill(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *model_handle.ForwardCtx, tokens: usize) !usize {
    return meterPrefillChunk(allocator, xfm, ctx, tokens, 2048);
}

/// `meterPrefill` in chunks of `chunk_max`.
fn meterPrefillChunk(allocator: std.mem.Allocator, xfm: *Trunk, ctx: *model_handle.ForwardCtx, tokens: usize, chunk_max: usize) !usize {
    const stride = @max(1, chunk_max);
    const ids = try allocator.alloc(i32, @min(stride, @max(1, tokens)));
    defer allocator.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(1 + (i % 1000));
    ctx.skip_lm_head = true;
    defer ctx.skip_lm_head = false;
    var done: usize = 0;
    while (done < tokens) {
        const n_chunk = @min(stride, tokens - done);
        const ti = (try arch_cooler.forwardIds(xfm, ids[0..n_chunk])) orelse blk: {
            const shape = [_]c_int{ 1, @intCast(n_chunk) };
            break :blk try mlx.newData(ids.ptr, &shape, .int32);
        };
        defer _ = mlx.mlx_array_free(ti);
        const logits = try xfm.forwardWith(ctx, ti);
        defer _ = mlx.mlx_array_free(logits);
        try mlx.check(mlx.mlx_array_eval(logits));
        done += n_chunk;
    }
    return done;
}

/// DIAGNOSTIC (SUSHI_PREFILL_UBENCH=N): N cold one-chunk prefills per arm at load, each from an
/// empty cache, logits never projected (the chunk loop never reads them), or with `_KV=<n>` each after n tokens (an
/// arch that marks its state rolls back to the mark between chunks; any other prefills them again, untimed).
/// `_ROWS` (default 2025) is capped at the chunk admission would pick for such a prompt; `_TEXT=<abs path>` tokenized
/// for real routing; `_ARMS=0,1,1,0` runs a pass per arm, 0 on the reference EXL3 NAX GEMM body, or with
/// `_LEVER=decoded` 0 on the trunk's sorted GEMM instead of its decoded path.
pub const PrefillUbenchOpts = struct {
    n: usize = 3,
    rows: usize = 2025,
    kv: usize = 0,
    arms: []const ?bool = &.{null},
    decoded_lever: bool = false,
    text_path: ?[]const u8 = null,
    quiet: bool = false,
};

/// Where the meter's last timed chunk started and ended, and how many chunks ran (warm-up included).
pub const PrefillUbenchResult = struct {
    last_start_pos: usize = 0,
    last_end_pos: usize = 0,
    iterations: usize = 0,
};

pub fn prefillUbench(alloc: std.mem.Allocator, xfm: *Trunk, cfg: *const ModelConfig, tok: *Tokenizer, request_chunk: ?services_mod.RequestChunkFn) void {
    const iters = settings.parsePrefillUbenchIters(std.mem.sliceTo(std.c.getenv("SUSHI_PREFILL_UBENCH").?, 0));
    if (iters.capped) {
        log.warn("[prefill-ubench] SUSHI_PREFILL_UBENCH={d} capped at {d} iterations (use SUSHI_PREFILL_UBENCH_ROWS for token count)\n", .{ iters.asked, iters.n });
    }
    const n = iters.n;
    const asked: usize = if (std.c.getenv("SUSHI_PREFILL_UBENCH_ROWS")) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 2025 else 2025;
    const kv: usize = if (std.c.getenv("SUSHI_PREFILL_UBENCH_KV")) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0 else 0;
    const pick = request_chunk orelse {
        log.warn("[prefill-ubench] skipped: no admission hook to size the chunk\n", .{});
        return;
    };
    // A wider forward than admission would run allocates outside the load's memory bill.
    const rows = @max(1, @min(asked, pick(cfg, asked + 1, 1, xfm.cache.config, false, 0, 0, false, false)));
    var arms: [16]?bool = @splat(null);
    const n_arms = if (std.c.getenv("SUSHI_PREFILL_UBENCH_ARMS")) |r| settings.parseUbenchArms(std.mem.sliceTo(r, 0), &arms) else 1;
    const decoded_lever = if (std.c.getenv("SUSHI_PREFILL_UBENCH_LEVER")) |l| std.mem.eql(u8, std.mem.sliceTo(l, 0), "decoded") else false;
    const text_path: ?[]const u8 = if (std.c.getenv("SUSHI_PREFILL_UBENCH_TEXT")) |path| std.mem.sliceTo(path, 0) else null;
    _ = runPrefillUbench(alloc, xfm, tok, .{
        .n = n,
        .rows = rows,
        .kv = kv,
        .arms = arms[0..n_arms],
        .decoded_lever = decoded_lever,
        .text_path = text_path,
    }) catch |err| {
        log.warn("[prefill-ubench] failed: {s}\n", .{@errorName(err)});
    };
}

/// The prefill meter's run: `opts.n` timed chunks of `opts.rows` per arm, each after `opts.kv` tokens.
pub fn runPrefillUbench(alloc: std.mem.Allocator, xfm: *Trunk, tok: ?*Tokenizer, opts: PrefillUbenchOpts) !PrefillUbenchResult {
    const tio = std.Io.Threaded.global_single_threaded.io();
    const n = @max(1, opts.n);
    const rows = @max(1, opts.rows);
    const ids = try alloc.alloc(i32, rows);
    defer alloc.free(ids);
    for (ids, 0..) |*v, i| v.* = @intCast(1 + (i % 997));
    if (opts.text_path) |path| if (tok) |tk| blk: {
        const text = std.Io.Dir.cwd().readFileAlloc(tio, path, alloc, .limited(64 << 20)) catch break :blk;
        defer alloc.free(text);
        const enc = tk.encodeRequest(alloc, text) catch break :blk;
        defer alloc.free(enc);
        if (enc.len == 0) break :blk;
        for (ids, 0..) |*v, i| v.* = @intCast(enc[i % enc.len]);
    };
    defer exl3_kernels.nax_reference_override = false;
    defer @import("sushi_exl3").trunk_gemm.enabled = true;
    const had_error = mlx.errorPending();
    defer xfm.resetCache() catch {};
    const shape = [_]c_int{ 1, @intCast(rows) };
    const times = try alloc.alloc(f64, n);
    defer alloc.free(times);
    var first_ms: f64 = 0;
    var res: PrefillUbenchResult = .{};
    var ctx = xfm.defaultCtx();
    var marked = false;
    defer if (marked) arch_load.ubenchDropMark(xfm);
    if (opts.kv > 0) {
        try xfm.resetCache();
        xfm.bindOwnRows(opts.kv + rows);
        ctx = xfm.defaultCtx();
        ctx.cache.end_tokens = opts.kv + rows;
        const done_pre = try meterPrefillChunk(alloc, xfm, &ctx, opts.kv, rows);
        if (!opts.quiet) log.info("[prefill-ubench] prefilled {d} tokens\n", .{done_pre});
        marked = try arch_load.ubenchMark(xfm);
    }
    for (opts.arms) |arm| {
        if (opts.decoded_lever)
            @import("sushi_exl3").trunk_gemm.enabled = if (arm) |a| a else true
        else
            exl3_kernels.nax_reference_override = if (arm) |a| !a else false;
        var engine0 = mlx.engine.stats();
        for (0..n + 1) |iter| {
            if (opts.kv == 0) {
                try xfm.resetCache();
                xfm.bindOwnRows(rows);
                ctx = xfm.defaultCtx();
                ctx.cache.end_tokens = rows;
            } else if (ctx.cache.step != opts.kv) {
                if (marked) {
                    try arch_load.ubenchRollback(xfm, &ctx);
                } else {
                    try xfm.resetCache();
                    xfm.bindOwnRows(opts.kv + rows);
                    ctx = xfm.defaultCtx();
                    ctx.cache.end_tokens = opts.kv + rows;
                    _ = try meterPrefillChunk(alloc, xfm, &ctx, opts.kv, rows);
                }
            }
            if (iter == 1) {
                mlx.engine.resetKernelProfile();
                engine0 = mlx.engine.stats();
            }
            ctx.skip_lm_head = true;
            res.last_start_pos = ctx.cache.step;
            const ti = try mlx.newData(ids.ptr, &shape, .int32);
            defer _ = mlx.mlx_array_free(ti);
            var sw = io_util.Stopwatch.init(tio);
            const out = xfm.forwardWith(&ctx, ti) catch |err| {
                mlx.dropLatchedErrorUnless(had_error);
                if (!opts.quiet) log.warn("[prefill-ubench] forward failed: {s}\n", .{@errorName(err)});
                return err;
            };
            defer _ = mlx.mlx_array_free(out);
            mlx.check(mlx.mlx_array_eval(out)) catch |err| {
                mlx.dropLatchedErrorUnless(had_error);
                if (!opts.quiet) log.warn("[prefill-ubench] eval failed: {s}\n", .{@errorName(err)});
                return err;
            };
            res.last_end_pos = ctx.cache.step;
            res.iterations += 1;
            const ms = @as(f64, @floatFromInt(sw.read())) / 1.0e6;
            if (iter > 0) times[iter - 1] = ms else first_ms = ms;
        }
        std.mem.sortUnstable(f64, times, {}, std.sort.asc(f64));
        if (!opts.quiet) {
            log.info("[prefill-ubench] arm={s} rows={d} kv={d} n={d} median {d:.2} ms min {d:.2} max {d:.2} ({d:.1} tok/s), untimed first {d:.2} ms\n", .{
                if (arm) |a| (if (a) "1" else "0") else "shipped",     rows,     opts.kv, n, times[n / 2], times[0], times[n - 1],
                @as(f64, @floatFromInt(rows)) / times[n / 2] * 1000.0, first_ms,
            });
            const engine1 = mlx.engine.stats();
            if (engine1.dispatches > engine0.dispatches) {
                const chunks: f64 = @floatFromInt(n);
                log.info("[prefill-ubench] engine: {d:.1} dispatches, {d:.1} barriers, {d:.1} command buffers, {d:.1} waits, {d:.3} ms GPU busy, {d:.3} ms idle between passes per chunk\n", .{
                    @as(f64, @floatFromInt(engine1.dispatches - engine0.dispatches)) / chunks,
                    @as(f64, @floatFromInt(engine1.barriers - engine0.barriers)) / chunks,
                    @as(f64, @floatFromInt(engine1.submits - engine0.submits)) / chunks,
                    @as(f64, @floatFromInt(engine1.waits - engine0.waits)) / chunks,
                    @as(f64, @floatFromInt(engine1.gpu_busy_ns - engine0.gpu_busy_ns)) / 1e6 / chunks,
                    @as(f64, @floatFromInt(engine1.gpu_gap_ns - engine0.gpu_gap_ns)) / 1e6 / chunks,
                });
                mlx.engine.logKernelProfile(chunks);
            }
        }
    }
    return res;
}

/// DIAGNOSTIC (SUSHI_DECODE_FWD_UBENCH=N): time N decode-width forward passes back to back with no
/// sampling, detokenization, stop-checking, or cache bookkeeping around them. Resets KV cache on exit.
pub fn decodeFwdUbench(allocator: std.mem.Allocator, xfm_ptr: *Trunk) !void {
    const raw = std.c.getenv("SUSHI_DECODE_FWD_UBENCH") orelse return;
    const n = std.fmt.parseInt(usize, std.mem.sliceTo(raw, 0), 10) catch 0;
    if (n == 0) return;

    const tio = std.Io.Threaded.global_single_threaded.io();
    var ctx = xfm_ptr.defaultCtx();
    var widths: [16]usize = @splat(1);
    var n_widths: usize = 1;
    if (std.c.getenv("SUSHI_DECODE_FWD_UBENCH_S")) |r| {
        n_widths = 0;
        var it = std.mem.tokenizeScalar(u8, std.mem.sliceTo(r, 0), ',');
        while (it.next()) |w| {
            if (n_widths == widths.len) break;
            widths[n_widths] = @max(1, std.fmt.parseInt(usize, w, 10) catch 1);
            n_widths += 1;
        }
        n_widths = @max(n_widths, 1);
    }
    const profile_pass = trunk.diagEnvOn("SUSHI_DECODE_FWD_UBENCH_PROFILE");
    const kv_pre: usize = blk: {
        const r = std.c.getenv("SUSHI_DECODE_FWD_UBENCH_KV") orelse break :blk 0;
        break :blk std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0;
    };
    xfm_ptr.bindOwnRows(kv_pre + 1);
    if (kv_pre > 0) {
        const done_pre = try meterPrefill(allocator, xfm_ptr, &ctx, kv_pre);
        log.info("[fwd-ubench] prefilled {d} tokens\n", .{done_pre});
    }
    for (widths[0..n_widths]) |rows| {
        const tok_slice = try allocator.alloc(i32, @min(rows, 4096));
        defer allocator.free(tok_slice);
        for (tok_slice, 0..) |*v, i| v.* = @intCast(1 + (i % 997));
        const tok = tok_slice.ptr;
        const tsh = [_]c_int{ 1, @intCast(tok_slice.len) };
        ctx.capture_ssm_seq = rows > 1 and rows <= 16 and ctx.ssm_entries != null;
        const verify_rows = rows > 1 and rows <= (arch_state.verifyRowsMax(&xfm_ptr.config) orelse 0);
        arch_state.setVerifyRows(&xfm_ptr.config, &ctx.arch_ctx, verify_rows);
        log.info("[fwd-ubench] rows={d} capture={} verify_rows={}\n", .{ tok_slice.len, ctx.capture_ssm_seq, verify_rows });
        const tick: ?mlx.DecodeBuffers = if (rows <= 16) mlx.DecodeBuffers.begin() else null;
        defer if (tick) |k| k.end();
        for (0..3) |_| {
            const ti = try mlx.newData(tok, &tsh, .int32);
            defer _ = mlx.mlx_array_free(ti);
            const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
            _ = mlx.mlx_array_eval(lg);
            _ = mlx.mlx_array_free(lg);
        }
        var sw = io_util.Stopwatch.init(tio);
        var build_ns: u64 = 0;
        var eval_ns: u64 = 0;
        var submit_ns: u64 = 0;
        var submit_cpu_ns: u64 = 0;
        var ops_total: u64 = 0;
        var done: usize = 0;
        const proc_cpu0 = processCpuNs();
        const engine0 = mlx.engine.stats();
        mlx.engine.resetKernelProfile();
        var buffers0: usize = 0;
        _ = mlx.mlx_metal_command_buffer_count(&buffers0);
        gpu_mem.resetPeak();
        const active0 = gpu_mem.activeBytes();
        for (0..n) |_| {
            const ti = try mlx.newData(tok, &tsh, .int32);
            defer _ = mlx.mlx_array_free(ti);
            const ops_before = mlx.op_count.load(.monotonic);
            var swb = io_util.Stopwatch.init(tio);
            const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
            build_ns += swb.read();
            ops_total += mlx.op_count.load(.monotonic) - ops_before;
            var swe = io_util.Stopwatch.init(tio);
            const lg_vec = mlx.mlx_vector_array_new_value(lg);
            var cpu0: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &cpu0);
            _ = mlx.mlx_async_eval(lg_vec);
            var cpu1: std.c.timespec = undefined;
            _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &cpu1);
            submit_cpu_ns += @intCast((cpu1.sec - cpu0.sec) * std.time.ns_per_s + (cpu1.nsec - cpu0.nsec));
            _ = mlx.mlx_vector_array_free(lg_vec);
            submit_ns += swe.read();
            _ = mlx.mlx_array_eval(lg);
            eval_ns += swe.read();
            _ = mlx.mlx_array_free(lg);
            done += 1;
        }
        const proc_cpu_ns = processCpuNs() - proc_cpu0;
        var buffers1: usize = 0;
        _ = mlx.mlx_metal_command_buffer_count(&buffers1);
        const peak1 = gpu_mem.peakBytes();
        const dn: f64 = @floatFromInt(@max(done, 1));
        const ms = @as(f64, @floatFromInt(sw.read())) / 1.0e6 / dn;
        log.info("[fwd-ubench] {d} decode forwards, eval-per-step: {d:.3} ms/forward, process CPU {d:.3} ms/forward on every thread, {d:.0} command buffers/forward, peak {d} MB over the start (build {d:.3} ms CPU + eval {d:.3} ms GPU of which submit {d:.3} ms ({d:.3} ms thread CPU), {d:.0} ops/forward)\n", .{
            done,
            ms,
            @as(f64, @floatFromInt(proc_cpu_ns)) / 1.0e6 / dn,
            @as(f64, @floatFromInt(buffers1 - buffers0)) / dn,
            (peak1 -| active0) >> 20,
            @as(f64, @floatFromInt(build_ns)) / 1.0e6 / dn,
            @as(f64, @floatFromInt(eval_ns)) / 1.0e6 / dn,
            @as(f64, @floatFromInt(submit_ns)) / 1.0e6 / dn,
            @as(f64, @floatFromInt(submit_cpu_ns)) / 1.0e6 / dn,
            @as(f64, @floatFromInt(ops_total)) / dn,
        });
        if (mlx.engine.enabled) {
            const e = mlx.engine.stats();
            log.info("[fwd-ubench] engine: {d:.0} dispatches behind {d:.0} barriers, {d:.1} command buffers, {d:.1} waits, {d:.0} imports, {d:.1} lends per forward; slice updates {d} in place, {d} copied; pool {d} MB; GPU waits {d:.3} ms, commits {d:.3} ms per forward; GPU busy {d:.3} ms and idle between passes {d:.3} ms per forward ({d} buffers untimed); pauses per forward under 20 us / 100 us / 1 ms / longer: {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms) / {d:.1} ({d:.3} ms)\n", .{
                @as(f64, @floatFromInt(e.dispatches - engine0.dispatches)) / dn,
                @as(f64, @floatFromInt(e.barriers - engine0.barriers)) / dn,
                @as(f64, @floatFromInt(e.submits - engine0.submits)) / dn,
                @as(f64, @floatFromInt(e.waits - engine0.waits)) / dn,
                @as(f64, @floatFromInt(e.imports - engine0.imports)) / dn,
                @as(f64, @floatFromInt(e.lends - engine0.lends)) / dn,
                e.updates_in_place - engine0.updates_in_place,
                e.updates_copied - engine0.updates_copied,
                e.pool_bytes >> 20,
                @as(f64, @floatFromInt(e.wait_ns - engine0.wait_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.commit_ns - engine0.commit_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.gpu_busy_ns - engine0.gpu_busy_ns)) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.gpu_gap_ns - engine0.gpu_gap_ns)) / 1.0e6 / dn,
                e.gpu_untimed - engine0.gpu_untimed,
                @as(f64, @floatFromInt(e.gpu_gap_count[0] - engine0.gpu_gap_count[0])) / dn,
                @as(f64, @floatFromInt(e.gpu_gap_sum[0] - engine0.gpu_gap_sum[0])) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.gpu_gap_count[1] - engine0.gpu_gap_count[1])) / dn,
                @as(f64, @floatFromInt(e.gpu_gap_sum[1] - engine0.gpu_gap_sum[1])) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.gpu_gap_count[2] - engine0.gpu_gap_count[2])) / dn,
                @as(f64, @floatFromInt(e.gpu_gap_sum[2] - engine0.gpu_gap_sum[2])) / 1.0e6 / dn,
                @as(f64, @floatFromInt(e.gpu_gap_count[3] - engine0.gpu_gap_count[3])) / dn,
                @as(f64, @floatFromInt(e.gpu_gap_sum[3] - engine0.gpu_gap_sum[3])) / 1.0e6 / dn,
            });
            mlx.engine.logKernelProfile(dn);
        }
        if (std.c.getenv("SUSHI_DECODE_FWD_GRAPH")) |path| {
            const ti = try mlx.newData(tok, &tsh, .int32);
            defer _ = mlx.mlx_array_free(ti);
            const lg = try xfm_ptr.forwardWith(&ctx, ti);
            defer _ = mlx.mlx_array_free(lg);
            if (std.c.fopen(path, "w")) |f| {
                const outs = mlx.mlx_vector_array_new_value(lg);
                defer _ = mlx.mlx_vector_array_free(outs);
                const namer = mlx.mlx_node_namer_new();
                defer _ = mlx.mlx_node_namer_free(namer);
                _ = mlx.mlx_print_graph(f, namer, outs);
                _ = std.c.fclose(f);
                log.info("[fwd-ubench] graph written to {s}\n", .{std.mem.sliceTo(path, 0)});
            }
            _ = mlx.mlx_array_eval(lg);
        }

        ctx.skip_lm_head = true;
        for (0..3) |_| {
            const ti = try mlx.newData(tok, &tsh, .int32);
            defer _ = mlx.mlx_array_free(ti);
            const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
            _ = mlx.mlx_array_eval(lg);
            _ = mlx.mlx_array_free(lg);
        }
        var sw_nolm = io_util.Stopwatch.init(tio);
        var done_nolm: usize = 0;
        for (0..n) |_| {
            const ti = try mlx.newData(tok, &tsh, .int32);
            defer _ = mlx.mlx_array_free(ti);
            const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
            _ = mlx.mlx_array_eval(lg);
            _ = mlx.mlx_array_free(lg);
            done_nolm += 1;
        }
        const ms_nolm = @as(f64, @floatFromInt(sw_nolm.read())) / 1.0e6 / @as(f64, @floatFromInt(@max(done_nolm, 1)));
        ctx.skip_lm_head = false;
        log.info("[fwd-ubench] without lm_head: {d:.3} ms/forward  => lm_head = {d:.3} ms\n", .{ ms_nolm, ms - ms_nolm });
        if (profile_pass) {
            trunk.decodeProfileSession(@intCast(rows));
            for (0..n) |_| {
                const ti = try mlx.newData(tok, &tsh, .int32);
                defer _ = mlx.mlx_array_free(ti);
                const lg = xfm_ptr.forwardWith(&ctx, ti) catch break;
                _ = mlx.mlx_array_eval(lg);
                _ = mlx.mlx_array_free(lg);
            }
            trunk.decodeProfileSession(0);
        }
    }
    log.info("[fwd-ubench] done\n", .{});
    xfm_ptr.resetCache() catch {};
}
