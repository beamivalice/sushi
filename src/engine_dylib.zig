//! `libsushi_engine.dylib`: Sushi as an embeddable engine (`engine_abi.zig`, exported as `sushi_engine_v1`).
//! `open` runs `sushi --serve --model` inside the host's process with no listener, its log in its own file and the
//! host's signals left alone; each request is a thread that reads its slot as a streaming `/v1/completions` connection
//! does, so the inference thread, the kernels and the speculative arms are the server's own. One model at a time: the
//! server's state is the process's.

const std = @import("std");
const abi = @import("engine_abi.zig");
const main = @import("main.zig");
const cli_dispatch = @import("cli_dispatch.zig");
const completions = @import("completions.zig");
const stream_pump = @import("stream_pump.zig");
const generation_stream = @import("generation_stream.zig");
const scheduler_mod = @import("scheduler/state.zig");
const slot_outcome = @import("slot_outcome.zig");
const server_mod = @import("server.zig");
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const model = @import("model.zig");
const model_parse = @import("model_parse.zig");
const model_settings = @import("model_settings.zig");
const cooler_side = @import("cooler_side.zig");
const registry = @import("arch/meta.zig");
const arch_vtable = @import("arch/vtable.zig");
const err_name = @import("err_name.zig");
const gpu_mem = @import("gpu_mem.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const sampler = @import("sampler.zig");
const version_mod = @import("version.zig");
const expectError = @import("test_expect.zig").expectError;

// The dylib's root is `src/trellis`'s host root, as `main.zig` is the binary's.
pub const tensor = @import("tensor.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
const shared_cell = @import("shared_cell.zig");
const metrics_mod = @import("metrics.zig");
const model_discovery = @import("model_discovery.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const std_options = main.std_options;

pub const host_cells = .{
    server_state.state_cell,
    server_state.refusal_tls,
    metrics_mod.state_cell,
    model_discovery.stub_meta_cache_cell,
    @import("mcp_types.zig").thinking_watchdog_cell,
};

pub fn keepUnitSharedCells() void {
    shared_cell.keepAll(host_cells);
    if (comptime unit_split.units_enabled) {
        if (comptime !unit_split.isLocal(.shared_cells)) {
            const keep_sc = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_shared_cells_keep" });
            keep_sc();
        }
        if (comptime !unit_split.isLocal(.text_chat)) {
            const keep_tc = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_text_chat_keep_shared" });
            keep_tc();
        }
        if (comptime !unit_split.isLocal(.cooler)) {
            const keep_cooler = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_cooler_keep_shared" });
            keep_cooler();
        }
        if (comptime !unit_split.isLocal(.trellis)) {
            const keep_trellis = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_trellis_keep_shared" });
            keep_trellis();
        }
        if (comptime !unit_split.isLocal(.kv_cache_io)) {
            const keep_kv = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_kv_cache_io_keep_shared" });
            keep_kv();
        }
        if (comptime !unit_split.isLocal(.expert_io_tp)) {
            const keep_exp = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_expert_io_tp_keep_shared" });
            keep_exp();
        }
        if (comptime !unit_split.isLocal(.scheduler)) {
            const keep_scheduler = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_scheduler_keep_shared" });
            keep_scheduler();
        }
        if (comptime !unit_split.isLocal(.media)) {
            const keep_media = @extern(*const fn () callconv(.c) void, .{ .name = "sushi_media_keep_shared" });
            keep_media();
        }
    }
}

comptime {
    @export(&table, .{ .name = abi.entry_symbol });
}

pub const table: abi.Engine = .{
    .probe = &probe,
    .load_bytes = &loadBytes,
    .open = &open,
    .close = &close,
    .submit = &submit,
    .cancel = &cancel,
    .status = &status,
    .memory = &memory,
};

/// What it honours beyond the core (sampling, seed, EOS, cancel); the host's tokenizer and template render the prompt.
const caps: abi.Caps = .{ .penalties = true, .batches = true, .drafts = true, .prefix_cache = true };
/// How long a request thread waits for a token before it looks for a cancel: bounds a cancel's latency in a prefill.
const cancel_poll_ms = 50;

const gpa = std.heap.c_allocator;
var threaded: std.Io.Threaded = undefined;
var process_mu: std.c.pthread_mutex_t = .{};
var io_ready = false;
var process_ready = false;
/// Taken by `open`, given back when it fails or `close` ends: one engine per process.
var claimed: std.atomic.Value(bool) = .init(false);
/// The open engine; the embedded client (`hold`) takes no argument, so it finds its engine here.
var the: ?*State = null;
/// Thread-local backing storage for the error name returned in `open()`'s `abi.Verdict.why`
/// when `serve_thread` fails before loading (outlives `State`, which `start()` frees on error).
threadlocal var last_open_err_buf: [128]u8 = @splat(0);

fn io() std.Io {
    return threaded.io();
}

const State = struct {
    arena: std.heap.ArenaAllocator,
    args: []const []const u8 = &.{},
    serve_thread: std.Thread = undefined,
    /// Set once the model serves (`loaded`) or the serve ended without it.
    ready: std.Io.Event = .unset,
    loaded: bool = false,
    err: ?anyerror = null,
    /// Error name formatted on `serve_thread` via `err_name.format(err)` so `open()` never reads
    /// a stale or empty `err_name.last_tls` from the caller thread.
    err_name_buf: [128]u8 = @splat(0),
    err_name_len: usize = 0,
    /// Set by `close` once every request has finished: the held client then ends the serve.
    closing: std.Io.Event = .unset,
    mu: std.Io.Mutex = .init,
    idle: std.Io.Condition = .init,
    shutting: bool = false,
    reqs: std.ArrayList(*Req) = .empty,

    fn recordErr(self: *State, err: anyerror) void {
        self.err = err;
        const ename = err_name.format(err);
        self.err_name_len = @min(ename.len, self.err_name_buf.len);
        @memcpy(self.err_name_buf[0..self.err_name_len], ename[0..self.err_name_len]);
    }

    fn copyErrNameTo(self: *const State, dst: []u8) []const u8 {
        if (self.err_name_len == 0) return "";
        const n = @min(self.err_name_len, dst.len);
        @memcpy(dst[0..n], self.err_name_buf[0..n]);
        return dst[0..n];
    }
};

const Req = struct {
    id: u64,
    sink: abi.Sink,
    prompt: []u32,
    eos: []u32,
    max_tokens: u32,
    sampling: sampler.SamplingParams,
    no_drafts: bool,
    prefilled: std.atomic.Value(bool) = .init(false),
    cancelled: std.atomic.Value(bool) = .init(false),

    fn emit(r: *Req, ev: abi.Event) abi.Action {
        return r.sink.event(r.sink.ctx, r.id, &ev);
    }

    fn deinit(r: *Req) void {
        gpa.free(r.prompt);
        gpa.free(r.eos);
        gpa.destroy(r);
    }
};

/// A pack this build serves to a host: its path is absolute, its config parses and `refusalOf` finds nothing.
fn probe(model_dir: abi.Str, _: abi.Str, out: *abi.Verdict) callconv(.c) bool {
    const dir = model_dir.slice();
    if (!std.fs.path.isAbsolute(dir)) {
        out.* = .refuse(.unsupported, "ModelDirNotAbsolute");
        return false;
    }
    ensureIo();
    err_name.clearLast();
    var cfg = model_parse.parseConfig(io(), gpa, dir) catch |err| {
        out.* = .{ .code = .unsupported, .why = .of(err_name.format(err)) };
        return false;
    };
    defer cfg.deinit(gpa);
    const why = refusalOf(&cfg) orelse return true;
    out.* = .{ .code = .unsupported, .why = .of(why) };
    return false;
}

/// Why a host may not route a pack here, or null: its model type is one the registry marks `guest` and it loads on
/// Sushi Cooler, as the dylib links no MLX.
fn refusalOf(cfg: *const model.ModelConfig) ?[]const u8 {
    for (registry.guest_model_types) |m| if (std.mem.eql(u8, m, cfg.model_type)) {
        const tag = registry.ofModelType(m) orelse continue;
        if (arch_vtable.getOpt(tag) == null) return "this model type is not linked into this engine build";
        return cooler_side.formatGap(cfg);
    };
    return "sushi's engine serves only the model types its registry routes to a host (registry.guest_model_types)";
}

/// Sushi bills its own load at `open` (the `[preflight]` line, against the memory free beside the host's) and refuses
/// one that does not fit by name: its bill is priced on the inference thread as the load runs.
fn loadBytes(_: *const abi.Open, bytes: *u64) callconv(.c) abi.Verdict {
    bytes.* = 0;
    return .{};
}

fn open(o: *const abi.Open, info: *abi.Info, out: *abi.Verdict) callconv(.c) ?*anyopaque {
    if (o.size != 0 and o.size < @sizeOf(abi.Open)) {
        out.* = .refuse(.unsupported, "OpenStructTooSmall");
        return null;
    }
    const dir = o.model_dir.slice();
    if (!std.fs.path.isAbsolute(dir)) {
        out.* = .refuse(.failed, "ModelDirNotAbsolute");
        return null;
    }
    if (claimed.swap(true, .acquire)) {
        out.* = .refuse(.busy, "sushi serves one model per process: close the open one first");
        return null;
    }
    ensureProcess();
    err_name.clearLast();
    // Enforce Cooler-only guest eligibility even if the host bypassed `probe`.
    if (model_parse.parseConfig(io(), gpa, dir)) |parsed_cfg| {
        var cfg = parsed_cfg;
        defer cfg.deinit(gpa);
        if (refusalOf(&cfg)) |why| {
            claimed.store(false, .release);
            out.* = .{ .code = .unsupported, .why = .of(why) };
            return null;
        }
    } else |_| {}
    var captured_err: []const u8 = "";
    const st = start(o, &captured_err) catch |err| {
        claimed.store(false, .release);
        const why = if (err == error.RefusalLogged)
            (if (std.c.getenv("HOME") != null) refusal_logged else refusal_logged_no_file)
        else if (captured_err.len != 0)
            captured_err
        else
            err_name.format(err);
        out.* = .{ .code = .failed, .why = .of(why) };
        return null;
    };
    describe(st, info) catch |err| {
        close(st);
        out.* = .{ .code = .failed, .why = .of(err_name.format(err)) };
        return null;
    };
    return st;
}

/// A refusal the serve named in its own log, which the host's does not hold.
const refusal_logged = "sushi refused the pack: ~/.sushi/logs/sushi-engine.log names why";
const refusal_logged_no_file = "sushi refused the pack (no log file: HOME is unset)";

/// Initializes the I/O runtime and silences stderr once per process, without touching the GPU (safe for `probe`).
fn ensureIo() void {
    keepUnitSharedCells();
    _ = std.c.pthread_mutex_lock(&process_mu);
    defer _ = std.c.pthread_mutex_unlock(&process_mu);
    if (io_ready) return;
    io_ready = true;
    threaded = .init(gpa, .{});
    log.disableStderr();
}

/// The process setup `main` does before any command, once per process, and Sushi's log off the host's stderr.
fn ensureProcess() void {
    ensureIo();
    _ = std.c.pthread_mutex_lock(&process_mu);
    defer _ = std.c.pthread_mutex_unlock(&process_mu);
    if (process_ready) return;
    process_ready = true;
    main.initProcess(io(), true);
}

fn resetLaunchGlobals() void {
    runtime_state.shared().shutdown_requested.store(false, .release);
    runtime_state.shared().max_concurrent = 0;
    runtime_state.shared().max_concurrent_flag = null;
    model_settings.shared().launch_locks = .{};
}

fn start(o: *const abi.Open, captured_err: *[]const u8) !*State {
    const st = try gpa.create(State);
    st.* = .{ .arena = .init(gpa) };
    errdefer {
        st.arena.deinit();
        gpa.destroy(st);
    }
    st.args = try serveArgs(st.arena.allocator(), o);
    resetLaunchGlobals();
    the = st;
    errdefer the = null;
    // The binary's main thread runs this flow on a 32 MiB stack (`build.zig`).
    st.serve_thread = try std.Thread.spawn(.{ .stack_size = 32 << 20 }, serve, .{st});
    st.ready.waitUncancelable(io());
    if (!st.loaded) {
        st.serve_thread.join();
        const copied = st.copyErrNameTo(&last_open_err_buf);
        captured_err.* = if (copied.len != 0) copied else "ServeEndedBeforeLoad";
        return st.err orelse error.ServeEndedBeforeLoad;
    }
    return st;
}

/// The serve's command line: the pack (an absolute folder: no other reading of `--model` serves it here), the host's
/// context and concurrency when it names them, no image tower (no `Caps.images`), no request timeout (the host cancels),
/// and a log file of its own.
fn serveArgs(a: std.mem.Allocator, o: *const abi.Open) ![]const []const u8 {
    const dir = o.model_dir.slice();
    if (!std.fs.path.isAbsolute(dir)) return error.ModelDirNotAbsolute;
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "sushi", "--serve", "--model", try a.dupe(u8, dir), "--no-vision", "--timeout", "0" });
    if (o.context > 0) try args.appendSlice(a, &.{ "--ctx-size", try std.fmt.allocPrint(a, "{d}", .{o.context}) });
    if (o.max_concurrent > 0) try args.appendSlice(a, &.{ "--max-concurrent", try std.fmt.allocPrint(a, "{d}", .{o.max_concurrent}) });
    if (std.c.getenv("HOME")) |home| try args.appendSlice(a, &.{ "--log-file", try std.fmt.allocPrint(a, "{s}/.sushi/logs/sushi-engine.log", .{std.mem.span(home)}) });
    return args.items;
}

fn serve(st: *State) void {
    var dispatch: cli_dispatch.DispatchState = .{ .args = st.args, .embedded = &hold, .hosted = true };
    main.serveDispatched(gpa, io(), &dispatch) catch |err| {
        st.recordErr(err);
    };
    st.ready.set(io());
}

/// The embedded client `serve` starts once the model is up: it holds the serve open until `close`.
fn hold() anyerror!std.Thread {
    return std.Thread.spawn(.{}, holdOpen, .{the.?});
}

fn holdOpen(st: *State) void {
    st.loaded = true;
    st.ready.set(io());
    st.closing.waitUncancelable(io());
    server_mod.requestShutdown();
}

fn describe(st: *State, info: *abi.Info) !void {
    const sch = server_state.shared().global_scheduler orelse return error.NoScheduler;
    const lm = try sch.ensureLoaded("", null);
    defer sch.release(lm);
    const config = lm.config.?;
    const a = st.arena.allocator();
    info.* = .{
        .name = .of("sushi"),
        .version = .of(version_mod.current()),
        .caps = caps,
        .threading = .own_thread,
        .context_window = bills_ledger.getEffectiveContextLength(config),
        .max_concurrent = config.max_concurrent,
        .embedding_dims = 0,
        .eos = .of(try a.dupe(u32, config.eosTokenSlice())),
        .startup = .of(try std.fmt.allocPrint(a, "sushi {s} serves {s} on Sushi Cooler; its log: {s}", .{ version_mod.current(), config.model_type, log.filePath() orelse "none" })),
    };
}

/// Cancels every request, waits for each to finish, then ends the serve.
fn close(e: *anyopaque) callconv(.c) void {
    const st: *State = @ptrCast(@alignCast(e));
    st.mu.lockUncancelable(io());
    st.shutting = true;
    for (st.reqs.items) |r| r.cancelled.store(true, .release);
    while (st.reqs.items.len > 0) st.idle.waitUncancelable(io(), &st.mu);
    st.mu.unlock(io());
    st.closing.set(io());
    st.serve_thread.join();
    resetLaunchGlobals();
    st.reqs.deinit(gpa);
    st.arena.deinit();
    gpa.destroy(st);
    the = null;
    claimed.store(false, .release);
}

fn submit(e: *anyopaque, id: u64, r: *const abi.Request, sink: abi.Sink) callconv(.c) abi.Verdict {
    if (r.size != 0 and r.size < @sizeOf(abi.Request)) return .refuse(.unsupported, "RequestStructTooSmall");
    const st: *State = @ptrCast(@alignCast(e));
    if (abi.refusal(caps, abi.needs(r))) |v| return v;
    const req = newReq(id, r, sink) catch return .refuse(.failed, "out of memory");
    st.mu.lockUncancelable(io());
    defer st.mu.unlock(io());
    if (st.shutting) {
        req.deinit();
        return .refuse(.busy, "sushi is closing");
    }
    st.reqs.append(gpa, req) catch {
        req.deinit();
        return .refuse(.failed, "out of memory");
    };
    const t = std.Thread.spawn(.{}, run, .{ st, req }) catch {
        _ = st.reqs.pop();
        req.deinit();
        return .refuse(.failed, "could not start the request's thread");
    };
    t.detach();
    return .{};
}

fn newReq(id: u64, r: *const abi.Request, sink: abi.Sink) !*Req {
    const prompt = try gpa.dupe(u32, r.prompt.slice());
    errdefer gpa.free(prompt);
    const eos = try gpa.dupe(u32, r.eos.slice());
    errdefer gpa.free(eos);
    const req = try gpa.create(Req);
    req.* = .{ .id = id, .sink = sink, .prompt = prompt, .eos = eos, .max_tokens = r.max_tokens, .sampling = samplingOf(r.sampling), .no_drafts = r.no_drafts };
    return req;
}

/// The host's resolved sampling, as Sushi's sampler reads it.
fn samplingOf(s: abi.Sampling) sampler.SamplingParams {
    return .{
        .temperature = s.temperature,
        .top_p = s.top_p,
        .top_k = s.top_k,
        .min_p = s.min_p,
        .repeat_penalty = s.repeat_penalty,
        .presence_penalty = s.presence_penalty,
        .frequency_penalty = s.frequency_penalty,
        .seed = if (s.seeded) s.seed else null,
    };
}

fn cancel(e: *anyopaque, id: u64) callconv(.c) void {
    const st: *State = @ptrCast(@alignCast(e));
    st.mu.lockUncancelable(io());
    defer st.mu.unlock(io());
    for (st.reqs.items) |r| if (r.id == id) r.cancelled.store(true, .release);
}

fn status(e: *anyopaque, out: *abi.Status) callconv(.c) void {
    const st: *State = @ptrCast(@alignCast(e));
    st.mu.lockUncancelable(io());
    defer st.mu.unlock(io());
    var running: u32 = 0;
    for (st.reqs.items) |r| running += @intFromBool(r.prefilled.load(.acquire));
    out.* = .{ .running = running, .waiting = @as(u32, @intCast(st.reqs.items.len)) - running };
}

fn memory(_: *anyopaque, out: *abi.Memory) callconv(.c) void {
    out.* = .{ .active = gpu_mem.activeBytes(), .cache = gpu_mem.cacheBytes(), .peak = gpu_mem.peakBytes() };
}

/// A request's thread: its events, then it leaves the open engine's list (the last one wakes `close`).
fn run(st: *State, req: *Req) void {
    drive(req);
    st.mu.lockUncancelable(io());
    for (st.reqs.items, 0..) |r, i| if (r == req) {
        _ = st.reqs.swapRemove(i);
        break;
    };
    if (st.reqs.items.len == 0) st.idle.broadcast(io());
    st.mu.unlock(io());
    req.deinit();
}

fn drive(req: *Req) void {
    if (req.cancelled.load(.acquire)) {
        _ = req.emit(.{ .kind = .finished, .reason = .cancelled });
        return;
    }
    const sch = server_state.shared().global_scheduler orelse return fail(req, error.NoScheduler, .{ 0, 0 });
    const lm = sch.ensureLoaded("", null) catch |err| return fail(req, err, .{ 0, 0 });
    defer sch.release(lm);
    if (req.cancelled.load(.acquire)) {
        _ = req.emit(.{ .kind = .finished, .reason = .cancelled });
        return;
    }
    const job = completions.idsJob(lm, req.prompt, req.max_tokens, req.sampling, req.eos, req.no_drafts) catch |err|
        return fail(req, err, .{ req.prompt.len, bills_ledger.getEffectiveContextLength(lm.config.?) });
    if (req.cancelled.load(.acquire)) {
        _ = req.emit(.{ .kind = .finished, .reason = .cancelled });
        return;
    }
    var sub = stream_pump.submitSurfaceSlot(null, job, "engine") catch |err| return fail(req, err, .{ 0, 0 });
    defer sub.deinit(gpa, sch);
    const ts = &sub.ts;
    var stopped = false;
    while (!stopped) {
        const slot = ts.slot orelse sub.slot;
        if (req.cancelled.load(.acquire) and !slot.cancelled.load(.acquire)) slot.cancel();
        switch (ts.nextOrIdle(gpa, cancel_poll_ms) catch |err| {
            const bill = slot.memory_context_refusal;
            ts.finalize(sch);
            return fail(req, err, if (bill) |b| .{ b.needed, b.available } else .{ 0, 0 });
        }) {
            .token => |t| {
                if (!req.prefilled.load(.monotonic)) stopped = prefilled(req, sub.slot, job.prompt_ids.len);
                if (!stopped) stopped = req.emit(.{ .kind = .tokens, .tokens = .of(&.{t}) }) == .stop;
            },
            .done => break,
            .idle => {},
        }
    }
    if (stopped) ts.finalizeStopped(sch) else ts.finalize(sch);
    var perf_buf: [160]u8 = undefined;
    const perf = generation_stream.formatPerfBracket(&perf_buf, ts.prompt_tokens, ts.cached_tokens, ts.completion_tokens, ts.prefill_ns, ts.decode_ns);
    log.info("  <- {d}+{d} tokens to the host [{s}] [{s}] req={d}\n", .{ ts.prompt_tokens, ts.completion_tokens, perf, ts.finish_reason, job.request_id });
    if (!req.prefilled.load(.monotonic) and !ts.cancelled) stopped = prefilled(req, sub.slot, job.prompt_ids.len);
    const stats: abi.Stats = .{
        .rounds = sub.slot.spec_totals.rounds,
        .drafted = sub.slot.spec_totals.drafted,
        .accepted = sub.slot.spec_totals.accepted,
        .prefill_ns = ts.prefill_ns,
        .decode_ns = ts.decode_ns,
        .spec_mode = .of(@tagName(sub.slot.spec_mode)),
    };
    _ = req.emit(.{
        .kind = .finished,
        .reason = if (stopped) .stop else reasonOf(ts.cancelled, ts.finish_reason),
        .stats = &stats,
        .finish_details = .of(ts.finish_details orelse ""),
    });
}

fn prefilled(req: *Req, slot: *const scheduler_mod.Slot, prompt_len: usize) bool {
    const total: u32 = if (slot.prompt_tokens > 0) slot.prompt_tokens else @intCast(prompt_len);
    const cached: u32 = if (slot.prompt_tokens > 0) slot_outcome.settledCachedTokens(slot) else @min(slot.cached_tokens, total);
    const stop = req.emit(.{ .kind = .prefilled, .prompt_tokens = total, .cached = cached }) == .stop;
    req.prefilled.store(true, .release);
    return stop;
}

fn fail(req: *Req, err: anyerror, figures: [2]u64) void {
    _ = req.emit(failed(err, figures));
}

/// The `finished(failed)` the host's stream reads: Sushi's error under the host's name for it, with the figures the
/// host quotes for its two named refusals (a prompt past the context: its tokens and the context; a prefill that does
/// not fit: the bytes needed and available).
fn failed(err: anyerror, figures: [2]u64) abi.Event {
    const quoted = err == error.PromptExceedsContext or err == error.PrefillDoesNotFit;
    return .{
        .kind = .finished,
        .reason = .failed,
        .verdict = .{ .code = .failed, .why = .of(if (err == error.PromptExceedsContext) "PromptPastServedContext" else err_name.format(err)) },
        .refused_needed = if (quoted) figures[0] else 0,
        .refused_available = if (quoted) figures[1] else 0,
    };
}

/// A finished stream's reason as the host reads it.
fn reasonOf(cancelled: bool, finish_reason: []const u8) abi.Reason {
    if (cancelled) return .cancelled;
    return if (std.mem.eql(u8, finish_reason, "length")) .length else .stop;
}

const testing = std.testing;

test "engine dylib: the table is the one mlx-serve reads, under its entry symbol" {
    try testing.expectEqual(@as(u32, @sizeOf(abi.Engine)), table.size);
    try testing.expectEqual(abi.version, table.version);
    try testing.expect(table.context_for == null and table.step == null);
}

test "engine dylib: a host is routed only a guest model type that loads on Sushi Cooler" {
    const stq: model.ModelConfig = .{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4, .expert_quant_codebook = .spec1 };
    const ds: model.ModelConfig = .{ .model_type = "deepseek_v41" };
    for ([_]*const model.ModelConfig{ &stq, &ds }) |c| {
        const guest = for (registry.guest_model_types) |m| {
            if (std.mem.eql(u8, m, c.model_type)) break true;
        } else false;
        try testing.expectEqual(guest, refusalOf(c) == null);
    }
    const m5: model.ModelConfig = .{ .model_type = "mistral5" };
    try testing.expectEqual(registry.ofModelType("mistral5") != null, refusalOf(&m5) == null);
    const affine: model.ModelConfig = .{ .model_type = "qwen4_moe", .quant_bits = 8 };
    try testing.expect(refusalOf(&affine) != null);
    for ([_][]const u8{ "step5_vl", "llama", "not_a_served_arch" }) |t| {
        const c: model.ModelConfig = .{ .model_type = t };
        try testing.expect(refusalOf(&c) != null);
    }
}

test "engine dylib: probe refuses empty or relative model_dir without crashing" {
    for ([_][]const u8{ "", "packs/q", "./relative" }) |dir| {
        var v: abi.Verdict = .{};
        try testing.expect(!probe(.of(dir), .{}, &v));
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expectEqualStrings("ModelDirNotAbsolute", v.why.slice());
    }
}

test "engine dylib: the serve's command line names the host's pack, context, and max_concurrent, and refuses a relative pack" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var o: abi.Open = .{ .model_dir = .of("/packs/q"), .model_type = .{}, .config_json = .{}, .context = 4096, .max_concurrent = 4, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = undefined };
    const args = try serveArgs(arena.allocator(), &o);
    try testing.expectEqualStrings("/packs/q", args[3]);
    try testing.expectEqualStrings("--ctx-size", args[7]);
    try testing.expectEqualStrings("4096", args[8]);
    try testing.expectEqualStrings("--max-concurrent", args[9]);
    try testing.expectEqualStrings("4", args[10]);
    for ([_][]const u8{ "", "packs/q", "--port" }) |dir| {
        o.model_dir = .of(dir);
        try expectError(error.ModelDirNotAbsolute, serveArgs(arena.allocator(), &o));
    }
}

test "engine dylib: a failure reaches the host under its name, with the figures of the two refusals it quotes" {
    const past = failed(error.PromptExceedsContext, .{ 70, 64 });
    try testing.expectEqual(abi.Reason.failed, past.reason);
    try testing.expectEqualStrings("PromptPastServedContext", past.verdict.why.slice());
    try testing.expectEqual(@as(u64, 70), past.refused_needed);
    try testing.expectEqual(@as(u64, 64), past.refused_available);
    const nofit = failed(error.PrefillDoesNotFit, .{ 9 << 30, 4 << 30 });
    try testing.expectEqualStrings("PrefillDoesNotFit", nofit.verdict.why.slice());
    try testing.expectEqual(@as(u64, 9 << 30), nofit.refused_needed);
    try testing.expectEqual(@as(u64, 4 << 30), nofit.refused_available);
    const other = failed(error.EmptyPrompt, .{ 3, 4 });
    try testing.expectEqualStrings("EmptyPrompt", other.verdict.why.slice());
    try testing.expectEqual(@as(u64, 0), other.refused_needed);
}

test "engine dylib: the host's sampling reaches the sampler, a seed only when it is set" {
    const s = samplingOf(.{ .temperature = 0.6, .top_p = 0.95, .top_k = 20, .min_p = 0.05, .seed = 7, .seeded = true, .repeat_penalty = 1.1, .presence_penalty = 0.5, .frequency_penalty = 0.25 });
    try testing.expectEqual(@as(f32, 0.6), s.temperature);
    try testing.expectEqual(@as(u32, 20), s.top_k);
    try testing.expectEqual(@as(?u64, 7), s.seed);
    try testing.expectEqual(@as(f32, 0.25), s.frequency_penalty);
    try testing.expectEqual(@as(?u64, null), samplingOf(.{ .seed = 7 }).seed);
}

test "engine dylib: a finished stream's reason" {
    try testing.expectEqual(abi.Reason.length, reasonOf(false, "length"));
    try testing.expectEqual(abi.Reason.stop, reasonOf(false, "stop"));
    try testing.expectEqual(abi.Reason.cancelled, reasonOf(true, "length"));
}

test "engine dylib: a request that needs logprobs, grammar or an image is refused by name" {
    const prompt = [_]u32{1};
    try testing.expect(abi.refusal(caps, abi.needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .sampling = .{ .repeat_penalty = 1.1 } })) == null);
    try testing.expectEqualStrings("Caps.logprobs is not declared by this engine for this model", abi.refusal(caps, abi.needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .logprobs = 1 })).?.why.slice());
}

test "engine dylib: prefilled reports settled cached tokens even when prefill_progress.cache is zero" {
    const Capture = struct {
        prompt_tokens: u32 = 0,
        cached: u32 = 0,
        ret: abi.Action = .go,
        fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.prompt_tokens = ev.prompt_tokens;
            self.cached = ev.cached;
            return self.ret;
        }
    };
    var cap: Capture = .{ .ret = .stop };
    var req: Req = .{
        .id = 7,
        .sink = .{ .ctx = &cap, .event = &Capture.onEvent },
        .prompt = &.{},
        .eos = &.{},
        .max_tokens = 4,
        .sampling = .{},
        .no_drafts = false,
    };
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, testing.allocator, @import("scheduler/test_harness.zig").testSlotModel());
    slot.prompt_tokens = 128;
    slot.cached_tokens = 96;
    slot.prefill_progress = .{}; // metrics/observe off in hosted mode
    try testing.expect(prefilled(&req, &slot, 128));
    try testing.expect(req.prefilled.load(.acquire));
    try testing.expectEqual(@as(u32, 128), cap.prompt_tokens);
    try testing.expectEqual(@as(u32, 96), cap.cached);
}
