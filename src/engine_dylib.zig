//! `libsushi_engine.dylib`: Sushi as an embeddable engine (`engine_abi.zig`, exported as `sushi_engine_v1`).
//! `open` runs `sushi --serve --model` inside the host's process with no listener, its log in its own file and the
//! host's signals left alone; each request is a thread that reads its slot as a streaming `/v1/completions` connection
//! does, so the inference thread, the kernels and the speculative arms are the server's own. One model at a time: the
//! server's state is the process's.

const std = @import("std");
const abi = @import("engine_abi.zig");
const main = @import("main.zig");
const cli_dispatch = @import("cli_dispatch.zig");
const request_admission = @import("request_admission.zig");
const request_policy = @import("request_policy.zig");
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
const arch_media = @import("arch/media.zig");
const media = @import("media_types.zig");
const chat = @import("text_chat.zig").chat;
const prefix_cache = @import("prefix_cache_client.zig");
const err_name = @import("err_name.zig");
const gpu_mem = @import("gpu_mem.zig");
const bills_ledger = @import("billing/ledger_plan.zig");
const bills_policy = @import("billing/policy.zig");
const sampler = @import("sampler.zig");
const version_mod = @import("version.zig");
const expectError = @import("test_expect.zig").expectError;

// The dylib's root is `src/trellis`'s host root, as `main.zig` is the binary's.
pub const tensor = @import("tensor.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
const shared_cell = @import("shared_cell.zig");
const metrics_mod = @import("metrics.zig");
const metrics_history = @import("metrics_history.zig");
const model_discovery = @import("model_discovery.zig");
pub const log = @import("log.zig");
pub const io_util = @import("io_util.zig");
pub const std_options = main.std_options;

pub const host_cells = .{
    server_state.state_cell,
    server_state.refusal_tls,
    metrics_mod.state_cell,
    metrics_history.process_cell,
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
    .media_rows = &mediaRows,
};

/// What it honours beyond the core (sampling, seed, EOS, cancel); the host's tokenizer and template render the prompt.
/// Images only when the open pack's tower loaded.
fn capsFor(has_tower: bool) abi.Caps {
    return .{ .penalties = true, .images = has_tower, .batches = true, .drafts = true, .prefix_cache = true };
}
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
    caps: abi.Caps = .{},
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

/// One image of a request: where the host laid its run, and its pixels as a file the tower's turn decodes.
const Image = struct { at: u32, width: u32, height: u32, bmp: []u8 };

const Req = struct {
    id: u64,
    sink: abi.Sink,
    prompt: []u32,
    images: []Image = &.{},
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
        freeImages(r.images);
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
    model_settings.shared().vision_dynamic_flag = null;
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
/// context and concurrency when it names them, an image tower that takes memory only while it encodes (a pack without
/// one serves text), no request timeout (the host cancels), and a log file of its own.
fn serveArgs(a: std.mem.Allocator, o: *const abi.Open) ![]const []const u8 {
    const dir = o.model_dir.slice();
    if (!std.fs.path.isAbsolute(dir)) return error.ModelDirNotAbsolute;
    var args: std.ArrayList([]const u8) = .empty;
    try args.appendSlice(a, &.{ "sushi", "--serve", "--model", try a.dupe(u8, dir), "--vision-dynamic", "--timeout", "0" });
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
    st.caps = capsFor(lm.vision_encoder != null);
    info.* = .{
        .name = .of("sushi"),
        .version = .of(version_mod.current()),
        .caps = st.caps,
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

fn badSpan(s: anytype) bool {
    return s.ptr == null and s.len > 0;
}

fn submit(e: *anyopaque, id: u64, r: *const abi.Request, sink: abi.Sink) callconv(.c) abi.Verdict {
    if (r.size != 0 and r.size < @sizeOf(abi.Request)) return .refuse(.unsupported, "RequestStructTooSmall");
    if (badSpan(r.prompt) or badSpan(r.media) or badSpan(r.eos)) return .refuse(.unsupported, "InvalidSpan");
    const st: *State = @ptrCast(@alignCast(e));
    if (abi.refusal(st.caps, abi.needs(r))) |v| return v;
    const req = newReq(id, r, sink) catch |err| return switch (err) {
        error.TooManyImages => .refuse(.too_large, "TooManyImages"),
        error.MediaPixelsMismatch => .refuse(.unsupported, "MediaPixelsMismatch"),
        error.OutOfMemory => .refuse(.failed, "out of memory"),
    };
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
    const images = try keepImages(r.media.slice());
    errdefer freeImages(images);
    const req = try gpa.create(Req);
    req.* = .{ .id = id, .sink = sink, .prompt = prompt, .images = images, .eos = eos, .max_tokens = r.max_tokens, .sampling = samplingOf(r.sampling), .no_drafts = r.no_drafts };
    return req;
}

/// The request's own copy of its images: the host's pixels are valid only during `submit`.
fn keepImages(items: []const abi.Media) error{ OutOfMemory, TooManyImages, MediaPixelsMismatch }![]Image {
    if (items.len > chat.MAX_REQUEST_IMAGES) return error.TooManyImages;
    const out = try gpa.alloc(Image, items.len);
    var n: usize = 0;
    errdefer {
        for (out[0..n]) |im| gpa.free(im.bmp);
        gpa.free(out);
    }
    for (items, out) |m, *im| {
        if (m.kind != .image or badSpan(m.data)) return error.MediaPixelsMismatch;
        const rgb = m.data.slice();
        if (!media.imageDimsWithinCap(m.width, m.height) or rgb.len != @as(usize, m.width) * m.height * 3) return error.MediaPixelsMismatch;
        im.* = .{ .at = m.at, .width = m.width, .height = m.height, .bmp = media.bmpOfRgb(gpa, rgb, m.width, m.height) catch |err| switch (err) {
            error.InvalidImage => return error.MediaPixelsMismatch,
            error.OutOfMemory => return error.OutOfMemory,
        } };
        n += 1;
    }
    return out;
}

fn freeImages(images: []Image) void {
    for (images) |im| gpa.free(im.bmp);
    gpa.free(images);
}

fn mediaRows(e: *anyopaque, m: *const abi.Media) callconv(.c) u32 {
    const st: *State = @ptrCast(@alignCast(e));
    if (!st.caps.images or m.kind != .image) return 0;
    const sch = server_state.shared().global_scheduler orelse return 0;
    const lm = sch.ensureLoaded("", null) catch return 0;
    defer sch.release(lm);
    return placedLen(media.MediaTarget.from(lm), m.width, m.height);
}

/// The image as the request path holds an upload: still a file, at the size the arch's processor will reach.
fn planned(config: *const model.ModelConfig, width: u32, height: u32, bmp: []const u8) ?chat.ImageData {
    if (!media.imageDimsWithinCap(width, height)) return null;
    const plan = arch_media.planImage(media.visionPreprocFromConfig(config), width, height) orelse return null;
    return .{ .pixels = bmp, .width = plan.width, .height = plan.height, .grid_h = plan.grid_h, .grid_w = plan.grid_w, .undecoded = true };
}

/// The prompt tokens one image takes, any break and end tokens of the arch included; 0 = not taken.
fn placedLen(target: media.MediaTarget, width: u32, height: u32) u32 {
    const image = planned(target.config, width, height, "") orelse return 0;
    const messages = [_]chat.Message{.{ .role = "user", .content = "", .images = &.{image} }};
    var flat = media.flattenMedia(gpa, &messages) catch return 0;
    defer flat.deinit(gpa);
    var out = media.placeRequestMedia(gpa, target, &messages, flat, &.{target.config.image_token_id}) catch return 0;
    switch (out) {
        .placed => |*p| {
            defer p.deinit(gpa);
            return @intCast(p.ids.len);
        },
        .refused => return 0,
    }
}

/// `len` placeholders the host laid from `at` in place of one rendered placeholder.
const Run = struct { at: u32, len: u32 };

/// The prompt as the chat template rendered it, one placeholder an image: the request path lays each image out itself,
/// as only the arch knows its break and end tokens.
fn collapse(prompt: []const u32, runs: []const Run, token: u32) ![]u32 {
    var out: std.ArrayList(u32) = try .initCapacity(gpa, prompt.len);
    errdefer out.deinit(gpa);
    var from: usize = 0;
    for (runs) |r| {
        const end = @as(usize, r.at) + r.len;
        if (r.len == 0 or r.at < from or end > prompt.len or !std.mem.allEqual(u32, prompt[r.at..end], token)) return error.MediaPlaceholderMismatch;
        out.appendSliceAssumeCapacity(prompt[from..r.at]);
        out.appendAssumeCapacity(token);
        from = end;
    }
    out.appendSliceAssumeCapacity(prompt[from..]);
    return out.toOwnedSlice(gpa);
}

/// The request's images placed and keyed by the server's own request path; `req.prompt` is then the laid-out prompt.
fn prepareMedia(req: *Req, target: media.MediaTarget, ctx: usize) !media.PreparedMedia {
    if (req.images.len == 0) return .{};
    const images = try gpa.alloc(chat.ImageData, req.images.len);
    defer gpa.free(images);
    const runs = try gpa.alloc(Run, req.images.len);
    defer gpa.free(runs);
    for (req.images, images, runs) |im, *image, *r| {
        image.* = planned(target.config, im.width, im.height, im.bmp) orelse return error.MediaRefused;
        const len = placedLen(target, im.width, im.height);
        if (len == 0) return error.MediaRefused;
        r.* = .{ .at = im.at, .len = len };
    }
    const rendered = try collapse(req.prompt, runs, target.config.image_token_id);
    gpa.free(req.prompt);
    req.prompt = rendered;
    const messages = [_]chat.Message{.{ .role = "user", .content = "", .images = images }};
    switch (try media.prepareRequestMedia(gpa, target, &messages, &req.prompt, ctx)) {
        .ready => |m| return m,
        .refused => |*fault| {
            log.warn("  media refused: {s}\n", .{fault.text()});
            return error.MediaRefused;
        },
    }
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
    const config = lm.config.?;
    const effective_ctx = bills_ledger.getEffectiveContextLength(config);
    if (req.prompt.len == 0) return fail(req, error.EmptyPrompt, .{ req.prompt.len, effective_ctx });
    if (req.prompt.len >= effective_ctx) return fail(req, error.PromptExceedsContext, .{ req.prompt.len, effective_ctx });
    // Freed after the slot completes, which reads the image files until its tower has run.
    var prepared = prepareMedia(req, media.MediaTarget.from(lm), effective_ctx) catch |err| return fail(req, err, .{ 0, 0 });
    defer prepared.deinit(gpa);
    const mtp_loaded = lm.mtp != null;
    const lookup_only = if (lm.mtp) |head| head.isLookupOnly() else false;
    const default_mtp = if (mtp_loaded and lookup_only)
        true
    else
        request_admission.defaultEnableMtpForStreaming(
            mtp_loaded,
            config.isMoe(),
            bills_policy.forceMtpFor(config),
            request_admission.nativeMeasuredMoeHead(lm),
            model.isServedArch(config.model_type),
            config.expert_streaming and !config.stream_mtp_head,
        );
    const enable_mtp = request_admission.admitMtpForCtx(!req.no_drafts and mtp_loaded and default_mtp, req.prompt.len);
    const max_tokens = request_policy.clampMaxTokens(req.max_tokens, true, req.prompt.len, effective_ctx);
    const request_id = request_admission.takeRequestId();
    if (req.cancelled.load(.acquire)) {
        _ = req.emit(.{ .kind = .finished, .reason = .cancelled });
        return;
    }
    const stream_mode = request_admission.pickStreamMode(enable_mtp, request_admission.mtpCapable(lm), req.sampling);
    if (stream_mode == .drafter) log.info("  drafter=enabled (engine, block_size={d}) req={d}\n", .{ lm.drafter_block_size, request_id });
    if (stream_mode == .mtp) log.info("  {s}=enabled (engine, depth={d}) req={d}\n", .{ request_admission.headDrafterName(lm), lm.mtp_depth, request_id });
    request_admission.noteMtpRefused(enable_mtp, request_admission.mtpCapable(lm), req.sampling);

    const deferred = prepared.deferred;
    prepared.deferred = null; // `submit` owns it, even when it refuses
    const slot = sch.submit(.{
        .request_id = request_id,
        .model = lm,
        .prompt_ids = req.prompt,
        .full_prompt = req.prompt,
        .keep_ids = true,
        .cached_tokens = 0,
        .has_tools = false,
        .enable_thinking = false,
        .sampling = req.sampling,
        .eos_token_ids = req.eos,
        .max_tokens = max_tokens,
        .timeout_ns = request_admission.getTimeoutNs(),
        .enable_drafter = stream_mode == .drafter,
        .drafter_block_size = lm.drafter_block_size,
        .allow_batch_mtp = true,
        .enable_mtp = stream_mode == .mtp,
        .mtp = if (stream_mode == .mtp) lm.mtp else null,
        .mtp_depth = lm.mtp_depth,
        .return_progress = false,
        .deferred_media = deferred,
        .vision_key = prefix_cache.chainKey(prepared.chain),
        .media_chain = prepared.chain,
        .session_tag = @splat(0),
        .ablation = null,
        .cache_key = 0,
        .kv_quant_config = null,
        .top_logprobs = null,
    }) catch |err| return fail(req, err, .{ 0, 0 });
    defer sch.complete(slot);

    var stopped = false;
    var slot_cancelled = false;
    var delivered: u32 = 0;
    while (!stopped) {
        if (req.cancelled.load(.acquire) and !slot.cancelled.load(.acquire)) slot.cancel();
        const nr = slot.waitNextTimeout(cancel_poll_ms) orelse continue;
        switch (nr) {
            .token => |t| {
                stopped = deliverToken(req, slot, t, &delivered);
            },
            .done => break,
            .cancelled => {
                slot_cancelled = true;
                break;
            },
            .err => {
                const bill = slot.memory_context_refusal;
                if (slot.cancelled.load(.acquire)) sch.quiesce(slot);
                slot_outcome.settleHeld(sch.metrics, slot);
                return fail(req, slotFailure(slot), if (bill) |b| .{ b.needed, b.available } else .{ 0, 0 });
            },
        }
    }
    if (stopped) slot.cancelOnStop();
    if (slot.cancelled.load(.acquire)) sch.quiesce(slot);
    slot_outcome.settleHeld(sch.metrics, slot);
    const prompt_tokens = slot.prompt_tokens;
    const cached_tokens = slot_outcome.settledCachedTokens(slot);
    const completion_tokens: u32 = if (stopped or slot_cancelled) delivered else slot.completion_tokens;
    const finish_reason: []const u8 = if (slot_cancelled) "cancelled" else slot.finish_reason;
    const prefill_ns = slot.prefill_ns;
    const decode_ns = slot.decode_ns;
    var perf_buf: [160]u8 = undefined;
    const perf = formatPerfBracket(&perf_buf, prompt_tokens, cached_tokens, completion_tokens, prefill_ns, decode_ns);
    log.info("  <- {d}+{d} tokens to the host [{s}] [{s}] req={d}\n", .{ prompt_tokens, completion_tokens, perf, finish_reason, request_id });
    if (!req.prefilled.load(.monotonic) and !slot_cancelled) stopped = prefilled(req, slot, req.prompt.len);
    const stats: abi.Stats = .{
        .rounds = slot.spec_totals.rounds,
        .drafted = slot.spec_totals.drafted,
        .accepted = slot.spec_totals.accepted,
        .prefill_ns = prefill_ns,
        .decode_ns = decode_ns,
        .spec_mode = .of(@tagName(slot.spec_mode)),
    };
    _ = req.emit(.{
        .kind = .finished,
        .reason = if (stopped) .stop else reasonOf(slot_cancelled, finish_reason),
        .stats = &stats,
        .finish_details = .of(slot.finish_details orelse ""),
    });
}

fn slotFailure(slot: *scheduler_mod.Slot) anyerror {
    server_state.slotRefusals().memory_context = slot.memory_context_refusal;
    server_state.slotRefusals().media = slot.media_refusal;
    server_state.slotRefusals().forward = slot.forward_refusal;
    if (slot.shutdown_cancelled.load(.acquire)) return error.ServerShutdown;
    if (slot.errorNameIs("MediaRefused")) return error.MediaRefused;
    if (slot.errorNameIs("PrefillDoesNotFit")) return error.PrefillDoesNotFit;
    if (slot.errorNameIs("TransientCapExceeded")) return error.TransientCapExceeded;
    if (slot.errorNameIs("PrefillChunkDoesNotFit")) return error.PrefillChunkDoesNotFit;
    if (slot.errorIsMemory()) return error.GenerationOutOfMemory;
    return error.GenerationFailed;
}

fn tokensPerSec(tokens: u32, ns: u64) f64 {
    if (ns == 0) return 0.0;
    return @as(f64, @floatFromInt(tokens)) / (@as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(std.time.ns_per_s)));
}

fn formatPerfBracket(buf: []u8, prompt_tokens: u32, cached_tokens: u32, completion_tokens: u32, prefill_ns: u64, decode_ns: u64) []const u8 {
    const p_tps = tokensPerSec(prompt_tokens -| cached_tokens, prefill_ns);
    const d_tps = tokensPerSec(completion_tokens, decode_ns);
    const s = if (cached_tokens > 0)
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s ({d} cached / {d} total), decode: {d:.1} tok/s", .{ p_tps, cached_tokens, prompt_tokens, d_tps })
    else
        std.fmt.bufPrint(buf, "prefill: {d:.1} tok/s, decode: {d:.1} tok/s", .{ p_tps, d_tps });
    return s catch buf[0..0];
}

fn deliverToken(req: *Req, slot: *const scheduler_mod.Slot, t: u32, delivered: *u32) bool {
    var stopped = false;
    if (!req.prefilled.load(.monotonic)) stopped = prefilled(req, slot, req.prompt.len);
    if (!stopped) {
        delivered.* += 1;
        stopped = req.emit(.{ .kind = .tokens, .tokens = .of(&.{t}) }) == .stop;
    }
    return stopped;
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
    try testing.expect(table.media_rows != null);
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
    const hy4_stq: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .pair1 };
    const hy4_bf16: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused };
    for ([_]*const model.ModelConfig{ &hy4_stq, &hy4_bf16 }) |c| {
        try testing.expectEqual(registry.ofModelType("hy_v4_flash") != null, refusalOf(c) == null);
    }
    const hy4_affine: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .bf16_fused, .quant_bits = 4 };
    try testing.expect(refusalOf(&hy4_affine) != null);
    const hy4_exl3: model.ModelConfig = .{ .model_type = "hy_v4_flash", .expert_layout = .trellis_k4, .expert_quant_codebook = .mcg };
    try testing.expect(refusalOf(&hy4_exl3) != null);
    const affine: model.ModelConfig = .{ .model_type = "qwen4_moe", .quant_bits = 8 };
    try testing.expect(refusalOf(&affine) != null);
    for ([_][]const u8{ "llama", "not_a_served_arch" }) |t| {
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

test "engine dylib: probe end-to-end admits supported guest packs and refuses unsupported formats cleanly" {
    const arch_config = @import("arch/config.zig");
    const raw = arch_config.fixtureConfig("hy4flash") orelse return;
    const a = testing.allocator;
    const test_io = testing.io;
    const cases = [_]struct { prefix: []const u8, index: ?[]const u8, want: bool }{
        // Valid Hy4.1 BF16 config-only dir
        .{ .prefix = "", .index = null, .want = true },
        // Valid Hy4.1 STQ config-only dir (pair1 + spec1)
        .{ .prefix = "\"expert_quant\":{\"tile_order\":\"pair_major\",\"format\":\"stq\",\"k\":2.5,\"codebook\":\"pair1\",\"window\":\"16+18\",\"codebook_table\":\"pair1-w16-v1\",\"codebook_digest\":\"c089b4eb\"},\"trunk_quant\":{\"format\":\"stq\",\"k\":6,\"codebook\":\"spec1\",\"window\":15,\"codebook_table\":\"spec1-w15\",\"codebook_digest\":\"37f72431\"},", .index = null, .want = true },
        // MLX affine 4-bit
        .{ .prefix = "\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"},", .index = null, .want = false },
        // MXFP4/MXFP8 mode without bits
        .{ .prefix = "\"quantization\":{\"mode\":\"mxfp4\"},", .index = null, .want = false },
        .{ .prefix = "\"quantization\":{\"mode\":\"mxfp8\"},", .index = null, .want = false },
        // HF quantization_config without quantization
        .{ .prefix = "\"quantization_config\":{\"quant_method\":\"fp8\"},", .index = null, .want = false },
        // EXL3 mcg expert_quant
        .{ .prefix = "\"expert_quant\":{\"format\":\"exl3\",\"k\":4,\"codebook\":\"mcg\",\"window\":15},", .index = null, .want = false },
        // Sharded unsupported bf16_individual index
        .{ .prefix = "", .index = "{\"weight_map\":{\"model.layers.1.mlp.experts.0.gate_proj.weight\":\"model.safetensors\"}}", .want = false },
    };
    for (cases) |tc| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const cfg_json = try std.mem.concat(a, u8, &.{ "{", tc.prefix, raw[1..] });
        defer a.free(cfg_json);
        try tmp.dir.writeFile(test_io, .{ .sub_path = "config.json", .data = cfg_json });
        if (tc.index) |idx| try tmp.dir.writeFile(test_io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(test_io, &pbuf)];
        var v: abi.Verdict = .{};
        try testing.expectEqual(tc.want, probe(.of(dir), .{}, &v));
        if (!tc.want) {
            try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
            try testing.expect(v.why.len > 0);
        }
    }
    // Legacy Hy4 v4.0 (missing DFly2.1 / Hy4.1 contract) is refused cleanly at probe().
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(test_io, .{
            .sub_path = "config.json",
            .data = "{\"model_type\":\"hy_v4_flash\",\"vocab_size\":120000,\"hidden_size\":3072,\"num_hidden_layers\":32,\"rms_norm_eps\":1e-5,\"max_position_embeddings\":32768,\"bos_token_id\":0,\"eos_token_id\":1,\"pad_token_id\":2,\"hidden_act\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false}",
        });
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = pbuf[0..try tmp.dir.realPath(test_io, &pbuf)];
        var v: abi.Verdict = .{};
        try testing.expect(!probe(.of(dir), .{}, &v));
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expectEqualStrings("UnsupportedHy4Config", v.why.slice());
    }
}

test "engine dylib: the serve's command line names the host's pack, context, and max_concurrent, and refuses a relative pack" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var o: abi.Open = .{ .model_dir = .of("/packs/q"), .model_type = .{}, .config_json = .{}, .context = 4096, .max_concurrent = 4, .memory_budget = 0, .settings_json = .{}, .options_json = .{}, .host = undefined };
    const args = try serveArgs(arena.allocator(), &o);
    try testing.expectEqualStrings("/packs/q", args[3]);
    try testing.expectEqualStrings("--vision-dynamic", args[4]);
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

test "engine dylib: logprobs are refused by name, and an image only on a pack with no tower" {
    const prompt = [_]u32{1};
    const image = [_]abi.Media{.{ .kind = .image, .at = 0, .width = 1, .height = 1, .data = .of(&.{ 0, 0, 0 }), .hash = 0 }};
    const with_image = abi.needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .media = .of(&image) });
    for ([_]bool{ false, true }) |tower| {
        const c = capsFor(tower);
        try testing.expect(abi.refusal(c, abi.needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .sampling = .{ .repeat_penalty = 1.1 } })) == null);
        try testing.expectEqualStrings("Caps.logprobs is not declared by this engine for this model", abi.refusal(c, abi.needs(&.{ .prompt = .of(&prompt), .max_tokens = 1, .logprobs = 1 })).?.why.slice());
        try testing.expectEqual(tower, abi.refusal(c, with_image) == null);
    }
}

/// Every built arch's committed config that has an image tower.
fn towerConfigs(a: std.mem.Allocator, out: *std.ArrayList(model.ModelConfig)) !void {
    const arch_config = @import("arch/config.zig");
    inline for (registry.registered_names) |name| {
        const raw: ?[]const u8 = if (comptime std.mem.eql(u8, name, "qwen4")) @embedFile("fixtures/model-configs/qwen4_exp.json") else arch_config.fixtureConfig(name);
        if (raw) |json| {
            const cfg = try model_parse.parseConfigFromJson(a, json);
            if (arch_media.claimed(&cfg) and cfg.image_token_id != 0) try out.append(a, cfg);
        }
    }
}

test "engine dylib: every arch's image takes the rows the host is told, laid out as the arch's own request path does" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var configs: std.ArrayList(model.ModelConfig) = .empty;
    try towerConfigs(arena.allocator(), &configs);
    for (configs.items) |*cfg| {
        const target: media.MediaTarget = .{ .config = cfg, .has_vision_encoder = true };
        const token = cfg.image_token_id;
        const sizes = [_][2]u32{ .{ 640, 480 }, .{ 96, 300 } };
        var rows: [sizes.len]u32 = undefined;
        for (sizes, &rows) |s, *n| n.* = placedLen(target, s[0], s[1]);
        try testing.expect(rows[0] > 0 and rows[1] > 0);

        // What a host sends: every placeholder replaced by its run, two of them touching.
        var laid: std.ArrayList(u32) = .empty;
        const a = arena.allocator();
        try laid.appendSlice(a, &.{ 1, 2 });
        try laid.appendNTimes(a, token, rows[0] + rows[1]);
        try laid.append(a, 3);
        const runs = [_]Run{ .{ .at = 2, .len = rows[0] }, .{ .at = 2 + rows[0], .len = rows[1] } };
        const rendered = try collapse(laid.items, &runs, token);
        defer gpa.free(rendered);
        try testing.expectEqualSlices(u32, &.{ 1, 2, token, token, 3 }, rendered);

        const images = [_]chat.ImageData{ planned(cfg, sizes[0][0], sizes[0][1], "").?, planned(cfg, sizes[1][0], sizes[1][1], "").? };
        const messages = [_]chat.Message{.{ .role = "user", .content = "", .images = &images }};
        const flat = try media.flattenMedia(a, &messages);
        const placed = (try media.placeRequestMedia(a, target, &messages, flat, rendered)).placed;
        try testing.expectEqual(laid.items.len, placed.ids.len);
        try testing.expectEqual(@as(usize, 2), placed.items.len);

        try testing.expectEqual(@as(u32, 0), placedLen(.{ .config = cfg }, 640, 480));
        try testing.expectEqual(@as(u32, 0), placedLen(target, 0, 480));
        try testing.expectEqual(@as(u32, 0), placedLen(target, media.MAX_IMAGE_EDGE + 1, 480));
    }
}

test "engine dylib: a host whose image runs are not where it says is refused, not read past the prompt" {
    const prompt = [_]u32{ 1, 9, 9, 9, 2 };
    const bad = [_][]const Run{
        &.{.{ .at = 1, .len = 4 }},
        &.{.{ .at = 0, .len = 3 }},
        &.{.{ .at = 3, .len = 9 }},
        &.{.{ .at = std.math.maxInt(u32), .len = 2 }},
        &.{.{ .at = 1, .len = 0 }},
        &.{ .{ .at = 1, .len = 2 }, .{ .at = 2, .len = 2 } },
    };
    for (bad) |runs| try expectError(error.MediaPlaceholderMismatch, collapse(&prompt, runs, 9));
}

test "engine dylib: a request keeps its own copy of the host's pixels, and refuses a buffer of another size" {
    const prompt = [_]u32{ 1, 9 };
    var pixels = [_]u8{ 1, 2, 3, 4, 5, 6 };
    var image = [_]abi.Media{.{ .kind = .image, .at = 1, .width = 2, .height = 1, .data = .of(&pixels), .hash = 0 }};
    const r: abi.Request = .{ .prompt = .of(&prompt), .max_tokens = 1, .media = .of(&image) };
    const req = try newReq(1, &r, undefined);
    defer req.deinit();
    const kept = try testing.allocator.dupe(u8, req.images[0].bmp);
    defer testing.allocator.free(kept);
    @memset(&pixels, 0);
    try testing.expectEqualSlices(u8, kept, req.images[0].bmp);
    for ([_][2]u32{ .{ 1, 1 }, .{ 2, 2 }, .{ 0, 1 }, .{ std.math.maxInt(u32), std.math.maxInt(u32) } }) |wh| {
        image[0].width = wh[0];
        image[0].height = wh[1];
        try expectError(error.MediaPixelsMismatch, newReq(1, &r, undefined));
    }
    // Non-image kinds and null-pointer/nonzero-len pixel spans are refused defensively.
    image[0] = .{ .kind = .video_frame, .at = 1, .width = 2, .height = 1, .data = .of(&pixels), .hash = 0 };
    try expectError(error.MediaPixelsMismatch, newReq(1, &r, undefined));
    image[0] = .{ .kind = .image, .at = 1, .width = 2, .height = 1, .data = .{ .ptr = null, .len = 6 }, .hash = 0 };
    try expectError(error.MediaPixelsMismatch, newReq(1, &r, undefined));
}

test "engine dylib: submit rejects null-ptr/nonzero-len spans, excessive image counts, and text-only mediaRows" {
    var st: State = .{ .arena = .init(testing.allocator), .caps = capsFor(true) };
    defer st.arena.deinit();
    const prompt = [_]u32{ 1, 2 };
    const dummy_sink: abi.Sink = .{ .ctx = &st, .event = &struct {
        fn ev(_: *anyopaque, _: u64, _: *const abi.Event) callconv(.c) abi.Action {
            return .go;
        }
    }.ev };

    // Null pointer with non-zero length must be refused instead of silently treated as empty.
    const bad_spans = [_]abi.Request{
        .{ .prompt = .{ .ptr = null, .len = 1 }, .max_tokens = 1 },
        .{ .prompt = .of(&prompt), .max_tokens = 1, .media = .{ .ptr = null, .len = 1 } },
        .{ .prompt = .of(&prompt), .max_tokens = 1, .eos = .{ .ptr = null, .len = 1 } },
    };
    for (bad_spans) |req| {
        const v = submit(&st, 1, &req, dummy_sink);
        try testing.expectEqual(abi.Verdict.Code.unsupported, v.code);
        try testing.expectEqualStrings("InvalidSpan", v.why.slice());
    }

    // More than MAX_REQUEST_IMAGES is refused as too_large before allocating BMP buffers.
    const px = [_]u8{ 0, 0, 0 };
    const many = try testing.allocator.alloc(abi.Media, chat.MAX_REQUEST_IMAGES + 1);
    defer testing.allocator.free(many);
    @memset(many, .{ .kind = .image, .at = 0, .width = 1, .height = 1, .data = .of(&px), .hash = 0 });
    const over_req: abi.Request = .{ .prompt = .of(&prompt), .max_tokens = 1, .media = .of(many) };
    const over_v = submit(&st, 1, &over_req, dummy_sink);
    try testing.expectEqual(abi.Verdict.Code.too_large, over_v.code);
    try testing.expectEqualStrings("TooManyImages", over_v.why.slice());

    // mediaRows short-circuits to 0 when the open engine has no image tower or for non-image media.
    var text_only: State = .{ .arena = .init(testing.allocator), .caps = capsFor(false) };
    defer text_only.arena.deinit();
    const img_m: abi.Media = .{ .kind = .image, .at = 0, .width = 64, .height = 64, .data = .{}, .hash = 0 };
    const vid_m: abi.Media = .{ .kind = .video_frame, .at = 0, .width = 64, .height = 64, .data = .{}, .hash = 0 };
    try testing.expectEqual(@as(u32, 0), mediaRows(&text_only, &img_m));
    try testing.expectEqual(@as(u32, 0), mediaRows(&st, &vid_m));

    // resetLaunchGlobals clears --vision-dynamic flag left by serveArgs.
    const saved_vd = model_settings.shared().vision_dynamic_flag;
    defer model_settings.shared().vision_dynamic_flag = saved_vd;
    model_settings.shared().vision_dynamic_flag = true;
    resetLaunchGlobals();
    try testing.expectEqual(@as(?bool, null), model_settings.shared().vision_dynamic_flag);
}

test "engine dylib: prepareMedia keys same-size different-pixel images distinctly and unwinds cleanly on refusal" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    var configs: std.ArrayList(model.ModelConfig) = .empty;
    try towerConfigs(arena.allocator(), &configs);
    try testing.expect(configs.items.len > 0);

    const w: u32 = 32;
    const h: u32 = 32;
    const red = try arena.allocator().alloc(u8, w * h * 3);
    const blue = try arena.allocator().alloc(u8, w * h * 3);
    for (0..w * h) |p| {
        red[p * 3 ..][0..3].* = .{ 255, 0, 0 };
        blue[p * 3 ..][0..3].* = .{ 0, 0, 255 };
    }

    for (configs.items) |*cfg| {
        const target: media.MediaTarget = .{ .config = cfg, .has_vision_encoder = true };
        const token = cfg.image_token_id;
        const rows = placedLen(target, w, h);
        try testing.expect(rows > 0);

        var prompt_buf: std.ArrayList(u32) = .empty;
        try prompt_buf.append(arena.allocator(), 1);
        try prompt_buf.appendNTimes(arena.allocator(), token, rows);
        try prompt_buf.append(arena.allocator(), 2);

        const mkReq = struct {
            fn make(prompt: []const u32, px: []const u8) !*Req {
                const imgs = [_]abi.Media{.{ .kind = .image, .at = 1, .width = w, .height = h, .data = .of(px), .hash = 0 }};
                const r: abi.Request = .{ .prompt = .of(prompt), .max_tokens = 1, .media = .of(&imgs) };
                return try newReq(1, &r, undefined);
            }
        }.make;

        // Same-size different pixels -> distinct prefix-cache chain keys; identical pixels -> matching key.
        const req_red1 = try mkReq(prompt_buf.items, red);
        defer req_red1.deinit();
        var prep_red1 = try prepareMedia(req_red1, target, 4096);
        defer prep_red1.deinit(gpa);

        const req_red2 = try mkReq(prompt_buf.items, red);
        defer req_red2.deinit();
        var prep_red2 = try prepareMedia(req_red2, target, 4096);
        defer prep_red2.deinit(gpa);

        const req_blue = try mkReq(prompt_buf.items, blue);
        defer req_blue.deinit();
        var prep_blue = try prepareMedia(req_blue, target, 4096);
        defer prep_blue.deinit(gpa);

        try testing.expectEqual(prompt_buf.items.len, req_red1.prompt.len);
        try testing.expectEqual(prefix_cache.chainKey(prep_red1.chain), prefix_cache.chainKey(prep_red2.chain));
        try testing.expect(prefix_cache.chainKey(prep_red1.chain) != prefix_cache.chainKey(prep_blue.chain));

        // Text-only target (placedLen == 0) returns MediaRefused, not MediaPlaceholderMismatch.
        const req_no_tower = try mkReq(prompt_buf.items, red);
        defer req_no_tower.deinit();
        try expectError(error.MediaRefused, prepareMedia(req_no_tower, .{ .config = cfg, .has_vision_encoder = false }, 4096));
    }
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

test "engine dylib: stopping on prefilled reports zero delivered tokens" {
    const Capture = struct {
        prefill_action: abi.Action = .stop,
        token_action: abi.Action = .go,
        tokens_emitted: u32 = 0,
        fn onEvent(ctx: *anyopaque, _: u64, ev: *const abi.Event) callconv(.c) abi.Action {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            switch (ev.kind) {
                .prefilled => return self.prefill_action,
                .tokens => {
                    self.tokens_emitted += 1;
                    return self.token_action;
                },
                else => return .go,
            }
        }
    };
    var prompt = [_]u32{ 1, 2, 3 };
    var cap: Capture = .{ .prefill_action = .stop };
    var req: Req = .{
        .id = 8,
        .sink = .{ .ctx = &cap, .event = &Capture.onEvent },
        .prompt = &prompt,
        .eos = &.{},
        .max_tokens = 4,
        .sampling = .{},
        .no_drafts = false,
    };
    var slot = scheduler_mod.Slot.initForTest(std.testing.io, testing.allocator, @import("scheduler/test_harness.zig").testSlotModel());
    slot.prompt_tokens = 3;
    var delivered: u32 = 0;
    try testing.expect(deliverToken(&req, &slot, 42, &delivered));
    try testing.expectEqual(@as(u32, 0), cap.tokens_emitted);
    try testing.expectEqual(@as(u32, 0), delivered);

    // When prefilled continues and the token sink stops after receiving the token, delivered == 1.
    var cap2: Capture = .{ .prefill_action = .go, .token_action = .stop };
    var req2: Req = .{
        .id = 9,
        .sink = .{ .ctx = &cap2, .event = &Capture.onEvent },
        .prompt = &prompt,
        .eos = &.{},
        .max_tokens = 4,
        .sampling = .{},
        .no_drafts = false,
    };
    var delivered2: u32 = 0;
    try testing.expect(deliverToken(&req2, &slot, 42, &delivered2));
    try testing.expectEqual(@as(u32, 1), cap2.tokens_emitted);
    try testing.expectEqual(@as(u32, 1), delivered2);
}
