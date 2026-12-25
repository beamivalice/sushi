// Unit tests extracted from src/mcp/worker_pool.zig.
const std = @import("std");
const mcp_http = @import("http_client.zig");
const mcp_board = @import("board.zig");
const external_workers = @import("external_workers.zig");
const native_worker = @import("native_worker.zig");
const worker_log = @import("worker_log.zig");
const sut = @import("worker_pool.zig");
const expectError = @import("../test_expect.zig").expectError;
const WorkerPool = sut.WorkerPool;
const isValidWorkerName = sut.isValidWorkerName;
const parseDefaultModel = sut.parseDefaultModel;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;
const posix = std.posix;

const MockSushiServer = struct {
    lfd: posix.socket_t,
    port: u16,
    stop: std.atomic.Value(bool) = .init(false),
    pause_on_marker: ?[]const u8 = null,
    usage_chunk: ?[]const u8 = null,
    paused: std.atomic.Value(bool) = .init(false),
    release_pause: std.atomic.Value(bool) = .init(false),
    hold_models: std.atomic.Value(bool) = .init(false),
    models_requests: std.atomic.Value(usize) = .init(0),
    chat_requests: std.atomic.Value(usize) = .init(0),
    thread: ?std.Thread = null,

    fn start(self: *MockSushiServer) !void {
        const raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (raw < 0) return error.SocketFailed;
        const lfd: posix.socket_t = @intCast(raw);
        errdefer _ = std.c.close(lfd);
        _ = std.c.fcntl(lfd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const one: c_int = 1;
        _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
        var addr: posix.sockaddr.in = .{
            .family = posix.AF.INET,
            .port = 0,
            .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
        };
        if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
        if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;
        var bound: posix.sockaddr.in = undefined;
        var blen: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (std.c.getsockname(lfd, @ptrCast(&bound), &blen) != 0) return error.BindFailed;
        self.lfd = lfd;
        self.port = std.mem.bigToNative(u16, bound.port);
        self.thread = try std.Thread.spawn(.{}, run, .{self});
    }

    fn shutdown(self: *MockSushiServer) void {
        self.hold_models.store(false, .release);
        self.release_pause.store(true, .release);
        self.stop.store(true, .release);
        _ = std.c.shutdown(self.lfd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = std.mem.nativeToBig(u16, self.port),
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        }
        _ = std.c.close(self.lfd);
    }

    fn sendChunk(cfd: posix.socket_t, data: []const u8) bool {
        var hbuf: [64]u8 = undefined;
        const hdr = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return false;
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return false;
        if (data.len > 0 and std.c.write(cfd, data.ptr, data.len) <= 0) return false;
        if (std.c.write(cfd, "\r\n", 2) <= 0) return false;
        return true;
    }

    fn handleClient(self: *MockSushiServer, cfd: posix.socket_t) void {
        defer _ = std.c.close(cfd);
        const one: c_int = 1;
        _ = std.c.setsockopt(cfd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, @ptrCast(&one), @sizeOf(c_int));

        var req_buf: [65536]u8 = undefined;
        var total: usize = 0;
        while (total < req_buf.len) {
            const n = std.c.read(cfd, req_buf[total..].ptr, req_buf.len - total);
            if (n <= 0) break;
            total += @intCast(n);
            if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |sep| {
                var cl: usize = 0;
                if (std.ascii.findIgnoreCase(req_buf[0..sep], "content-length:")) |ci| {
                    const rest = req_buf[ci + "content-length:".len .. sep];
                    const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                    cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
                }
                if (total >= sep + 4 + cl) break;
            }
        }
        const req = req_buf[0..total];
        if (std.mem.startsWith(u8, req, "GET /v1/models ")) {
            _ = self.models_requests.fetchAdd(1, .acq_rel);
            while (self.hold_models.load(.acquire) and !self.stop.load(.acquire)) {
                var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                _ = std.c.poll(&pfd, 1, 2);
            }
            const body = "{\"data\":[{\"id\":\"cold-model\",\"loaded\":false},{\"id\":\"sushi-loaded-model\",\"loaded\":true}]}";
            var hbuf: [256]u8 = undefined;
            const h = std.fmt.bufPrint(&hbuf, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n", .{body.len}) catch return;
            _ = std.c.write(cfd, h.ptr, h.len);
            _ = std.c.write(cfd, body.ptr, body.len);
            return;
        }
        if (!std.mem.startsWith(u8, req, "POST /v1/chat/completions ")) return;
        _ = self.chat_requests.fetchAdd(1, .acq_rel);

        const sep = std.mem.indexOf(u8, req, "\r\n\r\n") orelse return;
        const body = req[sep + 4 ..];

        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        if (std.c.write(cfd, hdr.ptr, hdr.len) <= 0) return;

        // Determine reply based on last user message content.
        if (self.pause_on_marker) |marker| {
            if (std.mem.indexOf(u8, body, marker) != null and std.mem.indexOf(u8, body, "INTERRUPT_TARGET") == null) {
                if (!sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think...\",\"content\":\"turn-2-live\"}}]}\n\n")) return;
                self.paused.store(true, .release);
                while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                    var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                    const prc = std.c.poll(&pfd, 1, 10);
                    if (prc > 0 and (pfd[0].revents & (posix.POLL.HUP | posix.POLL.ERR | posix.POLL.IN)) != 0) {
                        var peek: [1]u8 = undefined;
                        if (std.c.recv(cfd, &peek, 1, posix.MSG.PEEK | posix.MSG.DONTWAIT) == 0) return;
                    }
                }
                _ = sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"-done\"}}]}\n\n");
                if (self.usage_chunk) |uc| _ = sendChunk(cfd, uc);
                _ = sendChunk(cfd, "data: [DONE]\n\n");
                _ = sendChunk(cfd, "");
                return;
            }
        }

        const reply = if (std.mem.indexOf(u8, body, "INTERRUPT_TARGET") != null)
            "interrupted-ok"
        else if (std.mem.indexOf(u8, body, "BOARD_PING") != null)
            "board-pong"
        else
            "turn-1-done";

        var chunk_buf: [256]u8 = undefined;
        const delta = std.fmt.bufPrint(&chunk_buf, "data: {{\"choices\":[{{\"delta\":{{\"content\":\"{s}\"}}}}]}}\n\n", .{reply}) catch return;
        _ = sendChunk(cfd, delta);
        if (self.usage_chunk) |uc| _ = sendChunk(cfd, uc);
        _ = sendChunk(cfd, "data: [DONE]\n\n");
        _ = sendChunk(cfd, "");
    }

    fn run(self: *MockSushiServer) void {
        while (!self.stop.load(.acquire)) {
            const cfd_raw = std.c.accept(self.lfd, null, null);
            if (cfd_raw < 0) break;
            if (self.stop.load(.acquire)) {
                _ = std.c.close(cfd_raw);
                break;
            }
            const t = std.Thread.spawn(.{}, handleClient, .{ self, @as(posix.socket_t, @intCast(cfd_raw)) }) catch {
                _ = std.c.close(cfd_raw);
                continue;
            };
            t.detach();
        }
    }
};

test "worker_pool: name validation delegates to board.isValidSender and parseDefaultModel prefers loaded" {
    const a = testing.allocator;

    try testing.expect(isValidWorkerName("alpha"));
    try testing.expect(isValidWorkerName("w1-test_9"));
    try testing.expect(!isValidWorkerName("all"));
    try testing.expect(!isValidWorkerName("only-actives"));
    try testing.expect(!isValidWorkerName("only-idlers"));
    try testing.expect(!isValidWorkerName(""));
    try testing.expect(!isValidWorkerName("Upper"));
    try testing.expect(!isValidWorkerName("-bad"));
    try testing.expect(!isValidWorkerName("bad name"));

    const m1 = parseDefaultModel(a, "{\"data\":[{\"id\":\"cold\",\"loaded\":false},{\"id\":\"hot\",\"loaded\":true}]}").?;
    defer a.free(m1);
    try testing.expectEqualStrings("hot", m1);

    const m2 = parseDefaultModel(a, "{\"data\":[{\"id\":\"first\",\"loaded\":false},{\"id\":\"second\"}]}").?;
    defer a.free(m2);
    try testing.expectEqualStrings("first", m2);

    try testing.expect(parseDefaultModel(a, "{\"data\":[]}") == null);
    try testing.expect(parseDefaultModel(a, "not json") == null);
}

test "worker_pool: spawn, streaming_text separation, queued counters, interrupt steer, and cancel wake" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var log_tmp = testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
        .usage_chunk = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":80}}}\n\n",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    // Security & input validation guards.
    try expectError(error.EmptyPrompt, pool.spawn(.{ .prompt = "" }, null));
    try expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "all" }, null));
    try expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "BadName" }, null));
    try expectError(error.CwdOutsideWorkspace, pool.spawn(.{ .prompt = "hi", .cwd = "../../etc" }, null));

    // 1. Spawn without `model` -> discovers loaded model; JSON omits `pid` noise.
    const sp = try pool.spawn(.{ .prompt = "hello", .name = "bee" }, null);
    defer a.free(sp);
    var sp_p = try std.json.parseFromSlice(std.json.Value, a, sp, .{});
    defer sp_p.deinit();
    try testing.expectEqualStrings("sushi", sp_p.value.object.get("flavor").?.string);
    try testing.expectEqualStrings("sushi-loaded-model", sp_p.value.object.get("model").?.string);
    try testing.expectEqualStrings("bee", sp_p.value.object.get("name").?.string);
    try testing.expect(sp_p.value.object.get("pid") == null);
    try testing.expect(sp_p.value.object.get("agent") == null);

    // Wait for turn 1 completion.
    const st1 = try pool.status("bee", 3000, 10, null);
    defer a.free(st1);
    var st1_p = try std.json.parseFromSlice(std.json.Value, a, st1, .{});
    defer st1_p.deinit();
    try testing.expectEqualStrings("idle", st1_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("turn-1-done", st1_p.value.object.get("latest_assistant_text").?.string);
    try testing.expectEqualStrings("", st1_p.value.object.get("streaming_text").?.string);
    try testing.expectEqual(@as(i64, 120), st1_p.value.object.get("prompt_tokens").?.integer);
    try testing.expectEqual(@as(i64, 80), st1_p.value.object.get("cached_tokens").?.integer);

    // 2. Turn 2 pauses mid-stream: `streaming_text` surfaces live deltas without hiding turn 1's `latest_assistant_text`.
    const fu = try pool.followUp("bee", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    // Queue a non-interrupting steer + follow-up while running and verify queued counts in list & single status.
    const st_q = try pool.steer("bee", "queued-steer", false);
    defer a.free(st_q);
    const fu_q = try pool.followUp("bee", "queued-fu");
    defer a.free(fu_q);

    // Wait briefly for stream delta to land in telemetry.
    for (0..100) |_| {
        const probe = try pool.status("bee", 0, 10, null);
        defer a.free(probe);
        if (std.mem.indexOf(u8, probe, "\"turn-2-live\"") != null) break;
        std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
    }

    const st2 = try pool.status("bee", 0, 10, null);
    defer a.free(st2);
    var st2_p = try std.json.parseFromSlice(std.json.Value, a, st2, .{});
    defer st2_p.deinit();
    try testing.expectEqualStrings("running", st2_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("turn-2-live", st2_p.value.object.get("streaming_text").?.string);
    try testing.expectEqualStrings("turn-1-done", st2_p.value.object.get("latest_assistant_text").?.string);
    try testing.expectEqual(@as(i64, 1), st2_p.value.object.get("queued_steers").?.integer);
    try testing.expectEqual(@as(i64, 1), st2_p.value.object.get("queued_follow_ups").?.integer);

    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer lp.deinit();
    const w0 = lp.value.object.get("workers").?.array.items[0].object;
    try testing.expectEqual(@as(i64, 1), w0.get("queued_steers").?.integer);
    try testing.expectEqual(@as(i64, 1), w0.get("queued_follow_ups").?.integer);
    try testing.expect(w0.get("pid") == null);
    try testing.expect(std.mem.indexOfScalar(u8, w0.get("log_path").?.string, '/') == null);
    try testing.expect(std.mem.indexOfScalar(u8, st2_p.value.object.get("log_path").?.string, '/') == null);

    // Verify `workerLog` returns live streaming snapshot (`live.assistant_text`, `counts`, `entries`, `log_path`).
    try expectError(error.InvalidCategory, pool.workerLog(a, "bee", "bogus", 0, 50));
    try expectError(error.WorkerNotFound, pool.workerLog(a, "missing", null, 0, 50));
    const log_j = try pool.workerLog(a, "bee", null, 0, 50);
    defer a.free(log_j);
    var log_p = try std.json.parseFromSlice(std.json.Value, a, log_j, .{});
    defer log_p.deinit();
    try testing.expectEqualStrings("running", log_p.value.object.get("state").?.string);
    const live_obj = log_p.value.object.get("live").?.object;
    try testing.expectEqualStrings("turn-2-live", live_obj.get("assistant_text").?.string);
    try testing.expect(std.mem.indexOfScalar(u8, log_p.value.object.get("log_path").?.string, '/') == null);
    try testing.expect(log_p.value.object.get("counts").?.object.get("lifecycle").?.integer >= 1);

    // 3. CancelSlot.bindWake wakes a 30s `status(wait_ms)` promptly at 0% CPU.
    {
        var slot: mcp_http.CancelSlot = .{};
        const Canceller = struct {
            s: *mcp_http.CancelSlot,
            io_: std.Io,
            fn run(c: @This()) void {
                std.Io.sleep(c.io_, .fromMilliseconds(25), .awake) catch {};
                c.s.cancel(c.io_);
            }
        };
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const ct = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .s = &slot, .io_ = io }});
        defer ct.join();
        const cancelled_st = try pool.status("bee", 30_000, 10, &slot);
        defer a.free(cancelled_st);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        try testing.expect(elapsed < 1_000);
    }

    // 4. `steer(..., interrupt=true)` aborts the stalled turn immediately and executes the new steer!
    const t0_int = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    const int_j = try pool.steer("bee", "INTERRUPT_TARGET", true);
    defer a.free(int_j);
    const int_elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_int;
    try testing.expect(int_elapsed < 1_000);
    try testing.expect(std.mem.indexOf(u8, int_j, "\"interrupted\":true") != null);

    const st3 = try pool.status("bee", 3000, 10, null);
    defer a.free(st3);
    var st3_p = try std.json.parseFromSlice(std.json.Value, a, st3, .{});
    defer st3_p.deinit();
    try testing.expectEqualStrings("idle", st3_p.value.object.get("state").?.string);
    try testing.expectEqualStrings("interrupted-ok", st3_p.value.object.get("latest_assistant_text").?.string);
}

test "worker_pool: auto-pruning oldest exited worker at capacity and safe refcounted retention" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    pool.max_workers = 2;
    defer pool.deinit();

    const s1 = try pool.spawn(.{ .prompt = "one", .model = "m", .name = "first" }, null);
    defer a.free(s1);
    const s2 = try pool.spawn(.{ .prompt = "two", .model = "m", .name = "second" }, null);
    defer a.free(s2);

    // Duplicate live name rejected; full live pool returns TooManyWorkers.
    try expectError(error.DuplicateWorkerName, pool.spawn(.{ .prompt = "dup", .model = "m", .name = "first" }, null));
    try expectError(error.TooManyWorkers, pool.spawn(.{ .prompt = "three", .model = "m", .name = "third" }, null));

    // Terminate `first`, hold a retained handle across auto-prune to prove zero UAF.
    const ab1 = try pool.abort("first", true);
    defer a.free(ab1);
    const held_first = pool.findWorker("first") orelse return error.TestUnexpectedResult;
    defer held_first.release();

    // A duplicate-name spawn while at capacity with an exited worker MUST NOT evict `first`!
    try expectError(error.DuplicateWorkerName, pool.spawn(.{ .prompt = "dup", .model = "m", .name = "second" }, null));
    const still_first = try pool.status("first", 0, 10, null);
    defer a.free(still_first);

    // Spawning `third` auto-prunes exited `first` instead of failing with TooManyWorkers!
    const s3 = try pool.spawn(.{ .prompt = "three", .model = "m", .name = "third" }, null);
    defer a.free(s3);

    // `first` was pruned from pool lookups, while `held_first` remains valid until `release()`.
    try expectError(error.WorkerNotFound, pool.status("first", 0, 10, null));
    try testing.expectEqualStrings("first", held_first.name);

    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer lp.deinit();
    try testing.expectEqual(@as(usize, 2), lp.value.object.get("workers").?.array.items.len);
}

test "worker_pool: deliverBoardNotificationWithMode handles wake, none, self-skip, and mention_all" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const s1 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "alpha" }, null);
    defer a.free(s1);
    const s2 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "beta" }, null);
    defer a.free(s2);

    // Wait for both workers to settle to idle.
    const st_a = try pool.status("alpha", 3000, 10, null);
    defer a.free(st_a);
    const st_b = try pool.status("beta", 3000, 10, null);
    defer a.free(st_b);

    // DeliveryMode.none skips all workers.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 1, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.woken);
    try testing.expectEqual(@as(usize, 0), none_res.steered);

    // Self-mention is skipped, while broadcast wakes peer only.
    const bc_res = pool.deliverBoardNotificationWithMode("alpha", 2, 0, "BOARD_PING @all", &.{}, true, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), bc_res.woken);

    const st_b2 = try pool.status("beta", 3000, 10, null);
    defer a.free(st_b2);
    var p_b2 = try std.json.parseFromSlice(std.json.Value, a, st_b2, .{});
    defer p_b2.deinit();
    try testing.expectEqualStrings("board-pong", p_b2.value.object.get("latest_assistant_text").?.string);

    // `findWorker` priority: exited name can be reused; live name beats exited; id always wins.
    const ab_a1 = try pool.abort("alpha", true);
    defer a.free(ab_a1);
    const s_a2 = try pool.spawn(.{ .prompt = "init", .model = "m", .name = "alpha" }, null);
    defer a.free(s_a2);
    var sp_a1 = try std.json.parseFromSlice(std.json.Value, a, s1, .{});
    defer sp_a1.deinit();
    var sp_a2 = try std.json.parseFromSlice(std.json.Value, a, s_a2, .{});
    defer sp_a2.deinit();
    const wid1 = sp_a1.value.object.get("worker_id").?.string;
    const wid2 = sp_a2.value.object.get("worker_id").?.string;

    const by_name_live = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer by_name_live.release();
    try testing.expectEqualStrings(wid2, by_name_live.id);

    const by_old_id = pool.findWorker(wid1) orelse return error.TestUnexpectedResult;
    defer by_old_id.release();
    try testing.expectEqualStrings(wid1, by_old_id.id);

    // The replacement worker clears telemetry when its initial turn finishes.
    const settled = try pool.status(wid2, 3000, 10, null);
    defer a.free(settled);

    // List status surfaces `active_tool` and `last_error` when present.
    {
        by_name_live.tel.mu.lockUncancelable(io);
        by_name_live.tel.setActiveToolLocked("read_file");
        by_name_live.tel.setLastErrorLocked("sample error");
        by_name_live.tel.mu.unlock(io);
    }
    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    try testing.expect(std.mem.indexOf(u8, list_j, "\"active_tool\":\"read_file\"") != null);
    try testing.expect(std.mem.indexOf(u8, list_j, "\"last_error\":\"sample error\"") != null);

    // After 2nd `alpha` exits too, `findWorker("alpha")` picks the latest exited worker (`wid2`).
    const ab_a2 = try pool.abort(wid2, true);
    defer a.free(ab_a2);
    const by_name_exited = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer by_name_exited.release();
    try testing.expectEqualStrings(wid2, by_name_exited.id);
}

test "worker_pool: auto delivery steers running workers without duplicates and stale board items are pruned" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "alpha" }, null);
    defer a.free(sp);
    const st1 = try pool.status("alpha", 3000, 10, null);
    defer a.free(st1);

    // Put the worker back into `.running` and keep it there so `.auto` must steer (not wake).
    const fu = try pool.followUp("alpha", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    const w = pool.findWorker("alpha") orelse return error.TestUnexpectedResult;
    defer w.release();
    const nw = w.native orelse return error.TestUnexpectedResult;

    // `.auto` on a running worker steers (non-interrupting) instead of waking it.
    const auto1 = pool.deliverBoardNotificationWithMode("coordinator", 5, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), auto1.steered);
    try testing.expectEqual(@as(usize, 0), auto1.woken);
    try testing.expectEqual(@as(usize, 0), auto1.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedSteers());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("running", p.value.object.get("state").?.string);
        try testing.expectEqual(@as(i64, 1), p.value.object.get("queued_steers").?.integer);
    }

    // Retried delivery of the SAME board seq must never leave a duplicate notification behind:
    // it reports the existing outcome but the mailbox length stays at 1.
    const auto1_dup = pool.deliverBoardNotificationWithMode("coordinator", 5, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .auto);
    try testing.expectEqual(@as(usize, 1), auto1_dup.steered);
    try testing.expectEqual(@as(usize, 0), auto1_dup.woken);
    try testing.expectEqual(@as(usize, 0), auto1_dup.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    // Simulate the worker having read past seq #5 (`board_read`) -> the stale board steer is pruned.
    nw.last_seen_board_seq = 5;
    try testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 0), nw.queuedSteers());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqual(@as(i64, 0), p.value.object.get("queued_steers").?.integer);
    }

    // A newer board follow_up (#6 > last_seen_board_seq) IS preserved.
    const fu6 = pool.deliverBoardNotificationWithMode("coordinator", 6, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .follow_up);
    try testing.expectEqual(@as(usize, 1), fu6.queued);
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    try testing.expectEqual(@as(usize, 0), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // A direct (non-board) follow_up is NEVER pruned, even with the cursor at the head.
    const direct = try pool.followUp("alpha", "direct-follow-up");
    defer a.free(direct);
    try testing.expectEqual(@as(usize, 2), nw.queuedFollowUps());
    nw.last_seen_board_seq = 6;
    try testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    {
        const st = try pool.status("alpha", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqual(@as(i64, 1), p.value.object.get("queued_follow_ups").?.integer);
    }

    // `.none` never delivers anything.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 7, 0, "BOARD_PING", &.{"alpha"}, false, false, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.steered + none_res.woken + none_res.queued);
}

test "worker_pool: @only-actives/@only-idlers deliveries filter by worker state" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_TURN_2",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp_busy = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "busy" }, null);
    defer a.free(sp_busy);
    const st_busy = try pool.status("busy", 3000, 10, null);
    defer a.free(st_busy);
    const sp_free = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "free" }, null);
    defer a.free(sp_free);
    const st_free = try pool.status("free", 3000, 10, null);
    defer a.free(st_free);
    const sp_gone = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "gone" }, null);
    defer a.free(sp_gone);
    const st_gone = try pool.status("gone", 3000, 10, null);
    defer a.free(st_gone);
    const ab_gone = try pool.abort("gone", true);
    defer a.free(ab_gone);

    // Hold `busy` in `.running` (paused mid-turn); `free` stays `.idle`; `gone` is `.exited`.
    const fu = try pool.followUp("busy", "PAUSE_TURN_2");
    defer a.free(fu);
    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    const w_busy = pool.findWorker("busy") orelse return error.TestUnexpectedResult;
    defer w_busy.release();
    const nw_busy = w_busy.native orelse return error.TestUnexpectedResult;
    const w_free = pool.findWorker("free") orelse return error.TestUnexpectedResult;
    defer w_free.release();
    const nw_free = w_free.native orelse return error.TestUnexpectedResult;

    // `@only-actives` steers the running worker only; idle and exited workers are untouched.
    const act = pool.deliverBoardNotificationWithMode("coordinator", 11, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 1), act.steered);
    try testing.expectEqual(@as(usize, 0), act.woken);
    try testing.expectEqual(@as(usize, 0), act.queued);
    try testing.expectEqual(@as(usize, 0), act.failed);
    try testing.expectEqual(@as(usize, 1), nw_busy.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_free.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_free.queuedFollowUps());
    {
        const st = try pool.status("free", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("idle", p.value.object.get("state").?.string);
    }
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }

    // `@only-idlers` wakes the idle worker only; running and exited workers are untouched.
    const idl = pool.deliverBoardNotificationWithMode("coordinator", 12, 0, "@only-idlers BOARD_PING", &.{}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 0), idl.steered);
    try testing.expectEqual(@as(usize, 1), idl.woken);
    try testing.expectEqual(@as(usize, 0), idl.queued);
    try testing.expectEqual(@as(usize, 0), idl.failed);
    try testing.expectEqual(@as(usize, 1), nw_busy.queuedSteers());
    const st_free2 = try pool.status("free", 3000, 10, null);
    defer a.free(st_free2);
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }

    // Explicit `@name` overrides `@only-idlers`: `busy` is running yet steered by name,
    // while `free` wakes via the group flag and `gone` remains exited.
    const named = pool.deliverBoardNotificationWithMode("coordinator", 13, 0, "@only-idlers @busy BOARD_PING", &.{"busy"}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 1), named.steered);
    try testing.expectEqual(@as(usize, 1), named.woken);
    try testing.expectEqual(@as(usize, 2), nw_busy.queuedSteers());
    const st_free_named = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_named);

    // Explicit `@name` overrides `@only-actives`: `free` is idle yet woken by name,
    // while `busy` is steered via the group flag and `gone` remains exited.
    const named_act = pool.deliverBoardNotificationWithMode("coordinator", 14, 0, "@only-actives @free BOARD_PING", &.{"free"}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 1), named_act.steered);
    try testing.expectEqual(@as(usize, 1), named_act.woken);
    try testing.expectEqual(@as(usize, 0), named_act.queued);
    try testing.expectEqual(@as(usize, 0), named_act.failed);
    try testing.expectEqual(@as(usize, 3), nw_busy.queuedSteers());
    const st_free_act = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_act);

    // Both group flags together reach every live worker (union), still excluding `.exited`.
    const both = pool.deliverBoardNotificationWithMode("coordinator", 15, 0, "@only-actives @only-idlers BOARD_PING", &.{}, false, true, true, .auto);
    try testing.expectEqual(@as(usize, 1), both.steered);
    try testing.expectEqual(@as(usize, 1), both.woken);
    try testing.expectEqual(@as(usize, 4), nw_busy.queuedSteers());
    const st_free3 = try pool.status("free", 3000, 10, null);
    defer a.free(st_free3);

    // The sender never receives its own group broadcast, even as the only active.
    const self_res = pool.deliverBoardNotificationWithMode("busy", 16, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), self_res.steered + self_res.woken + self_res.queued + self_res.failed);
    try testing.expectEqual(@as(usize, 4), nw_busy.queuedSteers());

    // `.none` suppresses group broadcasts too.
    const none_res = pool.deliverBoardNotificationWithMode("coordinator", 17, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .none);
    try testing.expectEqual(@as(usize, 0), none_res.steered + none_res.woken + none_res.queued + none_res.failed);

    // Let `busy` settle to `.idle`: `@only-actives` now matches nobody, while
    // `@only-actives @free` still wakes the explicitly named idle worker `free`.
    srv.release_pause.store(true, .release);
    const st_busy_idle = try pool.status("busy", 3000, 10, null);
    defer a.free(st_busy_idle);
    try testing.expect(std.mem.indexOf(u8, st_busy_idle, "\"state\":\"idle\"") != null);

    const act_none = pool.deliverBoardNotificationWithMode("coordinator", 18, 0, "@only-actives BOARD_PING", &.{}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), act_none.steered + act_none.woken + act_none.queued + act_none.failed);

    const act_named_idle = pool.deliverBoardNotificationWithMode("coordinator", 19, 0, "@only-actives @free BOARD_PING", &.{"free"}, false, true, false, .auto);
    try testing.expectEqual(@as(usize, 0), act_named_idle.steered);
    try testing.expectEqual(@as(usize, 1), act_named_idle.woken);
    try testing.expectEqual(@as(usize, 0), act_named_idle.queued);
    try testing.expectEqual(@as(usize, 0), act_named_idle.failed);
    const st_free_final = try pool.status("free", 3000, 10, null);
    defer a.free(st_free_final);
    {
        const st = try pool.status("busy", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("idle", p.value.object.get("state").?.string);
    }
    {
        const st = try pool.status("gone", 0, 10, null);
        defer a.free(st);
        var p = try std.json.parseFromSlice(std.json.Value, a, st, .{});
        defer p.deinit();
        try testing.expectEqualStrings("exited", p.value.object.get("state").?.string);
    }
}

test "worker_pool: burst_turns/turn_budget/max_turns telemetry and live non-interrupting updateTurnBudget" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
        .pause_on_marker = "PAUSE_BUDGET",
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp = try pool.spawn(.{ .prompt = "PAUSE_BUDGET", .model = "m", .name = "runner", .max_turns = 8 }, null);
    defer a.free(sp);

    for (0..200) |_| {
        if (srv.paused.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try testing.expect(srv.paused.load(.acquire));

    // Bounds & unknown-worker validation.
    try expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{}));
    try expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .delta = 0 }));
    try expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .delta = 513 }));
    try expectError(error.InvalidTurnBudget, pool.updateTurnBudget("runner", .{ .max_turns = 513 }));
    try expectError(error.WorkerNotFound, pool.updateTurnBudget("ghost", .{ .delta = 32 }));

    // Live non-interrupting top-up while running: zero follow-up injected, budget raised 8 -> 40.
    const up1 = try pool.updateTurnBudget("runner", .{ .delta = 32, .resume_if_idle = true });
    defer a.free(up1);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, up1, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("runner", obj.get("name").?.string);
        try testing.expectEqualStrings("running", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 1), obj.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 40), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 40), obj.get("max_turns").?.integer);
        try testing.expect(!obj.get("resumed").?.bool);
    }

    // Both single status and list status serialize `burst_turns`, `turn_budget`, `max_turns`.
    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    {
        var lp = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
        defer lp.deinit();
        const w0 = lp.value.object.get("workers").?.array.items[0].object;
        try testing.expectEqual(@as(i64, 1), w0.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 40), w0.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 40), w0.get("max_turns").?.integer);
        try testing.expectEqual(@as(i64, 0), w0.get("queued_follow_ups").?.integer);
    }

    // Let turn 1 finish cleanly to `.idle`, then top-up with `resume_if_idle = true`.
    srv.release_pause.store(true, .release);
    const st_idle = try pool.status("runner", 3000, 10, null);
    defer a.free(st_idle);
    try testing.expect(std.mem.indexOf(u8, st_idle, "\"state\":\"idle\"") != null);

    const up2 = try pool.updateTurnBudget("runner", .{ .delta = 64, .resume_if_idle = true });
    defer a.free(up2);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, up2, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("running", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 104), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("max_turns").?.integer);
        try testing.expect(obj.get("resumed").?.bool);
    }

    const st_after = try pool.status("runner", 3000, 10, null);
    defer a.free(st_after);
    {
        var p = try std.json.parseFromSlice(std.json.Value, a, st_after, .{});
        defer p.deinit();
        const obj = p.value.object;
        try testing.expectEqualStrings("idle", obj.get("state").?.string);
        try testing.expectEqual(@as(i64, 2), obj.get("turns").?.integer);
        try testing.expectEqual(@as(i64, 1), obj.get("burst_turns").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("turn_budget").?.integer);
        try testing.expectEqual(@as(i64, 104), obj.get("max_turns").?.integer);
    }

    // Terminated worker returns `error.WorkerNotRunning`.
    const ab = try pool.abort("runner", true);
    defer a.free(ab);
    try expectError(error.WorkerNotRunning, pool.updateTurnBudget("runner", .{ .max_turns = 200 }));
}

fn countJsonlFiles(io: std.Io, dir_path: []const u8) !usize {
    // A `testing.tmpDir`'s handle is opened without iterate access, which on Linux
    // is an O_PATH descriptor: getdents on it returns EBADF (macOS tolerates it).
    // Counting therefore opens its own iterate-capable handle over the path.
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var count: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".jsonl")) {
            count += 1;
        }
    }
    return count;
}

test "worker_pool: ST-2 concurrent duplicate-name, at-capacity, and shutdown spawns emit zero stray threads or logs" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{
        .lfd = -1,
        .port = 0,
    };
    try srv.start();
    defer srv.shutdown();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    const SpawnOutcome = enum { pending, ok, duplicate, too_many, shutting_down, other };
    const RaceJob = struct {
        pool: *WorkerPool,
        name: []const u8,
        outcome: SpawnOutcome = .pending,
        ok_name: ?[]const u8 = null,

        fn run(job: *@This()) void {
            const res = job.pool.spawn(.{
                .prompt = "hello",
                .name = job.name,
            }, null) catch |err| {
                job.outcome = switch (err) {
                    error.DuplicateWorkerName => .duplicate,
                    error.TooManyWorkers => .too_many,
                    error.ShuttingDown => .shutting_down,
                    else => .other,
                };
                return;
            };
            job.pool.allocator.free(res);
            job.outcome = .ok;
            job.ok_name = job.name;
        }
    };

    // 1. Concurrent duplicate-name race: 6 callers pass Step 1 together, pause in `/v1/models`,
    //    then storm atomic Step 5 simultaneously -> exactly 1 succeeds, 5 rejected with ZERO stray
    //    `/v1/chat/completions` calls and ZERO stray `.jsonl` logs on disk.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        defer pool.deinit();

        var jobs: [6]RaceJob = undefined;
        var threads: [6]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            j.* = .{ .pool = &pool, .name = "dup-race" };
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        var ok_n: usize = 0;
        var dup_n: usize = 0;
        for (&jobs) |*j| {
            switch (j.outcome) {
                .ok => ok_n += 1,
                .duplicate => dup_n += 1,
                else => return error.TestUnexpectedResult,
            }
        }
        try testing.expectEqual(@as(usize, 1), ok_n);
        try testing.expectEqual(@as(usize, 5), dup_n);

        const st = try pool.status("dup-race", 3000, 10, null);
        defer a.free(st);
        try testing.expect(std.mem.indexOf(u8, st, "\"state\":\"idle\"") != null);
        try testing.expectEqual(@as(usize, 1), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 1), try countJsonlFiles(io, log_dir));
    }

    // 2. Concurrent at-capacity race (`max_workers = 2`): 6 distinct names pass Step 1 together,
    //    then collide in Step 5 -> exactly 2 succeed, 4 return `TooManyWorkers`, ZERO stray threads/logs.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        pool.max_workers = 2;
        defer pool.deinit();

        const names = [_][]const u8{ "cap-0", "cap-1", "cap-2", "cap-3", "cap-4", "cap-5" };
        var jobs: [6]RaceJob = undefined;
        var threads: [6]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            j.* = .{ .pool = &pool, .name = names[i] };
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        var ok_n: usize = 0;
        var cap_n: usize = 0;
        for (&jobs) |*j| {
            switch (j.outcome) {
                .ok => {
                    ok_n += 1;
                    const st = try pool.status(j.ok_name.?, 3000, 10, null);
                    defer a.free(st);
                    try testing.expect(std.mem.indexOf(u8, st, "\"state\":\"idle\"") != null);
                },
                .too_many => cap_n += 1,
                else => return error.TestUnexpectedResult,
            }
        }
        try testing.expectEqual(@as(usize, 2), ok_n);
        try testing.expectEqual(@as(usize, 4), cap_n);
        try testing.expectEqual(@as(usize, 2), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 2), try countJsonlFiles(io, log_dir));
    }

    // 3. Concurrent shutdown race during model discovery -> rejected cleanly with ZERO stray threads/logs.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        srv.models_requests.store(0, .release);
        srv.chat_requests.store(0, .release);
        srv.hold_models.store(true, .release);

        var pool = WorkerPool.init(a, io, url, root_real, null);
        defer pool.deinit();

        var jobs: [2]RaceJob = .{
            .{ .pool = &pool, .name = "sd-0" },
            .{ .pool = &pool, .name = "sd-1" },
        };
        var threads: [2]std.Thread = undefined;
        for (&jobs, 0..) |*j, i| {
            threads[i] = try std.Thread.spawn(.{}, RaceJob.run, .{j});
        }

        for (0..300) |_| {
            if (srv.models_requests.load(.acquire) >= jobs.len) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try testing.expectEqual(jobs.len, srv.models_requests.load(.acquire));
        pool.shutdownAll();
        srv.hold_models.store(false, .release);

        for (&threads) |th| th.join();

        for (&jobs) |*j| {
            try testing.expectEqual(SpawnOutcome.shutting_down, j.outcome);
        }
        try testing.expectEqual(@as(usize, 0), srv.chat_requests.load(.acquire));
        try testing.expectEqual(@as(usize, 0), try countJsonlFiles(io, log_dir));
    }

    // 4. `NativeWorker.launch` after `terminateAndJoin` refuses to launch a thread or create a `.jsonl` log.
    {
        var log_tmp = testing.tmpDir(.{});
        defer log_tmp.cleanup();
        const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(log_dir);
        var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
        defer env_guard.restore();

        var tel: native_worker.Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();
        const nw = try native_worker.NativeWorker.create(a, io, &tel, .{
            .worker_id = "w-race",
            .worker_name = "race-term",
            .cwd = root_real,
            .model = "m",
            .sushi_url = url,
            .initial_prompt = "hi",
        });
        defer nw.deinit();

        nw.terminateAndJoin();
        try expectError(error.ShuttingDown, nw.launch("hi"));
        try testing.expect(nw.thread == null);
        try testing.expect(tel.logPath() == null);
        try testing.expectEqual(@as(usize, 0), try countJsonlFiles(io, log_dir));
    }
}

test "worker_pool: 1.10 namer suggest/reserve, RO enforcement, presets, cwd symlink escape rejection, and enriched status" {
    const a = testing.allocator;
    const io = testing.io;

    var outer = testing.tmpDir(.{});
    defer outer.cleanup();
    try outer.dir.createDir(io, "ws", .default_dir);
    try outer.dir.createDir(io, "ws/sub", .default_dir);
    try outer.dir.createDir(io, "outside", .default_dir);
    const outer_real = try outer.dir.realPathFileAlloc(io, ".", a);
    defer a.free(outer_real);
    const root_real = try std.fs.path.join(a, &.{ outer_real, "ws" });
    defer a.free(root_real);
    const outside_real = try std.fs.path.join(a, &.{ outer_real, "outside" });
    defer a.free(outside_real);
    // Symlink inside workspace pointing outside workspace must be rejected!
    {
        var ws_dir = try std.Io.Dir.openDirAbsolute(io, root_real, .{});
        defer ws_dir.close(io);
        try ws_dir.symLink(io, outside_real, "escape_link", .{ .is_directory = true });
    }

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    // 1. Namer suggestName is non-consuming (rerolls pair, keeps seq=1); spawn with omitted name reserves it!
    const s1 = pool.suggestName();
    const s2 = pool.suggestName();
    try testing.expect(std.mem.endsWith(u8, s1.slice(), "-1"));
    try testing.expect(std.mem.endsWith(u8, s2.slice(), "-1"));
    try testing.expect(!std.mem.eql(u8, s1.slice(), s2.slice()));

    // Reserved names, invalid compact threshold, traversal & symlink escape are rejected WITHOUT burning seq=1!
    try expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "coordinator" }, null));
    try expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .name = "user" }, null));
    try expectError(error.InvalidCompactThreshold, pool.spawn(.{ .prompt = "hi", .compact_threshold_pct = 49 }, null));
    try expectError(error.InvalidCompactThreshold, pool.spawn(.{ .prompt = "hi", .compact_threshold_pct = 99 }, null));
    try expectError(error.CwdOutsideWorkspace, pool.spawn(.{ .prompt = "hi", .cwd = "../outside" }, null));
    try expectError(error.CwdOutsideWorkspace, pool.spawn(.{ .prompt = "hi", .cwd = "escape_link" }, null));
    try expectError(error.CwdOutsideWorkspace, pool.spawn(.{ .prompt = "hi", .cwd = outside_real }, null));
    // Sequence number is still 1!
    try testing.expect(std.mem.endsWith(u8, pool.suggestName().slice(), "-1"));

    // 2. RO worker cannot spawn with worktree=true, and RO preset defaults to read_only + strips edit_file/bash!
    try expectError(error.WorktreeRequiresFullAccess, pool.spawn(.{
        .prompt = "audit",
        .model = "m",
        .access_mode = .read_only,
        .worktree = true,
    }, null));
    try expectError(error.WorktreeRequiresFullAccess, pool.spawn(.{
        .prompt = "audit",
        .model = "m",
        .preset = .reviewer,
        .worktree = true,
    }, null));

    const preview1 = pool.suggestName();
    const sp_ro = try pool.spawn(.{
        .prompt = "review subdir",
        .model = "mock-ro-model",
        .cwd = "sub",
        .preset = .reviewer,
        .tools = "read_file,edit_file,bash,grep",
        .max_context_tokens = 65_536,
        .compact_threshold_pct = 85,
    }, null);
    defer a.free(sp_ro);
    var p_ro = try std.json.parseFromSlice(std.json.Value, a, sp_ro, .{});
    defer p_ro.deinit();
    const ro_name = p_ro.value.object.get("name").?.string;
    try testing.expectEqualStrings(preview1.slice(), ro_name);
    try testing.expectEqualStrings("read_only", p_ro.value.object.get("access_mode").?.string);
    try testing.expectEqualStrings("sub", p_ro.value.object.get("cwd_rel").?.string);
    try testing.expectEqual(@as(i64, 65_536), p_ro.value.object.get("max_context_tokens").?.integer);
    try testing.expectEqual(@as(i64, 85), p_ro.value.object.get("compact_threshold_pct").?.integer);

    // Wait for RO worker to settle and verify server-side RO enforcement at dispatch time!
    const st_ro = try pool.status(ro_name, 3000, 10, null);
    defer a.free(st_ro);
    const w_ro = pool.findWorker(ro_name) orelse return error.TestUnexpectedResult;
    defer w_ro.release();
    const nw_ro = w_ro.native.?;
    try testing.expect(!nw_ro.allow.edit_file);
    try testing.expect(!nw_ro.allow.bash);
    try testing.expect(nw_ro.allow.read_file);
    try testing.expect(nw_ro.allow.grep);
    const blocked_edit = try nw_ro.dispatchTool("edit_file", "{\"path\":\"x.txt\",\"old_string\":\"\",\"new_string\":\"pwn\"}");
    defer a.free(blocked_edit.output);
    try testing.expect(blocked_edit.is_error);
    const blocked_bash = try nw_ro.dispatchTool("bash", "{\"command\":\"echo pwn\"}");
    defer a.free(blocked_bash.output);
    try testing.expect(blocked_bash.is_error);

    // 3. Explicit suggested name consumes & advances monotonic seq to 3!
    const preview2 = pool.suggestName();
    try testing.expect(std.mem.endsWith(u8, preview2.slice(), "-2"));
    const sp_coder = try pool.spawn(.{
        .prompt = "implement feature",
        .name = preview2.slice(),
        .model = "mock-rw-model",
        .preset = .coder,
    }, null);
    defer a.free(sp_coder);
    var p_coder = try std.json.parseFromSlice(std.json.Value, a, sp_coder, .{});
    defer p_coder.deinit();
    try testing.expectEqualStrings("full_access", p_coder.value.object.get("access_mode").?.string);
    try testing.expect(std.mem.endsWith(u8, pool.suggestName().slice(), "-3"));

    // 4. Enriched list status exposes all 1.10 fields per worker.
    const list_j = try pool.status(null, 0, 10, null);
    defer a.free(list_j);
    var parsed_list = try std.json.parseFromSlice(std.json.Value, a, list_j, .{});
    defer parsed_list.deinit();
    const workers = parsed_list.value.object.get("workers").?.array.items;
    try testing.expectEqual(@as(usize, 2), workers.len);
    const w0 = workers[0].object;
    try testing.expectEqualStrings("mock-ro-model", w0.get("model").?.string);
    try testing.expectEqualStrings("read_only", w0.get("access_mode").?.string);
    try testing.expectEqualStrings("sub", w0.get("cwd_rel").?.string);
    try testing.expect(w0.get("worktree_rel").? == .null);
    try testing.expectEqual(@as(i64, 65_536), w0.get("max_context_tokens").?.integer);
    try testing.expect(w0.get("context_tokens") != null);
    try testing.expect(w0.get("prompt_tokens") != null);
    try testing.expect(w0.get("ctx_pct") != null);
    try testing.expectEqual(@as(i64, 85), w0.get("compact_threshold_pct").?.integer);
    try testing.expectEqual(@as(i64, 0), w0.get("compactions").?.integer);
    try testing.expectEqual(false, w0.get("compacting").?.bool);
    try testing.expect(w0.get("last_compact_model").? == .null);
    try testing.expect(w0.get("stall_sec") != null);
}

test "worker_pool: 1.10 git worktree lifecycle (non-git rejection, create + cleanup on delete and errdefer)" {
    const a = testing.allocator;
    const io = testing.io;

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    // 1. Non-git workspace (strictly outside any parent `.git` repo) gracefully rejects `worktree: true`.
    {
        const ts_ns = std.Io.Timestamp.now(io, .real).toNanoseconds();
        const non_git_path = try std.fmt.allocPrint(a, "/tmp/sushi-nongit-test-{d}", .{ts_ns});
        defer a.free(non_git_path);
        var tmp_root = try std.Io.Dir.openDirAbsolute(io, "/tmp", .{});
        defer tmp_root.close(io);
        const leaf = std.fs.path.basename(non_git_path);
        try tmp_root.createDir(io, leaf, .default_dir);
        defer tmp_root.deleteTree(io, leaf) catch {};
        const non_git_real_z = try std.Io.Dir.realPathFileAbsoluteAlloc(io, non_git_path, a);
        defer a.free(non_git_real_z);
        var pool = WorkerPool.init(a, io, url, non_git_real_z, null);
        defer pool.deinit();
        try testing.expect(std.mem.endsWith(u8, pool.suggestName().slice(), "-1"));
        try expectError(error.NotAGitRepository, pool.spawn(.{
            .prompt = "edit",
            .model = "m",
            .access_mode = .full_access,
            .worktree = true,
        }, null));
        // Failed non-git worktree check MUST NOT burn SessionNamer seq 1!
        try testing.expect(std.mem.endsWith(u8, pool.suggestName().slice(), "-1"));
    }

    // 2. Real git repo: creates `<root>/.sushi-worktrees/<name>`, tracks `worktree_rel`, cleans up on delete!
    {
        var repo_tmp = testing.tmpDir(.{});
        defer repo_tmp.cleanup();
        const repo_real = try repo_tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(repo_real);

        // Initialize minimal project-agnostic git repo with 1 commit.
        {
            const cmds = [_][]const []const u8{
                &.{ "git", "-C", repo_real, "init" },
                &.{ "git", "-C", repo_real, "config", "user.email", "test@example.com" },
                &.{ "git", "-C", repo_real, "config", "user.name", "Test User" },
            };
            for (cmds) |argv| {
                const r = try std.process.run(a, io, .{ .argv = argv });
                a.free(r.stdout);
                a.free(r.stderr);
                try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, r.term);
            }
            try repo_tmp.dir.writeFile(io, .{ .sub_path = "README.md", .data = "hello\n" });
            try repo_tmp.dir.createDir(io, "untracked_sub", .default_dir);
            const r_add = try std.process.run(a, io, .{ .argv = &.{ "git", "-C", repo_real, "add", "README.md" } });
            a.free(r_add.stdout);
            a.free(r_add.stderr);
            try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, r_add.term);
            const r_commit = try std.process.run(a, io, .{ .argv = &.{ "git", "-C", repo_real, "commit", "-m", "init" } });
            a.free(r_commit.stdout);
            a.free(r_commit.stderr);
            try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, r_commit.term);
        }

        var pool = WorkerPool.init(a, io, url, repo_real, null);
        defer pool.deinit();

        // Spawn failure when `cwd` is untracked in HEAD must clean up the created worktree via errdefer!
        try expectError(error.CwdNotDirectory, pool.spawn(.{
            .prompt = "edit untracked",
            .name = "wt-fail",
            .model = "m",
            .cwd = "untracked_sub",
            .access_mode = .full_access,
            .worktree = true,
        }, null));
        const failed_wt = try std.fs.path.join(a, &.{ repo_real, ".sushi-worktrees", "wt-fail" });
        defer a.free(failed_wt);
        try expectError(error.FileNotFound, std.Io.Dir.accessAbsolute(io, failed_wt, .{}));

        // Successful full_access worktree spawn.
        const sp = try pool.spawn(.{
            .prompt = "work in isolation",
            .name = "wt-ok",
            .model = "m",
            .access_mode = .full_access,
            .worktree = true,
        }, null);
        defer a.free(sp);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, sp, .{});
        defer parsed.deinit();
        try testing.expectEqualStrings(".sushi-worktrees/wt-ok", parsed.value.object.get("worktree_rel").?.string);

        const ok_wt = try std.fs.path.join(a, &.{ repo_real, ".sushi-worktrees", "wt-ok" });
        defer a.free(ok_wt);
        try std.Io.Dir.accessAbsolute(io, ok_wt, .{});

        // Cannot delete active worker; must abort/terminate first.
        try expectError(error.WorkerStillActive, pool.deleteWorker("wt-ok"));
        const ab = try pool.abort("wt-ok", true);
        defer a.free(ab);

        // Deleting ended worker removes it from pool AND cleans up its git worktree on disk!
        const del = try pool.deleteWorker("wt-ok");
        defer a.free(del);
        try testing.expect(std.mem.indexOf(u8, del, "\"deleted\":1") != null);
        try expectError(error.FileNotFound, std.Io.Dir.accessAbsolute(io, ok_wt, .{}));

        // Auto-prune at `max_workers = 1` cleanly removes the evicted exited worker's git worktree!
        pool.max_workers = 1;
        const sp_evict = try pool.spawn(.{
            .prompt = "evict me",
            .name = "wt-evict",
            .model = "m",
            .access_mode = .full_access,
            .worktree = true,
        }, null);
        defer a.free(sp_evict);
        const evict_wt = try std.fs.path.join(a, &.{ repo_real, ".sushi-worktrees", "wt-evict" });
        defer a.free(evict_wt);
        try std.Io.Dir.accessAbsolute(io, evict_wt, .{});
        const ab_ev = try pool.abort("wt-evict", true);
        defer a.free(ab_ev);

        // Spawning next worker evicts `wt-evict` and cleans up `.sushi-worktrees/wt-evict`!
        const sp_next = try pool.spawn(.{
            .prompt = "replacement",
            .name = "wt-next",
            .model = "m",
            .access_mode = .full_access,
        }, null);
        defer a.free(sp_next);
        try expectError(error.FileNotFound, std.Io.Dir.accessAbsolute(io, evict_wt, .{}));
    }

    // 3. `removeGitWorktree` security hardening: refuses "..", ".", leading "-", symlinked `.sushi-worktrees`,
    //    and symlinked leaf entries without ever deleting external targets or the workspace root!
    {
        var outer = testing.tmpDir(.{});
        defer outer.cleanup();
        try outer.dir.createDir(io, "ws", .default_dir);
        try outer.dir.createDir(io, "ws/.sushi-worktrees", .default_dir);
        try outer.dir.writeFile(io, .{ .sub_path = "ws/keep.txt", .data = "safe\n" });
        try outer.dir.createDir(io, "ext_target", .default_dir);
        try outer.dir.writeFile(io, .{ .sub_path = "ext_target/secret.txt", .data = "do-not-delete\n" });

        const outer_real = try outer.dir.realPathFileAlloc(io, ".", a);
        defer a.free(outer_real);
        const ws_real = try std.fs.path.join(a, &.{ outer_real, "ws" });
        defer a.free(ws_real);
        const ext_real = try std.fs.path.join(a, &.{ outer_real, "ext_target" });
        defer a.free(ext_real);

        // (a) Traversal & invalid leaf names (`..`, `.`, `-flag`) must be ignored; `ws/keep.txt` stays intact.
        for ([_][]const u8{ "..", ".", "-bad", "a/b" }) |bad_leaf| {
            const p = try std.fmt.allocPrint(a, "{s}/.sushi-worktrees/{s}", .{ ws_real, bad_leaf });
            defer a.free(p);
            sut.removeGitWorktree(a, io, ws_real, p);
        }
        try outer.dir.access(io, "ws/keep.txt", .{});

        // (b) Symlinked leaf inside `.sushi-worktrees/` pointing outside: unlinks ONLY the symlink, target stays intact!
        {
            const wt_dir_path = try std.fs.path.join(a, &.{ ws_real, ".sushi-worktrees" });
            defer a.free(wt_dir_path);
            var wt_dir = try std.Io.Dir.openDirAbsolute(io, wt_dir_path, .{});
            defer wt_dir.close(io);
            try wt_dir.symLink(io, ext_real, "sneaky-leaf", .{ .is_directory = true });
        }
        const sneaky_path = try std.fs.path.join(a, &.{ ws_real, ".sushi-worktrees", "sneaky-leaf" });
        defer a.free(sneaky_path);
        sut.removeGitWorktree(a, io, ws_real, sneaky_path);
        // External target MUST remain untouched!
        try outer.dir.access(io, "ext_target/secret.txt", .{});

        // (c) Swapped `.sushi-worktrees` symlink pointing to an external directory: refused completely!
        try outer.dir.createDir(io, "ws2", .default_dir);
        const ws2_real = try std.fs.path.join(a, &.{ outer_real, "ws2" });
        defer a.free(ws2_real);
        try outer.dir.createDir(io, "ext_target/victim", .default_dir);
        try outer.dir.writeFile(io, .{ .sub_path = "ext_target/victim/data.txt", .data = "preserve\n" });
        {
            var ws2_dir = try std.Io.Dir.openDirAbsolute(io, ws2_real, .{});
            defer ws2_dir.close(io);
            try ws2_dir.symLink(io, ext_real, ".sushi-worktrees", .{ .is_directory = true });
        }
        const swapped_path = try std.fs.path.join(a, &.{ ws2_real, ".sushi-worktrees", "victim" });
        defer a.free(swapped_path);
        sut.removeGitWorktree(a, io, ws2_real, swapped_path);
        try outer.dir.access(io, "ext_target/victim/data.txt", .{});
    }
}

test "worker_pool: 1.10 pause/resume, compact + FastModelResolver wiring, abortAll, and deleteWorker active refusal + bulk ended" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    // Wire a FastModelResolver callback and confirm it reaches spawned workers!
    const FastProbe = struct {
        called: std.atomic.Value(usize) = .init(0),
        fn resolve(raw_ctx: *anyopaque, _: []const u8, out_buf: []u8) ?[]const u8 {
            const self: *@This() = @ptrCast(@alignCast(raw_ctx));
            _ = self.called.fetchAdd(1, .acq_rel);
            const id = "fast-mini-4bpw";
            @memcpy(out_buf[0..id.len], id);
            return out_buf[0..id.len];
        }
    };
    var probe = FastProbe{};
    pool.setFastModelResolver(.{ .ctx = &probe, .resolveFn = FastProbe.resolve });

    const s1 = try pool.spawn(.{ .prompt = "task1", .name = "p1", .model = "m" }, null);
    defer a.free(s1);
    const s2 = try pool.spawn(.{ .prompt = "task2", .name = "p2", .model = "m" }, null);
    defer a.free(s2);

    // Wait for both to settle idle.
    const st1 = try pool.status("p1", 3000, 10, null);
    defer a.free(st1);
    const st2 = try pool.status("p2", 3000, 10, null);
    defer a.free(st2);

    // Verify FastModelResolver was wired into NativeWorker.
    {
        const w1 = pool.findWorker("p1") orelse return error.TestUnexpectedResult;
        defer w1.release();
        var buf: [64]u8 = undefined;
        const resolved = w1.native.?.fast_model_resolver.?.resolveFn(w1.native.?.fast_model_resolver.?.ctx, "m", &buf);
        try testing.expectEqualStrings("fast-mini-4bpw", resolved.?);
        try testing.expectEqual(@as(usize, 1), probe.called.load(.acquire));
    }

    // Resume on non-paused worker -> WorkerNotPaused.
    try expectError(error.WorkerNotPaused, pool.resumeWorker("p1"));

    // Pause p1 -> state == "paused"; deleteWorker refuses paused worker!
    const pj = try pool.pauseWorker("p1");
    defer a.free(pj);
    try testing.expect(std.mem.indexOf(u8, pj, "\"paused\":true") != null);
    try testing.expect(std.mem.indexOf(u8, pj, "\"state\":\"paused\"") != null);
    try expectError(error.WorkerStillActive, pool.deleteWorker("p1"));

    // Manual compact queues cleanly on paused/idle worker.
    const cj = try pool.compactWorker("p1");
    defer a.free(cj);
    try testing.expect(std.mem.indexOf(u8, cj, "\"queued\":true") != null);

    // Resume p1 -> state transitions back to running/idle.
    const rj = try pool.resumeWorker("p1");
    defer a.free(rj);
    try testing.expect(std.mem.indexOf(u8, rj, "\"resumed\":true") != null);
    const st1_after = try pool.status("p1", 3000, 10, null);
    defer a.free(st1_after);

    // abortAll terminates both live workers.
    const ab_all = try pool.abortAll();
    defer a.free(ab_all);
    try testing.expect(std.mem.indexOf(u8, ab_all, "\"aborted\":2") != null);

    // Bulk delete `ended` removes both ended workers!
    const del_ended = try pool.deleteWorker("ended");
    defer a.free(del_ended);
    try testing.expect(std.mem.indexOf(u8, del_ended, "\"deleted\":2") != null);
    try testing.expect(std.mem.indexOf(u8, del_ended, "\"remaining\":0") != null);
}

test "worker_pool: V1-09 reserved name 'ended' is rejected by native and external admission" {
    const a = testing.allocator;
    const io = testing.io;

    try testing.expect(!isValidWorkerName("ended"));
    try testing.expect(!isValidWorkerName("ENDED"));
    try testing.expect(!external_workers.isValidWorkerNameExt("ended"));
    try testing.expect(!external_workers.isValidWorkerNameExt("ENDED"));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    try expectError(error.InvalidWorkerName, pool.spawn(.{ .prompt = "hi", .model = "m", .name = "ended" }, null));

    var ext = external_workers.ExternalWorkerRegistry.init(a, io);
    defer ext.deinit();
    try expectError(error.InvalidWorkerName, ext.register(.{ .name = "ended" }));
}

test "worker_pool: V1-10 @only-idlers and combined @only-actives @only-idlers skip paused workers" {
    const a = testing.allocator;
    const io = testing.io;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var srv: MockSushiServer = .{ .lfd = -1, .port = 0 };
    try srv.start();
    defer srv.shutdown();
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{srv.port});
    defer a.free(url);

    var pool = WorkerPool.init(a, io, url, root_real, null);
    defer pool.deinit();

    const sp_p = try pool.spawn(.{ .prompt = "hello", .model = "m", .name = "nap" }, null);
    defer a.free(sp_p);
    const st_p = try pool.status("nap", 3000, 10, null);
    defer a.free(st_p);
    const pj = try pool.pauseWorker("nap");
    defer a.free(pj);

    const w_nap = pool.findWorker("nap") orelse return error.TestUnexpectedResult;
    defer w_nap.release();
    const nw_nap = w_nap.native orelse return error.TestUnexpectedResult;

    // Direct atomic checks on paused NativeWorker: `.only_idle`, `.only_running`, and NotPaused must skip.
    try testing.expectEqual(native_worker.NativeWorker.DeliverOutcome.skipped, try nw_nap.deliverBoardMessageWithSeqFiltered(1, 0, "idle-only", .auto, .only_idle));
    try testing.expectEqual(native_worker.NativeWorker.DeliverOutcome.skipped, try nw_nap.deliverBoardMessageWithSeqFiltered(2, 0, "idle-only-fu", .follow_up, .only_idle));
    try testing.expectEqual(native_worker.NativeWorker.DeliverOutcome.skipped, try nw_nap.deliverBoardMessageWithSeqNotPaused(3, 0, "both-groups", .auto));
    try testing.expectEqual(@as(usize, 0), nw_nap.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_nap.queuedFollowUps());

    // Pool-level `@only-idlers` and `@only-actives @only-idlers` must skip paused worker `nap`.
    const r_idl = pool.deliverBoardNotificationWithMode("coordinator", 4, 0, "@only-idlers ping", &.{}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 0), r_idl.steered + r_idl.woken + r_idl.queued + r_idl.failed);
    const r_both = pool.deliverBoardNotificationWithMode("coordinator", 5, 0, "@only-actives @only-idlers ping", &.{}, false, true, true, .auto);
    try testing.expectEqual(@as(usize, 0), r_both.steered + r_both.woken + r_both.queued + r_both.failed);
    try testing.expectEqual(@as(usize, 0), nw_nap.queuedSteers());
    try testing.expectEqual(@as(usize, 0), nw_nap.queuedFollowUps());

    // Explicit `@nap` and `@all` still queue on a paused worker.
    const r_named = pool.deliverBoardNotificationWithMode("coordinator", 6, 0, "@only-idlers @nap ping", &.{"nap"}, false, false, true, .auto);
    try testing.expectEqual(@as(usize, 1), r_named.queued);
    try testing.expectEqual(@as(usize, 1), nw_nap.queuedSteers());
    const r_all = pool.deliverBoardNotificationWithMode("coordinator", 7, 0, "@all ping", &.{}, true, false, false, .follow_up);
    try testing.expectEqual(@as(usize, 1), r_all.queued);
    try testing.expectEqual(@as(usize, 1), nw_nap.queuedFollowUps());
}

test "mcp_board: V1-28 email hyphen and plus local-parts do not trigger board mentions" {
    const a = testing.allocator;
    const io = testing.io;

    for ([_][]const u8{
        "mail qa-@all.example for details",
        "mail ops+@all.example for details",
        "cc team-@only-idlers.example and dev+@only-actives.example",
        "contact user-@alice.example or user+@bob.example",
    }) |msg| {
        var m = try mcp_board.extractMentions(a, msg, "coordinator");
        defer m.deinit(a);
        try testing.expect(!m.mention_all);
        try testing.expect(!m.mention_only_actives);
        try testing.expect(!m.mention_only_idlers);
        try testing.expectEqual(@as(usize, 0), m.targets.len);
    }

    var board = mcp_board.Board.init(a, io);
    defer board.deinit();
    var post = try board.post("coordinator", "send logs to qa-@all.example and ops+@all.example");
    defer post.deinit(a);
    try testing.expect(!post.mention_all);

    // Positive controls: whitespace or punctuation boundaries still match.
    for ([_][]const u8{ "(@all)", "ping @all", "foo - @all", "@all" }) |msg| {
        var m = try mcp_board.extractMentions(a, msg, "coordinator");
        defer m.deinit(a);
        try testing.expect(m.mention_all);
    }
}
