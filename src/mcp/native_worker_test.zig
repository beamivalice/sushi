// Unit tests extracted from src/mcp/native_worker.zig.
const std = @import("std");
const json_text = @import("../text/json_text.zig");
const mcp_http = @import("http_client.zig");
const sse_client = @import("sse_client.zig");
const worker_log = @import("worker_log.zig");
const worker_types = @import("worker_types.zig");
const posix = std.posix;
const sut = @import("native_worker.zig");
const expectError = @import("../test_expect.zig").expectError;
const BASH_HEAD_BYTES = sut.BASH_HEAD_BYTES;
const BASH_TAIL_BYTES = sut.BASH_TAIL_BYTES;
const BoardHooks = sut.BoardHooks;
const DeliveryMode = sut.DeliveryMode;
const GREP_MAX_FILE_BYTES = sut.GREP_MAX_FILE_BYTES;
const GREP_MAX_LINE_BYTES = sut.GREP_MAX_LINE_BYTES;
const GREP_MAX_PATTERN_BYTES = sut.GREP_MAX_PATTERN_BYTES;
const HeadTailCapture = sut.HeadTailCapture;
const HistoryMsg = sut.HistoryMsg;
const MAX_THINKING_CHARS_PER_TURN = sut.MAX_THINKING_CHARS_PER_TURN;
const MAX_TURNS_LIMIT = sut.MAX_TURNS_LIMIT;
const MAX_TURNS_PER_BURST = sut.MAX_TURNS_PER_BURST;
const MAX_TURNS_TOPUP_LIMIT = sut.MAX_TURNS_TOPUP_LIMIT;
const MAX_WATCHDOG_RECOVERIES = sut.MAX_WATCHDOG_RECOVERIES;
const NativeWorker = sut.NativeWorker;
const PendingToolCall = sut.PendingToolCall;
const STEER_TURN_EXTENSION = sut.STEER_TURN_EXTENSION;
const SamplingParams = sut.SamplingParams;
const SpawnConfig = sut.SpawnConfig;
const SseTurnAcc = sut.SseTurnAcc;
const THINKING_LOOP_MIN_WINDOW = sut.THINKING_LOOP_MIN_WINDOW;
const THINKING_LOOP_REPEATS = sut.THINKING_LOOP_REPEATS;
const Telemetry = sut.Telemetry;
const ToolAllowlist = sut.ToolAllowlist;
const ToolCall = sut.ToolCall;
const UnreadInfo = sut.UnreadInfo;
const WorkerState = sut.WorkerState;
const appendToolsJson = sut.appendToolsJson;
const buildChatRequestJson = sut.buildChatRequestJson;
const buildSystemPrompt = sut.buildSystemPrompt;
const buildWrapUpNudge = sut.buildWrapUpNudge;
const confineCodingPath = sut.confineCodingPath;
const confineCodingWriteTarget = sut.confineCodingWriteTarget;
const detectCountingLoop = sut.detectCountingLoop;
const detectThinkingLoop = sut.detectThinkingLoop;
const execEditFile = sut.execEditFile;
const execGrep = sut.execGrep;
const execReadFile = sut.execReadFile;
const extendTurnBudget = sut.extendTurnBudget;
const materializeToolCalls = sut.materializeToolCalls;
const nudgeTurnFor = sut.nudgeTurnFor;
const rollbackHistoryTo = sut.rollbackHistoryTo;
const shouldResetNudge = sut.shouldResetNudge;

fn waitTelNotRunning(tel: *Telemetry, io: std.Io, timeout_ms: u64) WorkerState {
    const deadline_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() +
        @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
    tel.mu.lockUncancelable(io);
    defer tel.mu.unlock(io);
    while (tel.state == .running) {
        const now_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        if (now_ns >= deadline_ns) break;
        const rem_ns = deadline_ns - now_ns;
        const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
        tel.cv.waitTimeout(io, &tel.mu, .{
            .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
        }) catch {};
    }
    return tel.state;
}

test "mcp_native_worker: max_turns default 96, nudge math, thinking-loop watchdog detectors" {
    const a = std.testing.allocator;

    // 1. Defaults & bounds.
    try std.testing.expectEqual(@as(u64, 96), MAX_TURNS_PER_BURST);
    try std.testing.expectEqual(@as(u64, 256), MAX_TURNS_LIMIT);
    {
        const cfg: SpawnConfig = .{
            .worker_id = "w",
            .worker_name = "n",
            .cwd = ".",
            .model = "m",
            .sushi_url = "http://127.0.0.1:1",
            .initial_prompt = "p",
        };
        try std.testing.expectEqual(@as(u64, 96), cfg.max_turns);
    }

    // 2. 80% soft wrap-up nudge math.
    try std.testing.expectEqual(@as(?u64, null), nudgeTurnFor(4));
    try std.testing.expectEqual(@as(?u64, 4), nudgeTurnFor(5));
    try std.testing.expectEqual(@as(?u64, 76), nudgeTurnFor(96));
    try std.testing.expectEqual(@as(?u64, 8), nudgeTurnFor(10));
    try std.testing.expectEqual(@as(?u64, 204), nudgeTurnFor(256));

    // 3. Wrap-up nudge text mentions the remaining budget & board summary.
    {
        const txt = try buildWrapUpNudge(a, 96, 20);
        defer a.free(txt);
        try std.testing.expect(std.mem.indexOf(u8, txt, "76 of 96 turns") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "~20 left") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "board") != null);
    }

    // 4. Repetitive tail loop detector: a synthetic 24-byte window repeated 6 times trips it.
    {
        var buf: [THINKING_LOOP_MIN_WINDOW * THINKING_LOOP_REPEATS]u8 = undefined;
        const win = "the same thought again!!"; // exactly 24 bytes
        try std.testing.expectEqual(THINKING_LOOP_MIN_WINDOW, win.len);
        var i: usize = 0;
        while (i < THINKING_LOOP_REPEATS) : (i += 1) {
            @memcpy(buf[i * win.len ..][0..win.len], win);
        }
        try std.testing.expectEqual(@as(?usize, 24), detectThinkingLoop(&buf));
        // Five repeats are not enough.
        try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(buf[0 .. win.len * 5]));
    }

    // 5. Counting loop detector on a synthetic `m=856, m=857, ...` tail.
    {
        var list: std.ArrayList(u8) = .empty;
        defer list.deinit(a);
        var n: u64 = 856;
        while (n < 856 + THINKING_LOOP_REPEATS + 2) : (n += 1) {
            try list.print(a, "m={d}, ", .{n});
        }
        try std.testing.expect(detectCountingLoop(list.items));
        // Normal prose with a couple of counters must NOT trip.
        try std.testing.expect(!detectCountingLoop("checked m=12 and m=13 then moved on"));
        try std.testing.expect(!detectCountingLoop(""));
        // Identifiers ending in `m=` (`item=`, `num=`, `param=`, `_m=`) must NOT false-positive.
        try std.testing.expect(!detectCountingLoop("item=1, item=2, item=3, item=4, item=5, item=6, item=7"));
        try std.testing.expect(!detectCountingLoop("num=1, num=2, num=3, num=4, num=5, num=6, num=7"));
        try std.testing.expect(!detectCountingLoop("param=1, param=2, param=3, param=4, param=5, param=6, param=7"));
        try std.testing.expect(!detectCountingLoop("_m=1, _m=2, _m=3, _m=4, _m=5, _m=6, _m=7"));
    }

    // 6. Normal prose never trips the repetition detector.
    {
        const prose = "I inspected the worker loop, then fixed the steer reset and added the nudge.";
        try std.testing.expectEqual(@as(?usize, null), detectThinkingLoop(prose));
        try std.testing.expect(!detectCountingLoop(prose));
    }

    // 7. Thinking length cap constant.
    try std.testing.expectEqual(@as(usize, 64_000), MAX_THINKING_CHARS_PER_TURN);
    try std.testing.expectEqual(@as(u8, 2), MAX_WATCHDOG_RECOVERIES);

    // 8. Steer grants only a bounded extension (never an unbounded reset).
    try std.testing.expectEqual(@as(u64, 96 + STEER_TURN_EXTENSION), extendTurnBudget(96, 96));
    try std.testing.expectEqual(@as(u64, 96 + STEER_TURN_EXTENSION), extendTurnBudget(96 + STEER_TURN_EXTENSION, 96));
    try std.testing.expectEqual(@as(u64, 20), extendTurnBudget(12, 12));
}

test "mcp_native_worker: security confinement allows .github/ and blocks .., symlink escapes, secrets, and symlink writes" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var outside_tmp = std.testing.tmpDir(.{});
    defer outside_tmp.cleanup();
    const outside_real = try outside_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(outside_real);

    // Create allowed files including `.github/workflows/ci.yml` and `.gitignore`.
    try tmp.dir.createDirPath(io, ".github/workflows");
    const ci_path = try std.fs.path.join(a, &.{ root_real, ".github", "workflows", "ci.yml" });
    defer a.free(ci_path);
    try mcp_http.writeFileAtomic(a, io, ci_path, "name: CI\n");

    const gi_path = try std.fs.path.join(a, &.{ root_real, ".gitignore" });
    defer a.free(gi_path);
    try mcp_http.writeFileAtomic(a, io, gi_path, ".zig-cache/\n");

    // Create secret files/dirs inside workspace.
    const env_path = try std.fs.path.join(a, &.{ root_real, ".env" });
    defer a.free(env_path);
    try mcp_http.writeFileAtomic(a, io, env_path, "SECRET=1\n");

    const env_local = try std.fs.path.join(a, &.{ root_real, ".env.local" });
    defer a.free(env_local);
    try mcp_http.writeFileAtomic(a, io, env_local, "SECRET=2\n");

    const ssh_key = try std.fs.path.join(a, &.{ root_real, ".ssh", "id_rsa" });
    defer a.free(ssh_key);
    try mcp_http.writeFileAtomic(a, io, ssh_key, "KEY\n");

    const outside_file = try std.fs.path.join(a, &.{ outside_real, "secret.txt" });
    defer a.free(outside_file);
    try mcp_http.writeFileAtomic(a, io, outside_file, "outside\n");

    // Create symlink escaping outside workspace + dangling symlink + inside symlink.
    const esc_link = try std.fs.path.join(a, &.{ root_real, "esc_link.txt" });
    defer a.free(esc_link);
    {
        const target_z = try a.dupeSentinel(u8, outside_file, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, esc_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    const dangling_link = try std.fs.path.join(a, &.{ root_real, "dangling.txt" });
    defer a.free(dangling_link);
    {
        const target = try std.fs.path.join(a, &.{ outside_real, "does_not_exist.txt" });
        defer a.free(target);
        const target_z = try a.dupeSentinel(u8, target, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, dangling_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    const inside_link = try std.fs.path.join(a, &.{ root_real, "inside_link.yml" });
    defer a.free(inside_link);
    {
        const target_z = try a.dupeSentinel(u8, ci_path, 0);
        defer a.free(target_z);
        const link_z = try a.dupeSentinel(u8, inside_link, 0);
        defer a.free(link_z);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink(target_z.ptr, link_z.ptr));
    }

    // 1. Non-secret repo dotfiles are allowed for read and write.
    switch (try confineCodingPath(a, io, root_real, ".github/workflows/ci.yml")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineCodingWriteTarget(a, io, root_real, ".github/workflows/new.yml")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }
    switch (try confineCodingPath(a, io, root_real, ".gitignore")) {
        .ok => |p| a.free(p),
        .refused => return error.TestUnexpectedResult,
    }

    // 2. Traversal, outside absolute paths, secrets, and escaping symlinks are refused for reads.
    for ([_][]const u8{
        "../outside",
        outside_file,
        ".env",
        ".env.local",
        ".ssh/id_rsa",
        "esc_link.txt",
        "dangling.txt",
    }) |bad| {
        switch (try confineCodingPath(a, io, root_real, bad)) {
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
            .refused => {},
        }
    }

    // 3. Writes also refuse traversal, secrets, existing symlinks (even internal), and dangling symlinks.
    for ([_][]const u8{
        "../escape.txt",
        outside_file,
        ".env",
        ".ssh/config",
        "certs/server.key",
        "esc_link.txt",
        "dangling.txt",
        "inside_link.yml",
        ".github/workflows",
    }) |bad| {
        switch (try confineCodingWriteTarget(a, io, root_real, bad)) {
            .ok => |p| {
                a.free(p);
                return error.TestUnexpectedResult;
            },
            .refused => {},
        }
    }
}

test "mcp_native_worker: bash timeout kills entire process group and bounds output with head+tail UTF-8 truncation" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    // Create a minimal NativeWorker (no thread started) to directly test `execBash`.
    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    for (abort_pipe) |fd| {
        _ = std.c.fcntl(fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));
        const cur_fl = std.c.fcntl(fd, std.c.F.GETFL, @as(c_int, 0));
        if (cur_fl >= 0) {
            const nonblock: c_int = @bitCast(posix.O{ .NONBLOCK = true });
            _ = std.c.fcntl(fd, std.c.F.SETFL, cur_fl | nonblock);
        }
    }
    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "basher"),
        .cwd = try a.dupe(u8, root_real),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // 1. Timeout kills both `/bin/sh` AND background grandchild `sleep 30` in its process group!
    {
        const pid_file = try std.fs.path.join(a, &.{ root_real, "grandchild.pid" });
        defer a.free(pid_file);
        const cmd = try std.fmt.allocPrint(a, "sleep 30 & echo $! > \"{s}\"; wait", .{pid_file});
        defer a.free(cmd);
        const args_json = try std.fmt.allocPrint(a, "{{\"command\":{f},\"timeout_ms\":1000}}", .{json_text.Str{ .s = cmd }});
        defer a.free(args_json);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "[command timed out after 1000ms]") != null);

        const pid_text = try std.Io.Dir.cwd().readFileAlloc(io, pid_file, a, .limited(64));
        defer a.free(pid_text);
        const gc_pid = try std.fmt.parseInt(posix.pid_t, std.mem.trim(u8, pid_text, " \t\r\n"), 10);
        // Poll briefly for kernel to finish tearing down the SIGKILLed grandchild.
        var dead = false;
        for (0..30) |_| {
            const probe = std.c.kill(gc_pid, @fromBackingInt(@intCast(0)));
            if (probe != 0 and posix.errno(probe) == .SRCH) {
                dead = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(dead);
    }

    // 2. Output >24 KiB is bounded to 12 KiB head + truncation marker + 12 KiB tail (valid UTF-8).
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"python3 -c 'import sys; sys.stdout.write(\\\"HEAD-\\\" + (\\\"A\\\" * 15000) + (\\\"B\\\" * 15000) + \\\"-TAIL\\\")'\"}",
            .{},
        );
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.startsWith(u8, res.output, "exit_code: 0\nHEAD-"));
        try std.testing.expect(std.mem.indexOf(u8, res.output, "...[truncated ") != null);
        try std.testing.expect(std.mem.endsWith(u8, res.output, "-TAIL"));
        try std.testing.expect(res.output.len < 26 * 1024);
    }

    // 3. Environment forwards SUSHI_AGENT_NAME, SUSHI_URL and scrubs unset SUSHI_API_KEY.
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"printf '%s|%s|%s' \\\"$SUSHI_AGENT_NAME\\\" \\\"$SUSHI_URL\\\" \\\"${SUSHI_API_KEY:-UNSET}\\\"\"}",
            .{},
        );
        defer parsed.deinit();
        const res = try nw.execBash(parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expectEqualStrings("exit_code: 0\nbasher|http://127.0.0.1:1|UNSET", res.output);
    }

    // 4. Child closing stdout/stderr early (`exec >/dev/null 2>&1; sleep 30`) still respects timeout and kills process cleanly.
    {
        var parsed = try std.json.parseFromSlice(
            std.json.Value,
            a,
            "{\"command\":\"exec >/dev/null 2>&1; sleep 30\",\"timeout_ms\":1000}",
            .{},
        );
        defer parsed.deinit();
        const t0 = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const res = try nw.execBash(parsed.value.object);
        const elapsed = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0;
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "[command timed out after 1000ms]") != null);
        try std.testing.expect(elapsed < 3_000);
    }

    // 5. HeadTailCapture with a 4-byte UTF-8 emoji straddling `BASH_HEAD_BYTES` produces 100% valid UTF-8.
    {
        var cap: HeadTailCapture = .{ .allocator = a };
        defer cap.deinit();
        // Place a 4-byte emoji `\xF0\x9F\x98\x80` starting at byte `BASH_HEAD_BYTES - 2` (2 bytes in head, 2 bytes in tail).
        const pad = try a.alloc(u8, BASH_HEAD_BYTES - 2);
        defer a.free(pad);
        @memset(pad, 'x');
        cap.append(pad);
        cap.append("\xF0\x9F\x98\x80");
        const extra = try a.alloc(u8, BASH_TAIL_BYTES + 128);
        defer a.free(extra);
        @memset(extra, 'y');
        cap.append(extra);

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        try cap.formatInto(a, &out);
        try std.testing.expect(std.unicode.utf8ValidateSlice(out.items));
        try std.testing.expect(std.mem.indexOf(u8, out.items, "...[truncated ") != null);
    }
}

test "mcp_native_worker: multi-turn 5-tool SSE loop, telemetry, allowlist, steer, follow_up, and <500ms soft/hard abort" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Seed workspace file for `read_file` & `edit_file`.
    const sample_path = try std.fs.path.join(a, &.{ root_real, "hello.txt" });
    defer a.free(sample_path);
    try mcp_http.writeFileAtomic(a, io, sample_path, "line1\nreplace_me\nline3\n");

    // Loopback mock OpenAI SSE server scripting multi-turn tool calls, allowlist check, steer/follow_up, and slow stream abort.
    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 16));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const MockOpenAi = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        turn_count: std.atomic.Value(u32) = .init(0),
        pause_stream: std.atomic.Value(bool) = .init(false),
        stream_paused_at_delta: std.atomic.Value(bool) = .init(false),
        release_pause: std.atomic.Value(bool) = .init(false),
        saw_disallowed_schema: std.atomic.Value(bool) = .init(false),
        saw_disallowed_tool_err: std.atomic.Value(bool) = .init(false),
        saw_steer_in_history: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn sendSseHeaders(cfd: posix.socket_t) void {
            const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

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
                const sep = std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n") orelse continue;
                const body = req_buf[sep + 4 .. total];

                // Mode A: Allowlist test worker (`"prompt_cache_key":"allow1"`).
                if (std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"allow1\"") != null) {
                    const msgs_pos = std.mem.indexOf(u8, body, "\"messages\":") orelse body.len;
                    const tools_section = body[0..msgs_pos];
                    if (std.mem.indexOf(u8, tools_section, "\"name\":\"edit_file\"") != null) {
                        self.saw_disallowed_schema.store(true, .release);
                    }
                    sendSseHeaders(cfd);
                    if (std.mem.indexOf(u8, body, "is not allowed") != null) {
                        self.saw_disallowed_tool_err.store(true, .release);
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"blocked-ok\"}}]}\n\n");
                    } else {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_bad\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\",\\\"old_string\\\":\\\"a\\\",\\\"new_string\\\":\\\"b\\\"}\"}}]}}]}\n\n");
                    }
                    sendChunk(cfd, "data: [DONE]\n\n");
                    sendChunk(cfd, "");
                    continue;
                }

                // Mode B: Slow SSE abort test (`"prompt_cache_key":"abort1"`).
                if (std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"abort1\"") != null) {
                    sendSseHeaders(cfd);
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking-abort\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"partial-stream\"}}]}\n\n");
                    self.stream_paused_at_delta.store(true, .release);
                    while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                        std.Io.sleep(std.testing.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    continue;
                }

                // Mode C: Full 5-tool + steer + follow_up worker (`"prompt_cache_key":"full1"`).
                if (std.mem.indexOf(u8, body, "STEER_NOW") != null) {
                    self.saw_steer_in_history.store(true, .release);
                }
                const turn = self.turn_count.fetchAdd(1, .acq_rel);
                sendSseHeaders(cfd);
                switch (turn) {
                    0 => {
                        // Turn 1: call `read_file` + `edit_file` (with chunked arguments & reasoning).
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan step 1\"}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c2\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"hello.txt\\\",\\\"old_string\\\":\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"function\":{\"arguments\":\"\\\"replace_me\\\",\\\"new_string\\\":\\\"UPDATED\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n");
                    },
                    1 => {
                        // Turn 2: call `bash`, `board_post`, `board_read`.
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c3\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"cat hello.txt\\\"}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":1,\"id\":\"c4\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"@peer hello\\\",\\\"notify\\\":false}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":2,\"id\":\"c5\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":0,\\\"limit\\\":5}\"}}]}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":220,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":180}}}\n\n");
                    },
                    2 => {
                        // Turn 3: final assistant text (with live streaming pause so test can inspect thinking_chars & streaming_chars!).
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"verifying\"}}]}\n\n");
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"all-5-tools-ok\"}}]}\n\n");
                        if (self.pause_stream.load(.acquire)) {
                            self.stream_paused_at_delta.store(true, .release);
                            while (!self.release_pause.load(.acquire) and !self.stop.load(.acquire)) {
                                std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
                            }
                        }
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":10,\"prompt_tokens_details\":{\"cached_tokens\":260}}}\n\n");
                    },
                    else => {
                        // Turn 4+: check STEER_NOW first (history is append-only, so FOLLOW_UP_MSG stays in earlier messages).
                        if (std.mem.indexOf(u8, body, "STEER_NOW") != null) {
                            sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"steer-reply-ok\"}}]}\n\n");
                        } else {
                            sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"followup-reply-ok\"}}]}\n\n");
                        }
                        sendChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":350,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":310}}}\n\n");
                    },
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var mock = MockOpenAi{ .lfd = listen_fd };
    mock.pause_stream.store(true, .release);
    const srv_t = try std.Thread.spawn(.{}, MockOpenAi.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        mock.release_pause.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    // Fake in-process board hooks to verify `board_post` (with `notify:false` -> `.none`) and `board_read`.
    const FakeBoard = struct {
        post_calls: std.atomic.Value(u32) = .init(0),
        read_calls: std.atomic.Value(u32) = .init(0),
        saw_none_mode: std.atomic.Value(bool) = .init(false),

        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, mode: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.post_calls.fetchAdd(1, .acq_rel);
            if (mode == .none) self.saw_none_mode.store(true, .release);
            return std.fmt.allocPrint(alloc, "{{\"seq\":1,\"head\":1,\"agent\":{f},\"len\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{
                json_text.Str{ .s = agent },
                text.len,
            });
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            _ = self.read_calls.fetchAdd(1, .acq_rel);
            return alloc.dupe(u8, "{\"head\":1,\"messages\":[{\"seq\":1,\"agent\":\"coder\",\"text\":\"@peer hello\"}]}");
        }
    };
    var fake_board: FakeBoard = .{};
    const hooks: BoardHooks = .{
        .ctx = &fake_board,
        .postFn = FakeBoard.post,
        .readFn = FakeBoard.read,
    };

    // 1. Full 5-tool multi-turn run + live thinking_chars/streaming_chars + token usage + follow_up + steer.
    {
        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "full1",
            .worker_name = "coder",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "run all 5 tools",
            .board_hooks = hooks,
        });
        defer nw.deinit();

        // Wait until turn 3 pauses mid-stream so we can assert live `thinking_chars` & `streaming_chars`.
        for (0..200) |_| {
            if (mock.stream_paused_at_delta.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock.stream_paused_at_delta.load(.acquire));

        var saw_live_stream = false;
        for (0..50) |_| {
            tel.mu.lockUncancelable(io);
            const tc = tel.thinking_chars;
            const sc = tel.stream_text_buf.items.len;
            tel.mu.unlock(io);
            if (tc == "verifying".len and sc == "all-5-tools-ok".len) {
                saw_live_stream = true;
                break;
            }
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        }
        try std.testing.expect(saw_live_stream);

        // Release pause -> worker finishes turn 3 and settles to `idle` with thinking_chars reset to 0 (#109).
        mock.release_pause.store(true, .release);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));

        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqual(@as(u64, 3), tel.turns);
            try std.testing.expectEqual(@as(u64, 5), tel.tool_calls);
            try std.testing.expectEqual(@as(usize, 0), tel.thinking_chars);
            try std.testing.expectEqual(@as(usize, 0), tel.stream_text_buf.items.len);
            try std.testing.expectEqual(@as(u64, 620), tel.prompt_tokens);
            try std.testing.expectEqual(@as(u64, 65), tel.completion_tokens);
            try std.testing.expectEqual(@as(u64, 440), tel.cached_tokens);
            try std.testing.expectEqualStrings("all-5-tools-ok", tel.latest_assistant_text.items);
        }

        try std.testing.expectEqual(@as(u32, 1), fake_board.post_calls.load(.acquire));
        try std.testing.expectEqual(@as(u32, 1), fake_board.read_calls.load(.acquire));
        try std.testing.expect(fake_board.saw_none_mode.load(.acquire));

        // Verify `edit_file` actually modified `hello.txt` on disk atomically.
        const disk = try std.Io.Dir.cwd().readFileAlloc(io, sample_path, a, .limited(1024));
        defer a.free(disk);
        try std.testing.expectEqualStrings("line1\nUPDATED\nline3\n", disk);

        // Follow-up wakes idle worker cleanly.
        const fu_id = try nw.followUp("FOLLOW_UP_MSG");
        a.free(fu_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("followup-reply-ok", tel.latest_assistant_text.items);
            try std.testing.expectEqual(@as(u64, 4), tel.turns);
        }

        // Steer wakes idle worker cleanly.
        const st_id = try nw.steer("STEER_NOW");
        a.free(st_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        try std.testing.expect(mock.saw_steer_in_history.load(.acquire));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("steer-reply-ok", tel.latest_assistant_text.items);
        }
    }

    // 2. Tool allowlist (`read_file,board_post`) omits `edit_file` from schema and rejects runtime dispatch.
    {
        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "allow1",
            .worker_name = "reader",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .tools = "read_file,board_post",
            .initial_prompt = "try edit",
            .board_hooks = hooks,
        });
        defer nw.deinit();

        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
        try std.testing.expect(!mock.saw_disallowed_schema.load(.acquire));
        try std.testing.expect(mock.saw_disallowed_tool_err.load(.acquire));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqualStrings("blocked-ok", tel.latest_assistant_text.items);
        }
    }

    // 3. Soft abort cancels in-flight SSE stream in <500ms and settles to `idle`; hard terminate exits cleanly.
    {
        mock.stream_paused_at_delta.store(false, .release);
        mock.release_pause.store(false, .release);

        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "abort1",
            .worker_name = "aborter",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "stall",
        });
        defer nw.deinit();

        for (0..200) |_| {
            if (mock.stream_paused_at_delta.load(.acquire)) break;
            std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        }
        try std.testing.expect(mock.stream_paused_at_delta.load(.acquire));

        const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
        const ab_id = try nw.softAbort();
        a.free(ab_id);
        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 2000));
        const elapsed_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms;
        try std.testing.expect(elapsed_ms < 500);

        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expect(tel.aborted);
            try std.testing.expectEqual(@as(usize, 0), tel.thinking_chars);
        }

        nw.terminateAndJoin();
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try std.testing.expectEqual(WorkerState.exited, tel.state);
            try std.testing.expectEqual(@as(?i32, 0), tel.exit_code);
        }

        mock.release_pause.store(true, .release);
    }
}

test "mcp_native_worker: unread board notice injects on next turn and resets cleanly after board clear" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const SimulatedBoard = struct {
        head: std.atomic.Value(u64) = .init(5),
        unread_count: std.atomic.Value(usize) = .init(0),
        clear_gen: std.atomic.Value(u64) = .init(0),

        fn post(_: *anyopaque, alloc: std.mem.Allocator, _: []const u8, _: []const u8, _: DeliveryMode) anyerror![]u8 {
            return alloc.dupe(u8, "{\"seq\":1,\"head\":1,\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}");
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            const cg = self.clear_gen.load(.acquire);
            return std.fmt.allocPrint(alloc, "{{\"head\":{d},\"clear_gen\":{d},\"messages\":[{{\"seq\":{d},\"agent\":\"peer\",\"text\":\"msg\"}}]}}", .{ h, cg, h });
        }

        fn unreadInfo(raw: *anyopaque, since_seq: u64, _: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            const cg = self.clear_gen.load(.acquire);
            if (h <= since_seq) return .{ .head = h, .unread_from_others = 0, .clear_gen = cg };
            return .{ .head = h, .unread_from_others = self.unread_count.load(.acquire), .clear_gen = cg };
        }
    };
    var sim_board: SimulatedBoard = .{};

    const MockSrv = struct {
        lfd: posix.socket_t,
        board: *SimulatedBoard,
        stop: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),
        saw_first_notice: std.atomic.Value(bool) = .init(false),
        saw_post_clear_notice: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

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
                const sep = std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n") orelse continue;
                const body = req_buf[sep + 4 .. total];
                const t = self.turn.fetchAdd(1, .acq_rel);

                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                switch (t) {
                    0 => {
                        // Simulate a peer posting 2 messages while turn 1 runs (`head` advances 5 -> 7).
                        self.board.head.store(7, .release);
                        self.board.unread_count.store(2, .release);
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"true\\\"}\"}}]}}]}\n\n");
                    },
                    1 => {
                        if (std.mem.indexOf(u8, body, "[board] 2 unread peer message(s) (head #7)") != null and
                            std.mem.indexOf(u8, body, "board_read(since=5)") != null)
                        {
                            self.saw_first_notice.store(true, .release);
                        }
                        // Call `board_read` to sync cursor to head 7.
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t2\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":5}\"}}]}}]}\n\n");
                    },
                    2 => {
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"done-turn-3\"}}]}\n\n");
                    },
                    else => {
                        if (std.mem.indexOf(u8, body, "[board] 3 unread peer message(s) (head #9)") != null and
                            std.mem.indexOf(u8, body, "board_read(since=0)") != null)
                        {
                            self.saw_post_clear_notice.store(true, .release);
                        }
                        sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"after-clear-ok\"}}]}\n\n");
                    },
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var srv = MockSrv{ .lfd = listen_fd, .board = &sim_board };
    const srv_t = try std.Thread.spawn(.{}, MockSrv.run, .{&srv});
    defer {
        srv.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "unread1",
        .worker_name = "alice",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "start",
        .board_hooks = .{
            .ctx = &sim_board,
            .postFn = SimulatedBoard.post,
            .readFn = SimulatedBoard.read,
            .unreadInfoFn = SimulatedBoard.unreadInfo,
        },
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(srv.saw_first_notice.load(.acquire));

    // Simulate `board_clear` incrementing `clear_gen` AND new posts reaching `head = 9 >= 7`!
    // Even though `new_head >= last_seen_board_seq`, `clear_gen` rebase forces `since=0`.
    sim_board.clear_gen.store(1, .release);
    sim_board.head.store(9, .release);
    sim_board.unread_count.store(3, .release);

    const fu_id = try nw.followUp("check again");
    a.free(fu_id);
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(srv.saw_post_clear_notice.load(.acquire));
}

test "mcp_native_worker: finish_reason=length does not execute truncated tool calls" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 4));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const TruncSrv = struct {
        lfd: posix.socket_t,
        fn run(self: @This()) void {
            const cfd = std.c.accept(self.lfd, null, null);
            if (cfd < 0) return;
            defer _ = std.c.close(cfd);
            var req_buf: [16384]u8 = undefined;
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
            const resp =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" ++
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"touch should_not_exist\\\"\"}}]}}]}\n\n" ++
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n" ++
                "data: [DONE]\n\n";
            _ = std.c.write(cfd, resp.ptr, resp.len);
        }
    };
    const srv_t = try std.Thread.spawn(.{}, TruncSrv.run, .{TruncSrv{ .lfd = listen_fd }});
    defer srv_t.join();

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "trunc1",
        .worker_name = "trunc",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "run bash",
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel, io, 3000));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u64, 0), tel.tool_calls);
        try std.testing.expect(tel.last_error != null);
        try std.testing.expect(std.mem.indexOf(u8, tel.last_error.?, "finish_reason=length") != null);
    }
    const sentinel = try std.fs.path.join(a, &.{ root_real, "should_not_exist" });
    defer a.free(sentinel);
    try expectError(error.FileNotFound, std.Io.Dir.openFileAbsolute(io, sentinel, .{}));
}

test "mcp_native_worker: emits all 6 worker_log categories, thinking_preview, and durable JSONL log_path" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);

    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();

    const listen_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    try std.testing.expect(listen_raw >= 0);
    const listen_fd: posix.socket_t = @intCast(listen_raw);
    defer _ = std.c.close(listen_fd);
    _ = std.c.fcntl(listen_fd, std.c.F.SETFD, @as(c_int, std.c.FD_CLOEXEC));

    const one: c_int = 1;
    _ = std.c.setsockopt(listen_fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));
    var bind_addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    try std.testing.expectEqual(@as(c_int, 0), std.c.bind(listen_fd, @ptrCast(&bind_addr), @sizeOf(posix.sockaddr.in)));
    try std.testing.expectEqual(@as(c_int, 0), std.c.listen(listen_fd, 8));
    var bound_addr: posix.sockaddr.in = undefined;
    var addr_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), std.c.getsockname(listen_fd, @ptrCast(&bound_addr), &addr_len));
    const port = std.mem.bigToNative(u16, bound_addr.port);

    const LogSimBoard = struct {
        head: std.atomic.Value(u64) = .init(0),
        unread: std.atomic.Value(usize) = .init(0),

        fn post(raw: *anyopaque, alloc: std.mem.Allocator, _: []const u8, _: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.fetchAdd(1, .acq_rel) + 1;
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ h, h });
        }

        fn read(raw: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            // Simulate a peer posting right after `board_read` returns so turn 2 gets an `unread_notice`.
            self.head.store(h + 2, .release);
            self.unread.store(2, .release);
            return std.fmt.allocPrint(alloc, "{{\"head\":{d},\"messages\":[]}}", .{h});
        }

        fn unreadInfo(raw: *anyopaque, since_seq: u64, _: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const h = self.head.load(.acquire);
            if (h <= since_seq) return .{ .head = h, .unread_from_others = 0, .clear_gen = 0 };
            return .{ .head = h, .unread_from_others = self.unread.load(.acquire), .clear_gen = 0 };
        }
    };
    var sim_board: LogSimBoard = .{};

    const LogMockSrv = struct {
        lfd: posix.socket_t,
        io: std.Io,
        board: *LogSimBoard,
        stop: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),
        release_think_gate: std.atomic.Value(bool) = .init(false),
        saw_think_delta_sent: std.atomic.Value(bool) = .init(false),

        fn sendChunk(cfd: posix.socket_t, data: []const u8) void {
            var buf: [64]u8 = undefined;
            const hdr = std.fmt.bufPrint(&buf, "{x}\r\n", .{data.len}) catch return;
            _ = std.c.write(cfd, hdr.ptr, hdr.len);
            if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
            _ = std.c.write(cfd, "\r\n", 2);
        }

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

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
                const t = self.turn.fetchAdd(1, .acq_rel);
                const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                _ = std.c.write(cfd, hdr.ptr, hdr.len);
                if (t == 0) {
                    // Stream reasoning deltas and pause briefly so test observes live `thinking_preview`.
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Analyzing workspace carefully \"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"before calling bash.\"}}]}\n\n");
                    self.saw_think_delta_sent.store(true, .release);
                    var spins: usize = 0;
                    while (!self.release_think_gate.load(.acquire) and spins < 200) : (spins += 1) {
                        std.Io.sleep(self.io, .fromMilliseconds(10), .awake) catch {};
                    }
                    // Emit tool calls (bash + board_post + board_read) and usage.
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc0\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"echo hello-log\\\"}\"}},{\"index\":1,\"id\":\"tc1\",\"function\":{\"name\":\"board_post\",\"arguments\":\"{\\\"text\\\":\\\"hello board\\\",\\\"notify\\\":false}\"}},{\"index\":2,\"id\":\"tc2\",\"function\":{\"name\":\"board_read\",\"arguments\":\"{\\\"since\\\":0,\\\"limit\\\":5}\"}}]}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":50,\"prompt_tokens_details\":{\"cached_tokens\":900}}}\n\n");
                } else {
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Wrapping up.\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"all-six-categories-logged\"}}]}\n\n");
                    sendChunk(cfd, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1200,\"completion_tokens\":30,\"prompt_tokens_details\":{\"cached_tokens\":1000}}}\n\n");
                }
                sendChunk(cfd, "data: [DONE]\n\n");
                sendChunk(cfd, "");
            }
        }
    };

    var srv = LogMockSrv{ .lfd = listen_fd, .io = io, .board = &sim_board };
    const srv_t = try std.Thread.spawn(.{}, LogMockSrv.run, .{&srv});
    defer {
        srv.release_think_gate.store(true, .release);
        srv.stop.store(true, .release);
        _ = std.c.shutdown(listen_fd, std.c.SHUT.RDWR);
        const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (wake >= 0) {
            var wa: posix.sockaddr.in = .{
                .family = posix.AF.INET,
                .port = bound_addr.port,
                .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
            };
            _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
            _ = std.c.close(wake);
        }
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "logw1",
        .worker_name = "log-native",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "inspect logs",
        .board_hooks = .{
            .ctx = &sim_board,
            .postFn = LogSimBoard.post,
            .readFn = LogSimBoard.read,
            .unreadInfoFn = LogSimBoard.unreadInfo,
        },
    });
    defer nw.deinit();

    // Observe live `thinking_preview` while turn 1 is mid-reasoning!
    var saw_preview = false;
    for (0..100) |_| {
        tel.mu.lockUncancelable(io);
        const prev = tel.thinkingPreviewLocked();
        if (std.mem.indexOf(u8, prev, "before calling bash.") != null) {
            saw_preview = true;
        }
        tel.mu.unlock(io);
        if (saw_preview) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    srv.release_think_gate.store(true, .release);
    try std.testing.expect(saw_preview);

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 5000));

    // Verify `log_path` exists on disk and holds valid JSONL.
    const lp = tel.logPath() orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.startsWith(u8, lp, log_dir));
    const disk_data = try std.Io.Dir.cwd().readFileAlloc(io, lp, a, .limited(1024 * 1024));
    defer a.free(disk_data);
    try std.testing.expect(disk_data.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, disk_data, "\"category\":\"thinking\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, disk_data, "\"category\":\"usage\"") != null);

    // Query `WorkerLog` and assert ALL 6 categories are populated!
    const qjson = try tel.getLog().?.queryJsonWithLive(a, "logw1", "log-native", null, 0, 200, null);
    defer a.free(qjson);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, qjson, .{});
    defer parsed.deinit();
    const counts = parsed.value.object.get("counts").?.object;
    try std.testing.expect(counts.get("lifecycle").?.integer >= 4); // spawn, turn_start, turn_end, idle
    try std.testing.expect(counts.get("thinking").?.integer >= 2);
    try std.testing.expect(counts.get("assistant").?.integer >= 1);
    try std.testing.expect(counts.get("tool").?.integer >= 6); // 3 tool_start + 3 tool_end
    try std.testing.expect(counts.get("board").?.integer >= 3); // board_post + board_read + unread_notice
    try std.testing.expect(counts.get("usage").?.integer >= 2);

    try std.testing.expect(std.mem.indexOf(u8, qjson, "ptok=1000 ctok=50 cached=900 (90.0%) finish=tool_calls") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "all-six-categories-logged") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "hello-log") != null);
    try std.testing.expect(std.mem.indexOf(u8, qjson, "\"duration_ms\":") != null);
}

test "mcp_native_worker: board cursor fixes (post preserves unread, limited read advances to last seq, mention dedup)" {
    const mcp_board = @import("board.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var board = mcp_board.Board.init(a, io);
    defer board.deinit();

    const HooksBridge = struct {
        b: *mcp_board.Board,
        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var r = try self.b.post(agent, text);
            defer r.deinit(self.b.allocator);
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ r.seq, r.head });
        }
        fn read(raw: *anyopaque, alloc: std.mem.Allocator, since: u64, limit: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.b.readJson(alloc, since, limit);
        }
        fn unread(raw: *anyopaque, since_seq: u64, self_agent: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const info = self.b.unreadInfo(since_seq, self_agent);
            return .{ .head = info.head, .unread_from_others = info.unread_from_others, .clear_gen = info.clear_gen };
        }
    };
    var hb: HooksBridge = .{ .b = &board };
    const hooks: BoardHooks = .{
        .ctx = &hb,
        .postFn = HooksBridge.post,
        .readFn = HooksBridge.read,
        .unreadInfoFn = HooksBridge.unread,
    };

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "wcur"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = hooks,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        while (nw.follow_up_queue.popFront()) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }

    // Bug 1 regression: peer posts #1 and #2; alice calls board_post (#3) without reading -> #1 and #2 stay unread!
    {
        var p1 = try board.post("bob", "peer msg 1");
        defer p1.deinit(a);
        var p2 = try board.post("carol", "peer msg 2");
        defer p2.deinit(a);

        var post_args = try std.json.parseFromSlice(std.json.Value, a, "{\"text\":\"my status\",\"notify\":false}", .{});
        defer post_args.deinit();
        const post_res = try nw.execBoardPost(post_args.value.object);
        defer a.free(post_res.output);
        try std.testing.expect(!post_res.is_error);
        try std.testing.expectEqual(@as(u64, 0), nw.last_seen_board_seq);

        try history.append(a, .{ .user = try a.dupe(u8, "turn1") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg0 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg0, "[board] 2 unread peer message(s) (head #3)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg0, "board_read(since=0)") != null);
    }

    // Bug 2 regression: board_read(since=0, limit=1) returns only #1 (head=3) -> cursor becomes 1, NOT 3; #2 stays unread!
    {
        // Reset notification mark to verify #2 is still unread after partial read.
        nw.last_notified_board_seq = 0;

        var read_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":0,\"limit\":1}", .{});
        defer read_args.deinit();
        const read_res = try nw.execBoardRead(read_args.value.object);
        defer a.free(read_res.output);
        try std.testing.expect(!read_res.is_error);
        try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);

        // Empty read (since=99) must NOT jump cursor past unread #2!
        var empty_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":99,\"limit\":10}", .{});
        defer empty_args.deinit();
        const empty_res = try nw.execBoardRead(empty_args.value.object);
        defer a.free(empty_res.output);
        try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);

        try history.append(a, .{ .user = try a.dupe(u8, "turn2") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg1 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg1, "[board] 1 unread peer message(s) (head #3)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg1, "board_read(since=1)") != null);

        // Now read the rest (since=1) -> advances to #3.
        var rest_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":1,\"limit\":10}", .{});
        defer rest_args.deinit();
        const rest_res = try nw.execBoardRead(rest_args.value.object);
        defer a.free(rest_res.output);
        try std.testing.expectEqual(@as(u64, 3), nw.last_seen_board_seq);
    }

    // Bug 3 regression: @mention delivered verbatim via `deliverBoardMessageWithSeq` does NOT double-notify!
    {
        // Case 3a: contiguous mention #4 delivered verbatim -> zero duplicate unread notice.
        var p4 = try board.post("bob", "@alice check this");
        defer p4.deinit(a);
        try std.testing.expectEqual(@as(u64, 4), p4.seq);
        const out4 = try nw.deliverBoardMessageWithSeq(p4.seq, p4.clear_gen, "[Board #4 from @bob]\n@alice check this", .auto);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out4);
        try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

        const popped4 = nw.popNextSteer().?;
        try std.testing.expectEqual(@as(u64, 4), popped4.board_seq.?);
        nw.recordDeliveredBoardSeq(popped4.board_seq.?, popped4.board_clear_gen);
        try history.append(a, .{ .user = popped4.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg2 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg2, "[board] ") == null);
        try std.testing.expectEqual(@as(u64, 4), nw.last_seen_board_seq);

        // Case 3b: gapped mention (#5 peer unmentioned, #6 @alice) -> notice reports ONLY 1 unread (#5), not 2!
        var p5 = try board.post("carol", "general update");
        defer p5.deinit(a);
        var p6 = try board.post("bob", "@alice urgent");
        defer p6.deinit(a);
        const out6 = try nw.deliverBoardMessageWithSeq(p6.seq, p6.clear_gen, "[Board #6 from @bob]\n@alice urgent", .follow_up);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out6);
        try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

        const popped6 = nw.popNextFollowUp().?;
        nw.recordDeliveredBoardSeq(popped6.board_seq.?, popped6.board_clear_gen);
        try history.append(a, .{ .user = popped6.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg3 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg3, "[board] 1 unread peer message(s) (head #6)") != null);
        try std.testing.expect(std.mem.indexOf(u8, msg3, "board_read(since=4)") != null);

        // Case 3c: another @mention (#7) directly after already-notified head #6 advances `last_notified_board_seq`
        // so already-notified #5 is NOT re-announced!
        var p7 = try board.post("bob", "@alice follow-up ping");
        defer p7.deinit(a);
        const out7 = try nw.deliverBoardMessageWithSeq(p7.seq, p7.clear_gen, "[Board #7 from @bob]\n@alice follow-up ping", .auto);
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out7);
        const popped7 = nw.popNextSteer().?;
        nw.recordDeliveredBoardSeq(popped7.board_seq.?, popped7.board_clear_gen);
        try history.append(a, .{ .user = popped7.text });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg4 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg4, "[board] ") == null);
        try std.testing.expectEqual(@as(u64, 7), nw.last_notified_board_seq);

        // Case 3d: stale pre-clear mention (clear_gen=0, seq=1) arriving AFTER board_clear (clear_gen=1)
        // must NOT poison the new generation's cursor when peer posts new #1!
        const clr = board.clearWithGen();
        try std.testing.expectEqual(@as(u64, 1), clr.clear_gen);
        var p_new1 = try board.post("carol", "fresh post-clear message");
        defer p_new1.deinit(a);
        try std.testing.expectEqual(@as(u64, 1), p_new1.seq);
        try std.testing.expectEqual(@as(u64, 1), p_new1.clear_gen);

        nw.recordDeliveredBoardSeq(1, 0); // stale pre-clear mention!
        try std.testing.expectEqual(@as(u64, 0), nw.last_seen_board_seq);
        try history.append(a, .{ .user = try a.dupe(u8, "post-clear-turn") });
        nw.maybeInjectUnreadBoardNotice(&history);
        const msg5 = history.items[history.items.len - 1].user;
        try std.testing.expect(std.mem.indexOf(u8, msg5, "[board] 1 unread peer message(s) (head #1)") != null);
    }
}

test "mcp_native_worker: buildChatRequestJson omits all-null sampling and emits explicit sampling fields" {
    const a = std.testing.allocator;

    const history = [_]HistoryMsg{
        .{ .user = @constCast("hi") },
    };

    // 1. All-null sampling => byte-identical legacy shape (no sampling keys at all).
    {
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, .{});
        defer a.free(body);
        for ([_][]const u8{ "temperature", "top_p", "top_k", "min_p", "max_tokens" }) |key| {
            if (std.mem.indexOf(u8, body, key) != null) {
                std.debug.print("\n[buildChatRequestJson FAIL] unexpected '{s}' in:\n{s}\n", .{ key, body });
                return error.TestUnexpectedResult;
            }
        }
        try std.testing.expect(std.mem.indexOf(u8, body, "\"model\":\"m\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"prompt_cache_key\":\"w1\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]") != null);
        // Sampling keys must precede `messages` (server-side request shape stays stable).
        try std.testing.expect(std.mem.indexOf(u8, body, "\"messages\"") != null);
    }

    // 2. Explicit sampling => every non-null field emitted exactly once, in a stable order.
    {
        const sp: SamplingParams = .{
            .temperature = 0.7,
            .top_p = 0.9,
            .top_k = 40,
            .min_p = 0.05,
            .max_tokens = 2048,
        };
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, sp);
        defer a.free(body);
        for ([_][]const u8{ "\"temperature\":", "\"top_p\":", "\"top_k\":", "\"min_p\":", "\"max_tokens\":" }) |key| {
            try std.testing.expect(std.mem.indexOf(u8, body, key) != null);
        }
        // Ordering: temperature < top_p < top_k < min_p < max_tokens < messages.
        const idx_temp = std.mem.indexOf(u8, body, "\"temperature\"").?;
        const idx_top_p = std.mem.indexOf(u8, body, "\"top_p\"").?;
        const idx_top_k = std.mem.indexOf(u8, body, "\"top_k\"").?;
        const idx_min_p = std.mem.indexOf(u8, body, "\"min_p\"").?;
        const idx_max_tokens = std.mem.indexOf(u8, body, "\"max_tokens\"").?;
        const idx_msgs = std.mem.indexOf(u8, body, "\"messages\"").?;
        try std.testing.expect(idx_temp < idx_top_p);
        try std.testing.expect(idx_top_p < idx_top_k);
        try std.testing.expect(idx_top_k < idx_min_p);
        try std.testing.expect(idx_min_p < idx_max_tokens);
        try std.testing.expect(idx_max_tokens < idx_msgs);
        // Valid JSON overall.
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expectApproxEqAbs(@as(f64, 0.7), obj.get("temperature").?.float, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f64, 0.9), obj.get("top_p").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 40), obj.get("top_k").?.integer);
        try std.testing.expectApproxEqAbs(@as(f64, 0.05), obj.get("min_p").?.float, 1e-6);
        try std.testing.expectEqual(@as(i64, 2048), obj.get("max_tokens").?.integer);
    }

    // 3. Partial sampling => only the set fields are emitted.
    {
        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, &history, .{ .top_k = 0 });
        defer a.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"top_k\":0") != null);
        for ([_][]const u8{ "temperature", "top_p", "min_p", "max_tokens" }) |key| {
            if (std.mem.indexOf(u8, body, key) != null) return error.TestUnexpectedResult;
        }
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try std.testing.expectEqual(@as(i64, 0), parsed.value.object.get("top_k").?.integer);
    }

    // 4. `isEmpty` reflects all-null vs any-set.
    try std.testing.expect((SamplingParams{}).isEmpty());
    try std.testing.expect(!(SamplingParams{ .min_p = 0.0 }).isEmpty());
}

test "mcp_native_worker: stale board follow-ups are pruned once read, newer kept, direct commands never pruned" {
    const mcp_board = @import("board.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var board = mcp_board.Board.init(a, io);
    defer board.deinit();

    const HooksBridge = struct {
        b: *mcp_board.Board,
        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var r = try self.b.post(agent, text);
            defer r.deinit(self.b.allocator);
            return std.fmt.allocPrint(alloc, "{{\"seq\":{d},\"head\":{d},\"steered\":0,\"woken\":0,\"queued\":0,\"failed\":0}}", .{ r.seq, r.head });
        }
        fn read(raw: *anyopaque, alloc: std.mem.Allocator, since: u64, limit: usize) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.b.readJson(alloc, since, limit);
        }
        fn unread(raw: *anyopaque, since_seq: u64, self_agent: []const u8) UnreadInfo {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const info = self.b.unreadInfo(since_seq, self_agent);
            return .{ .head = info.head, .unread_from_others = info.unread_from_others, .clear_gen = info.clear_gen };
        }
    };
    var hb: HooksBridge = .{ .b = &board };
    const hooks: BoardHooks = .{
        .ctx = &hb,
        .postFn = HooksBridge.post,
        .readFn = HooksBridge.read,
        .unreadInfoFn = HooksBridge.unread,
    };

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "wprune"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .api_key = null,
        .thinking = null,
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .board_hooks = hooks,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        while (nw.follow_up_queue.popFront()) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // Worker is `.running` by default -> `.follow_up` deliveries queue instead of waking.
    try std.testing.expectEqual(WorkerState.running, tel.state);

    // (a) Stale board follow_up: queued at seq #1, then the worker reads past #1 -> pruned, no re-wake.
    var p1 = try board.post("bob", "@alice stale ping");
    defer p1.deinit(a);
    try std.testing.expectEqual(@as(u64, 1), p1.seq);
    const out1 = try nw.deliverBoardMessageWithSeq(p1.seq, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out1);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // Retried delivery of the SAME seq must not duplicate the queued item.
    const dup1 = try nw.deliverBoardMessageWithSeq(p1.seq, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, dup1);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // Worker reads the board (advances `last_seen_board_seq` to #1) -> stale follow_up pruned.
    var read_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":0,\"limit\":10}", .{});
    defer read_args.deinit();
    const read_res = try nw.execBoardRead(read_args.value.object);
    defer a.free(read_res.output);
    try std.testing.expectEqual(@as(u64, 1), nw.last_seen_board_seq);
    try std.testing.expectEqual(@as(usize, 0), nw.queuedFollowUps());

    // (b) Newer board follow_up (#2, unread) IS preserved.
    var p2 = try board.post("bob", "@alice fresh ping");
    defer p2.deinit(a);
    try std.testing.expectEqual(@as(u64, 2), p2.seq);
    const out2 = try nw.deliverBoardMessageWithSeq(p2.seq, p2.clear_gen, "[Board #2 from @bob]\n@alice fresh ping", .follow_up);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, out2);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    // Pruning with the current cursor must keep it (2 > 1).
    try std.testing.expectEqual(@as(usize, 0), nw.pruneStaleBoardMailbox());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());

    // (c) Direct (non-board) follow_up / steer are NEVER pruned, even after reading past everything.
    const direct_id = try nw.followUp("direct user follow-up");
    defer a.free(direct_id);
    const direct_steer_id = try nw.steer("direct user steer");
    defer a.free(direct_steer_id);
    try std.testing.expectEqual(@as(usize, 2), nw.queuedFollowUps());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    var read2_args = try std.json.parseFromSlice(std.json.Value, a, "{\"since\":1,\"limit\":10}", .{});
    defer read2_args.deinit();
    const read2_res = try nw.execBoardRead(read2_args.value.object);
    defer a.free(read2_res.output);
    try std.testing.expectEqual(@as(u64, 2), nw.last_seen_board_seq);

    // Board #2 is now read -> pruned; the two direct commands survive untouched.
    try std.testing.expectEqual(@as(usize, 1), nw.queuedFollowUps());
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());

    const popped = nw.popNextFollowUp().?;
    defer a.free(popped.text);
    try std.testing.expect(popped.board_seq == null);
    try std.testing.expectEqualStrings("direct user follow-up", popped.text);

    const popped_steer = nw.popNextSteer().?;
    defer a.free(popped_steer.text);
    try std.testing.expect(popped_steer.board_seq == null);
    try std.testing.expectEqualStrings("direct user steer", popped_steer.text);

    // A board steer tagged at an already-read seq is pruned too.
    const out3 = try nw.deliverBoardMessageWithSeq(1, p1.clear_gen, "[Board #1 from @bob]\n@alice stale ping", .auto);
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, out3);
    try std.testing.expectEqual(@as(usize, 1), nw.queuedSteers());
    try std.testing.expectEqual(@as(usize, 1), nw.pruneStaleBoardMailbox());
    try std.testing.expectEqual(@as(usize, 0), nw.queuedSteers());
}

test "mcp_native_worker: grep allowlist parsing, literal/case-insensitive/extension search, confinement, and truncation" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Allowlist: default (empty tools) enables grep; explicit list selects it; `search` is an alias.
    try std.testing.expect(ToolAllowlist.parse(null, false).grep);
    try std.testing.expect(ToolAllowlist.parse("   ", false).grep);
    {
        const allow = ToolAllowlist.parse("read_file,grep,board_post", true);
        try std.testing.expect(allow.read_file);
        try std.testing.expect(allow.grep);
        try std.testing.expect(allow.board_post);
        try std.testing.expect(!allow.bash);
        try std.testing.expect(!allow.edit_file);
        try std.testing.expect(!allow.board_read);
        try std.testing.expect(allow.isAllowed("grep"));
        try std.testing.expect(!allow.isAllowed("bash"));
        try std.testing.expect(allow.anyEnabled());
    }
    {
        const alias = ToolAllowlist.parse("search", false);
        try std.testing.expect(alias.grep);
        try std.testing.expect(!alias.read_file);
        try std.testing.expect(!alias.bash);
    }
    {
        const none = ToolAllowlist.parse("read_file", false);
        try std.testing.expect(!none.grep);
    }
    // grep schema is emitted only when enabled.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try appendToolsJson(a, &buf, ToolAllowlist.parse("grep", false));
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"name\":\"grep\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"name\":\"bash\"") == null);
        var buf2: std.ArrayList(u8) = .empty;
        defer buf2.deinit(a);
        try appendToolsJson(a, &buf2, ToolAllowlist.parse("read_file", false));
        try std.testing.expect(std.mem.indexOf(u8, buf2.items, "\"name\":\"grep\"") == null);
    }
    // System prompt advertises grep only when enabled.
    {
        const with_grep = try buildSystemPrompt(a, "w", "/ws", ToolAllowlist.parse("grep", false), null, null);
        defer a.free(with_grep);
        try std.testing.expect(std.mem.indexOf(u8, with_grep, "`grep`") != null);
        const without = try buildSystemPrompt(a, "w", "/ws", ToolAllowlist.parse("read_file", false), null, null);
        defer a.free(without);
        try std.testing.expect(std.mem.indexOf(u8, without, "`grep`") == null);
    }

    // 2. Workspace fixture.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, ".git");
    try tmp.dir.createDirPath(io, ".ssh");
    try tmp.dir.createDirPath(io, "node_modules/pkg");
    const fixtures = [_]struct { parts: []const []const u8, body: []const u8 }{
        .{ .parts = &.{ root_real, "src", "main.zig" }, .body = "const std = @import(\"std\");\nconst needle = 1;\n" },
        .{ .parts = &.{ root_real, "src", "notes.txt" }, .body = "NEEDLE upper\nneedle lower\n" },
        .{ .parts = &.{ root_real, ".git", "config" }, .body = "needle in git\n" },
        .{ .parts = &.{ root_real, ".ssh", "config" }, .body = "needle in ssh\n" },
        .{ .parts = &.{ root_real, "node_modules", "pkg", "index.js" }, .body = "needle in modules\n" },
        .{ .parts = &.{ root_real, "blob.bin" }, .body = "needle\x00binary\n" },
        .{ .parts = &.{ root_real, "many.txt" }, .body = "needle 1\nneedle 2\nneedle 3\nneedle 4\nneedle 5\n" },
    };
    for (fixtures) |fx| {
        const p = try std.fs.path.join(a, fx.parts);
        defer a.free(p);
        try mcp_http.writeFileAtomic(a, io, p, fx.body);
    }

    // 3. Literal directory search: hits real sources, skips `.git`, `.ssh`, `node_modules`, and binary files.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2: const needle = 1;") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, ".git/config") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, ".ssh/config") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "node_modules") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "blob.bin") == null);
    }

    // 4. Case-insensitive search finds the upper-case line too.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"case_insensitive\":true,\"path\":\"src/notes.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:1: NEEDLE upper") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
    }

    // 5. Case-sensitive search on the same file only finds the lower-case line.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/notes.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "NEEDLE upper") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/notes.txt:2: needle lower") != null);
    }

    // 6. Extension filter (both `.zig` and bare `zig` forms).
    for ([_][]const u8{ ".zig", "zig" }) |ext| {
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"needle\",\"extension\":\"{s}\"}}", .{ext});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2:") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "notes.txt") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt") == null);
    }

    // 7. Single-file `path` searches only that file.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/main.zig\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "src/main.zig:2: const needle = 1;") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "notes.txt") == null);
    }

    // 8. Path traversal and outside-absolute paths are refused.
    for ([_][]const u8{ "../", "../etc", "/etc/passwd", "src/../../etc" }) |bad| {
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"needle\",\"path\":\"{s}\"}}", .{bad});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "error: refused") != null);
    }

    // 9. `max_matches` truncation with the `(truncated)` footer.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"many.txt\",\"max_matches\":2}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:1: needle 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:2: needle 2") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "many.txt:3:") == null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "(truncated)") != null);
    }

    // 10. Argument validation: missing/empty/oversized pattern and bad types.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "'pattern' must be a string") != null);
    }
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "must be non-empty") != null);
    }
    {
        const long = try a.alloc(u8, GREP_MAX_PATTERN_BYTES + 1);
        defer a.free(long);
        @memset(long, 'x');
        const args_json = try std.fmt.allocPrint(a, "{{\"pattern\":\"{s}\"}}", .{long});
        defer a.free(args_json);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "<= 256 bytes") != null);
    }
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"case_insensitive\":\"yes\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "'case_insensitive' must be a boolean") != null);
    }

    // 11. No matches reports cleanly (not an error).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"zzz_absent_zzz\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "no matches for") != null);
    }

    // 12. Long lines are truncated to GREP_MAX_LINE_BYTES.
    {
        const long_line = try a.alloc(u8, 600);
        defer a.free(long_line);
        @memset(long_line, 'a');
        @memcpy(long_line[0..6], "needle");
        const body = try std.fmt.allocPrint(a, "{s}\n", .{long_line});
        defer a.free(body);
        const wide_path = try std.fs.path.join(a, &.{ root_real, "wide.txt" });
        defer a.free(wide_path);
        try mcp_http.writeFileAtomic(a, io, wide_path, body);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"wide.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        const first_nl = std.mem.indexOfScalar(u8, res.output, '\n').?;
        try std.testing.expect(first_nl <= GREP_MAX_LINE_BYTES + 32);
    }

    // 13. Single-file `extension` filter is respected, and >1 MiB single files report an explicit skip message.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"src/main.zig\",\"extension\":\".txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "no matches for") != null);
    }
    {
        const huge = try a.alloc(u8, GREP_MAX_FILE_BYTES + 16);
        defer a.free(huge);
        @memset(huge, 'a');
        @memcpy(huge[0..6], "needle");
        const huge_path = try std.fs.path.join(a, &.{ root_real, "huge.txt" });
        defer a.free(huge_path);
        try mcp_http.writeFileAtomic(a, io, huge_path, huge);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"huge.txt\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "skipped huge.txt: file exceeds") != null);
    }

    // 14. Regression test (P1): repeated truncated nested `execGrep` calls must NEVER leak subdir FDs.
    {
        try tmp.dir.createDirPath(io, "nest/d1/d2/d3/d4");
        const deep_hit = try std.fs.path.join(a, &.{ root_real, "nest", "d1", "d2", "d3", "d4", "hit.txt" });
        defer a.free(deep_hit);
        try mcp_http.writeFileAtomic(a, io, deep_hit, "deep_needle_1\ndeep_needle_2\n");

        var probe_before: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&probe_before));
        const fd_before = probe_before[0];
        _ = std.c.close(probe_before[0]);
        _ = std.c.close(probe_before[1]);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"deep_needle\",\"path\":\"nest\",\"max_matches\":1}", .{});
        defer parsed.deinit();
        for (0..320) |_| {
            const res = try execGrep(a, io, root_real, parsed.value.object);
            defer a.free(res.output);
            try std.testing.expect(!res.is_error);
            try std.testing.expect(std.mem.indexOf(u8, res.output, "(truncated)") != null);
        }

        var probe_after: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&probe_after));
        const fd_after = probe_after[0];
        _ = std.c.close(probe_after[0]);
        _ = std.c.close(probe_after[1]);
        // Without `while (walker.stack.items.len > 1) walker.leave(io)`, 320 * 4 = 1280 FDs leak here.
        try std.testing.expect(fd_after <= fd_before + 4);
    }
}

extern "c" fn mkfifo(path: [*:0]const u8, mode: std.c.mode_t) c_int;

test "mcp_native_worker: FIFO paths are refused without blocking by read_file, edit_file, grep, and write targets" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const fifo_path = try std.fs.path.join(a, &.{ root_real, "pipe" });
    defer a.free(fifo_path);
    const fifo_z = try a.dupeSentinel(u8, fifo_path, 0);
    defer a.free(fifo_z);
    try std.testing.expectEqual(@as(c_int, 0), mkfifo(fifo_z.ptr, 0o644));

    // read_file refuses the FIFO immediately instead of parking on open(2).
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"path\":\"pipe\"}", .{});
        defer parsed.deinit();
        const res = try execReadFile(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }

    // edit_file refuses both the create and the edit paths.
    for ([_][]const u8{
        "{\"path\":\"pipe\",\"old_string\":\"\",\"new_string\":\"x\"}",
        "{\"path\":\"pipe\",\"old_string\":\"a\",\"new_string\":\"b\"}",
    }) |args_json| {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, args_json, .{});
        defer parsed.deinit();
        const res = try execEditFile(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }

    // grep refuses the FIFO as a single-file target and skips it during a directory walk.
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\",\"path\":\"pipe\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "not a regular file") != null);
    }
    {
        const ok_path = try std.fs.path.join(a, &.{ root_real, "ok.txt" });
        defer a.free(ok_path);
        try mcp_http.writeFileAtomic(a, io, ok_path, "needle\n");
        var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"pattern\":\"needle\"}", .{});
        defer parsed.deinit();
        const res = try execGrep(a, io, root_real, parsed.value.object);
        defer a.free(res.output);
        try std.testing.expect(!res.is_error);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "ok.txt:1: needle") != null);
        try std.testing.expect(std.mem.indexOf(u8, res.output, "pipe") == null);
    }
}

test "mcp_native_worker: confineCodingWriteTarget never double-frees or leaks under OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    var fail_index: usize = 0;
    while (fail_index < 24) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const fa = failing.allocator();
        const res = confineCodingWriteTarget(fa, io, root_real, "newdir/newfile") catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
            continue;
        };
        switch (res) {
            .ok => |p| fa.free(p),
            .refused => return error.TestUnexpectedResult,
        }
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}

test "mcp_native_worker: repeated SSE function.name chunks replace instead of appending" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    var acc: SseTurnAcc = .{ .allocator = a, .io = io, .tel = &tel };
    defer acc.deinit();

    const chunk = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\"}}]}}]}";
    try std.testing.expect(try SseTurnAcc.onLine(@ptrCast(&acc), chunk));
    try std.testing.expect(try SseTurnAcc.onLine(@ptrCast(&acc), chunk));
    try std.testing.expectEqual(@as(usize, 1), acc.tool_calls.items.len);
    try std.testing.expectEqualStrings("read_file", acc.tool_calls.items[0].name.items);
    try std.testing.expectEqualStrings("call_1", acc.tool_calls.items[0].id.items);
}

test "mcp_native_worker: deliverBoardMessageWithSeq frees msg_copy when a queue append hits OOM" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        while (nw.follow_up_queue.popFront()) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // fail_index = 1: the `msg_copy` dupe succeeds, the queue append allocation fails.
    for ([_]DeliveryMode{ .steer, .follow_up }) |mode| {
        tel.state = .running;
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 1 });
        nw.allocator = failing.allocator();
        try expectError(error.OutOfMemory, nw.deliverBoardMessageWithSeq(0, 0, "hello", mode));
        nw.allocator = a;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
        try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);
    }
}

test "mcp_native_worker: deliverBoardMessageWithSeqFiltered enforces StateFilter atomically" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();
    try tel.initLog("w1", "alice");

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "alice"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        while (nw.follow_up_queue.popFront()) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // 1. `.only_running` on `.idle` -> `.skipped` (state unchanged, 0 queued, 0 logs, 0 leaks).
    tel.state = .idle;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(1, 0, "ping", .auto, .only_running));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(2, 0, "ping", .follow_up, .only_running));
    try std.testing.expectEqual(WorkerState.idle, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // 2. `.only_running` on `.@"error"` -> `.skipped` (state and error/abort flags untouched, 0 queued, 0 leaks).
    tel.state = .@"error";
    tel.run_had_error = true;
    tel.aborted = true;
    tel.setLastErrorLocked("tool call cut before completion: read_file");
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(3, 0, "ping", .auto, .only_running));
    try std.testing.expectEqual(WorkerState.@"error", tel.state);
    try std.testing.expect(tel.run_had_error);
    try std.testing.expect(tel.aborted);
    try std.testing.expectEqualStrings("tool call cut before completion: read_file", tel.last_error.?);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // 3. `.only_idle` on `.running` -> `.skipped` (never steers or queues a running worker).
    tel.state = .running;
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(4, 0, "ping", .auto, .only_idle));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.skipped, try nw.deliverBoardMessageWithSeqFiltered(5, 0, "ping", .follow_up, .only_idle));
    try std.testing.expectEqual(WorkerState.running, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // 4. `.exited` is never woken or steered under any filter.
    tel.state = .exited;
    for ([_]NativeWorker.StateFilter{ .any, .only_running, .only_idle }) |f| {
        try std.testing.expectEqual(NativeWorker.DeliverOutcome.exited, try nw.deliverBoardMessageWithSeqFiltered(6, 0, "ping", .auto, f));
    }
    try std.testing.expectEqual(WorkerState.exited, tel.state);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // None of the skipped/exited attempts above should have written a board log entry.
    {
        const log_json = try tel.getLog().?.queryJsonWithLive(a, "w1", "alice", .board, 0, 50, null);
        defer a.free(log_json);
        var p = try std.json.parseFromSlice(std.json.Value, a, log_json, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(usize, 0), p.value.object.get("entries").?.array.items.len);
    }

    // 5. `.only_idle` on `.@"error"` -> `.woken` (resets state/flags/last_error and queues follow-up).
    tel.state = .@"error";
    tel.run_had_error = true;
    tel.aborted = true;
    tel.setLastErrorLocked("tool call cut before completion: read_file");
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.woken, try nw.deliverBoardMessageWithSeqFiltered(7, 0, "wake-err", .auto, .only_idle));
    try std.testing.expectEqual(WorkerState.running, tel.state);
    try std.testing.expect(!tel.run_had_error);
    try std.testing.expect(!tel.aborted);
    try std.testing.expect(tel.last_error == null);
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 1), nw.follow_up_queue.len);

    // 6. `.only_running` on `.running` steers (`.auto`) / queues (`.follow_up`).
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.steered, try nw.deliverBoardMessageWithSeqFiltered(8, 0, "steer-run", .auto, .only_running));
    try std.testing.expectEqual(NativeWorker.DeliverOutcome.queued, try nw.deliverBoardMessageWithSeqFiltered(9, 0, "queue-run", .follow_up, .only_running));
    try std.testing.expectEqual(@as(usize, 1), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 2), nw.follow_up_queue.len);
}

test "mcp_native_worker: rollbackHistoryTo unwinds assistant tool_calls and partial tool results without leaking" {
    const a = std.testing.allocator;

    var history: std.ArrayList(HistoryMsg) = .empty;
    defer {
        for (history.items) |m| m.deinit(a);
        history.deinit(a);
    }
    try history.append(a, .{ .system = try a.dupe(u8, "sys") });
    try history.append(a, .{ .user = try a.dupe(u8, "prompt") });

    // Case 1: OOM mid-batch after 1 partial `.tool` result was appended.
    {
        const calls = try a.alloc(ToolCall, 2);
        calls[0] = .{
            .id = try a.dupe(u8, "call_1"),
            .name = try a.dupe(u8, "read_file"),
            .arguments = try a.dupe(u8, "{\"path\":\"a\"}"),
        };
        calls[1] = .{
            .id = try a.dupe(u8, "call_2"),
            .name = try a.dupe(u8, "read_file"),
            .arguments = try a.dupe(u8, "{\"path\":\"b\"}"),
        };
        try history.append(a, .{ .assistant = .{
            .content = try a.dupe(u8, "checking files"),
            .tool_calls = calls,
        } });
        const asst_idx = history.items.len - 1;
        try history.append(a, .{ .tool = .{
            .tool_call_id = try a.dupe(u8, "call_1"),
            .content = try a.dupe(u8, "partial ok"),
        } });

        rollbackHistoryTo(a, &history, asst_idx);
        try std.testing.expectEqual(@as(usize, 2), history.items.len);
        try std.testing.expectEqualStrings("sys", history.items[0].system);
        try std.testing.expectEqualStrings("prompt", history.items[1].user);

        const body = try buildChatRequestJson(a, "m", "w1", null, .{}, history.items, .{});
        defer a.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "call_1") == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "call_2") == null);
        try std.testing.expect(std.mem.indexOf(u8, body, "tool_calls") == null);
    }

    // Case 2: OOM on the very first tool call (0 partial `.tool` results appended).
    {
        const calls = try a.alloc(ToolCall, 1);
        calls[0] = .{
            .id = try a.dupe(u8, "call_solo"),
            .name = try a.dupe(u8, "grep"),
            .arguments = try a.dupe(u8, "{\"pattern\":\"x\"}"),
        };
        try history.append(a, .{ .assistant = .{
            .content = null,
            .tool_calls = calls,
        } });
        const asst_idx = history.items.len - 1;

        rollbackHistoryTo(a, &history, asst_idx);
        try std.testing.expectEqual(@as(usize, 2), history.items.len);
    }
}

test "mcp_native_worker: updateTurnBudget live non-interrupting delta, max_turns, bounds, nudge reset, and idle resume" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Nudge recalculation helper & top-up limit constant.
    try std.testing.expectEqual(@as(u64, 512), MAX_TURNS_TOPUP_LIMIT);
    try std.testing.expect(!shouldResetNudge(4, 4));
    try std.testing.expect(!shouldResetNudge(8, 10));
    try std.testing.expect(!shouldResetNudge(8, 11));
    try std.testing.expect(shouldResetNudge(9, 42));
    try std.testing.expect(shouldResetNudge(10, 15));

    // 2. Standalone NativeWorker (no thread): test all state transitions & bounds cleanly in <1 ms.
    var abort_pipe: [2]posix.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
    var tel: Telemetry = .{
        .allocator = a,
        .io = io,
        .state = .running,
        .turns = 10,
        .burst_turns = 10,
        .turn_budget = 16,
        .max_turns = 16,
    };
    defer tel.deinit();

    var log_tmp = std.testing.tmpDir(.{});
    defer log_tmp.cleanup();
    const log_dir = try log_tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(log_dir);
    var env_guard = try worker_log.EnvLogDirGuard.set(a, log_dir);
    defer env_guard.restore();
    try tel.initLog("w1", "topup");

    var nw: NativeWorker = .{
        .allocator = a,
        .io = io,
        .tel = &tel,
        .worker_id = try a.dupe(u8, "w1"),
        .worker_name = try a.dupe(u8, "topup"),
        .cwd = try a.dupe(u8, "/tmp"),
        .model = try a.dupe(u8, "mock"),
        .sushi_url = try a.dupe(u8, "http://127.0.0.1:1"),
        .system_prompt_text = try a.dupe(u8, "sys"),
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 16,
        .abort_pipe = abort_pipe,
    };
    defer {
        _ = std.c.close(nw.abort_pipe[0]);
        _ = std.c.close(nw.abort_pipe[1]);
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
        while (nw.follow_up_queue.popFront()) |m| a.free(m.text);
        nw.follow_up_queue.deinit(a);
        a.free(nw.worker_id);
        a.free(nw.worker_name);
        a.free(nw.cwd);
        a.free(nw.model);
        a.free(nw.sushi_url);
        a.free(nw.system_prompt_text);
    }

    // Invalid bounds & mutually-exclusive validation.
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{}));
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 10, .max_turns = 50 }));
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 0 }));
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .delta = 513 }));
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .max_turns = 0 }));
    try expectError(error.InvalidTurnBudget, nw.updateTurnBudget(.{ .max_turns = 513 }));

    // Live delta while `.running` (even with `resume_if_idle = true`): ZERO interruption, ZERO prompt injection.
    const r1 = try nw.updateTurnBudget(.{ .delta = 32, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r1.state);
    try std.testing.expectEqual(@as(u64, 10), r1.burst_turns);
    try std.testing.expectEqual(@as(u64, 48), r1.turn_budget);
    try std.testing.expectEqual(@as(u64, 48), r1.max_turns);
    try std.testing.expect(!r1.resumed);
    try std.testing.expect(!nw.isAbortRequested());
    try std.testing.expect(!nw.turn_cancel.isCancelled(io));
    try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // Explicit `max_turns` lower than `burst_turns` while running keeps `turn_budget = @max(burst_turns, v)`.
    const r2 = try nw.updateTurnBudget(.{ .max_turns = 6 });
    try std.testing.expectEqual(@as(u64, 6), r2.max_turns);
    try std.testing.expectEqual(@as(u64, 10), r2.turn_budget);
    try std.testing.expectEqual(@as(u64, 6), nw.max_turns);

    // Delta clamps cleanly at `MAX_TURNS_TOPUP_LIMIT` (512).
    const r3 = try nw.updateTurnBudget(.{ .delta = 512 });
    try std.testing.expectEqual(@as(u64, 512), r3.turn_budget);
    try std.testing.expectEqual(@as(u64, 512), r3.max_turns);

    // Positive delta after a steer extension (turn_budget > 512) MUST NEVER shrink turn_budget below old_budget!
    tel.state = .running;
    tel.burst_turns = 515;
    tel.turn_budget = 520;
    tel.max_turns = 512;
    nw.max_turns = 512;
    const r3_ext = try nw.updateTurnBudget(.{ .delta = 32 });
    try std.testing.expectEqual(@as(u64, 520), r3_ext.turn_budget);
    try std.testing.expectEqual(@as(u64, 512), r3_ext.max_turns);
    try std.testing.expectEqual(@as(u64, 515), r3_ext.burst_turns);

    // Idle update without resume sets `turn_budget = v` directly without waking.
    tel.state = .idle;
    tel.burst_turns = 16;
    const r4 = try nw.updateTurnBudget(.{ .max_turns = 12, .resume_if_idle = false });
    try std.testing.expectEqual(WorkerState.idle, r4.state);
    try std.testing.expectEqual(@as(u64, 12), r4.turn_budget);
    try std.testing.expectEqual(@as(u64, 12), r4.max_turns);
    try std.testing.expect(!r4.resumed);
    try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);

    // Idle update WITH `resume_if_idle = true` enqueues wake prompt, resets `burst_turns` to 0 for the fresh burst, and sets `.running`.
    const r5 = try nw.updateTurnBudget(.{ .delta = 64, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r5.state);
    try std.testing.expectEqual(@as(u64, 0), r5.burst_turns);
    try std.testing.expectEqual(@as(u64, 76), r5.turn_budget);
    try std.testing.expectEqual(@as(u64, 76), r5.max_turns);
    try std.testing.expect(r5.resumed);
    try std.testing.expectEqual(@as(usize, 1), nw.follow_up_queue.len);
    try std.testing.expect(std.mem.indexOf(u8, nw.follow_up_queue.front().?.text, "Turn budget updated to 76 turns.") != null);

    // Lowering `max_turns` below stale `burst_turns` while resuming from `.idle` never leaves `burst_turns > turn_budget`.
    tel.state = .idle;
    tel.burst_turns = 16;
    tel.turn_budget = 16;
    const r5_low = try nw.updateTurnBudget(.{ .max_turns = 10, .resume_if_idle = true });
    try std.testing.expectEqual(WorkerState.running, r5_low.state);
    try std.testing.expectEqual(@as(u64, 0), r5_low.burst_turns);
    try std.testing.expectEqual(@as(u64, 10), r5_low.turn_budget);
    try std.testing.expectEqual(@as(u64, 10), r5_low.max_turns);
    try std.testing.expect(r5_low.resumed);

    // Exited worker returns `error.WorkerNotRunning`.
    tel.state = .exited;
    try expectError(error.WorkerNotRunning, nw.updateTurnBudget(.{ .delta = 32 }));

    // Lifecycle log recorded `max_turns_updated`.
    const log_json = try tel.getLog().?.queryJsonWithLive(a, "w1", "topup", .lifecycle, 0, 50, null);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"max_turns_updated\"") != null);
}

test "mcp_native_worker: steer and followUp never deadlock, leak, or double-free on OOM and reject exited workers" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    for ([_]bool{ true, false }) |is_steer| {
        const needed = blk: {
            var fa = std.testing.FailingAllocator.init(a, .{});
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .idle };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = fa.allocator(),
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                while (nw.steer_queue.popFront()) |m| fa.allocator().free(m.text);
                nw.steer_queue.deinit(fa.allocator());
                while (nw.follow_up_queue.popFront()) |m| fa.allocator().free(m.text);
                nw.follow_up_queue.deinit(fa.allocator());
            }
            const id = if (is_steer) try nw.steer("hello") else try nw.followUp("hello");
            fa.allocator().free(id);
            break :blk fa.alloc_index;
        };
        try std.testing.expect(needed >= 3);

        for (0..needed) |fail_idx| {
            var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .idle };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = fa.allocator(),
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                while (nw.steer_queue.popFront()) |m| fa.allocator().free(m.text);
                nw.steer_queue.deinit(fa.allocator());
                while (nw.follow_up_queue.popFront()) |m| fa.allocator().free(m.text);
                nw.follow_up_queue.deinit(fa.allocator());
            }
            const res = if (is_steer) nw.steer("hello") else nw.followUp("hello");
            if (res) |id| {
                // Only `makeCompactSummary` inside appendLog could fail later (non-fatal).
                fa.allocator().free(id);
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                // Must NOT deadlock: `mailbox_mu` and `tel.mu` must both be unlocked, and state untouched.
                nw.mailbox_mu.lockUncancelable(io);
                try std.testing.expectEqual(@as(usize, 0), nw.steer_queue.len);
                try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);
                try std.testing.expectEqual(@as(u64, 0), nw.cmd_seq);
                nw.mailbox_mu.unlock(io);
                tel.mu.lockUncancelable(io);
                try std.testing.expectEqual(WorkerState.idle, tel.state);
                tel.mu.unlock(io);
            }
        }

        // Exited worker must return WorkerNotRunning cleanly (even when `terminating == false`).
        {
            var abort_pipe: [2]posix.fd_t = undefined;
            try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
            var tel: Telemetry = .{ .allocator = a, .io = io, .state = .exited };
            defer tel.deinit();
            var nw: NativeWorker = .{
                .allocator = a,
                .io = io,
                .tel = &tel,
                .worker_id = @constCast("w1"),
                .worker_name = @constCast("oom-test"),
                .cwd = @constCast("/tmp"),
                .model = @constCast("mock"),
                .sushi_url = @constCast("http://127.0.0.1:1"),
                .system_prompt_text = @constCast("sys"),
                .allow = .{},
                .api_key = null,
                .thinking = null,
                .board_hooks = null,
                .max_turns = 8,
                .abort_pipe = abort_pipe,
            };
            defer {
                _ = std.c.close(nw.abort_pipe[0]);
                _ = std.c.close(nw.abort_pipe[1]);
                nw.steer_queue.deinit(a);
                nw.follow_up_queue.deinit(a);
            }
            try expectError(error.WorkerNotRunning, if (is_steer) nw.steer("late") else nw.followUp("late"));
        }
    }

    // `deliverBoardMessageWithSeqFiltered` OOM on wake must preserve `state`, `run_had_error`,
    // and `aborted` atomically and never leak queued text or leave mutexes locked.
    for (0..2) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var abort_pipe: [2]posix.fd_t = undefined;
        try std.testing.expectEqual(@as(c_int, 0), std.c.pipe(&abort_pipe));
        var tel: Telemetry = .{ .allocator = a, .io = io, .state = .@"error", .run_had_error = true, .aborted = true };
        defer tel.deinit();
        tel.setLastErrorLocked("tool call cut before completion: read_file");
        var nw: NativeWorker = .{
            .allocator = fa.allocator(),
            .io = io,
            .tel = &tel,
            .worker_id = @constCast("w1"),
            .worker_name = @constCast("oom-test"),
            .cwd = @constCast("/tmp"),
            .model = @constCast("mock"),
            .sushi_url = @constCast("http://127.0.0.1:1"),
            .system_prompt_text = @constCast("sys"),
            .allow = .{},
            .api_key = null,
            .thinking = null,
            .board_hooks = null,
            .max_turns = 8,
            .abort_pipe = abort_pipe,
        };
        defer {
            _ = std.c.close(nw.abort_pipe[0]);
            _ = std.c.close(nw.abort_pipe[1]);
            while (nw.steer_queue.popFront()) |m| fa.allocator().free(m.text);
            nw.steer_queue.deinit(fa.allocator());
            while (nw.follow_up_queue.popFront()) |m| fa.allocator().free(m.text);
            nw.follow_up_queue.deinit(fa.allocator());
        }
        try expectError(
            error.OutOfMemory,
            nw.deliverBoardMessageWithSeqFiltered(11, 0, "wake-oom", .auto, .only_idle),
        );
        nw.mailbox_mu.lockUncancelable(io);
        try std.testing.expectEqual(@as(usize, 0), nw.follow_up_queue.len);
        nw.mailbox_mu.unlock(io);
        tel.mu.lockUncancelable(io);
        try std.testing.expectEqual(WorkerState.@"error", tel.state);
        try std.testing.expect(tel.run_had_error);
        try std.testing.expect(tel.aborted);
        try std.testing.expectEqualStrings("tool call cut before completion: read_file", tel.last_error.?);
        tel.mu.unlock(io);
    }
}

test "native_worker: ST-3 materializeToolCalls propagates OutOfMemory at idx==0 and idx>0 with zero leaks or truncation" {
    const a = std.testing.allocator;

    var pending: [3]PendingToolCall = .{ .{}, .{}, .{} };
    defer for (&pending) |*p| p.deinit(a);

    // Slot 0: explicit id, name, and arguments.
    try pending[0].id.appendSlice(a, "tc-0");
    try pending[0].name.appendSlice(a, "read_file");
    try pending[0].arguments.appendSlice(a, "{\"path\":\"a.txt\"}");
    // Slot 1: empty slot (must be skipped cleanly).
    // Slot 2: omitted id (synthesizes `call_7_2`) and empty arguments (defaults to `{}`).
    try pending[2].name.appendSlice(a, "bash");

    var oom_count: usize = 0;
    var succeeded = false;
    for (0..32) |fail_idx| {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        if (materializeToolCalls(fa.allocator(), &pending, 7)) |calls| {
            defer {
                for (calls) |tc| tc.deinit(fa.allocator());
                fa.allocator().free(calls);
            }
            try std.testing.expectEqual(@as(usize, 2), calls.len);
            try std.testing.expectEqualStrings("tc-0", calls[0].id);
            try std.testing.expectEqualStrings("read_file", calls[0].name);
            try std.testing.expectEqualStrings("{\"path\":\"a.txt\"}", calls[0].arguments);
            try std.testing.expectEqualStrings("call_7_2", calls[1].id);
            try std.testing.expectEqualStrings("bash", calls[1].name);
            try std.testing.expectEqualStrings("{}", calls[1].arguments);
            succeeded = true;
            break;
        } else |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            oom_count += 1;
        }
    }
    try std.testing.expect(succeeded);
    // At least 3 allocations for slot 0 (id/name/args) + list grow + 3 allocations for slot 2 (id/name/args).
    try std.testing.expect(oom_count >= 7);
}

test "native_worker: read_only access_mode strips edit_file and bash from prompt, request JSON, and runtime dispatch" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const sample_path = try std.fs.path.join(a, &.{ root_real, "readme.txt" });
    defer a.free(sample_path);
    try mcp_http.writeFileAtomic(a, io, sample_path, "hello ro world\n");

    // 1. Default `tools = null` and alias `"edit,bash"` under `.read_only` both strip write/exec tools.
    for ([_]?[]const u8{ null, "edit,bash", "read_file,edit_file,bash,grep" }) |tools_opt| {
        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.create(a, io, &tel, .{
            .worker_id = "ro-case",
            .worker_name = "reviewer",
            .cwd = root_real,
            .model = "test-model",
            .sushi_url = "http://127.0.0.1:1",
            .tools = tools_opt,
            .access_mode = .read_only,
            .initial_prompt = "review only",
        });
        defer nw.deinit();

        try std.testing.expect(!nw.allow.edit_file);
        try std.testing.expect(!nw.allow.bash);
        try std.testing.expect(std.mem.indexOf(u8, nw.system_prompt_text, "`edit_file`") == null);
        try std.testing.expect(std.mem.indexOf(u8, nw.system_prompt_text, "`bash`") == null);

        const req_json = try buildChatRequestJson(a, nw.model, nw.worker_id, null, nw.allow.enforceAccessMode(nw.access_mode), &.{}, .{});
        defer a.free(req_json);
        try std.testing.expect(std.mem.indexOf(u8, req_json, "\"name\":\"edit_file\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, req_json, "\"name\":\"bash\"") == null);
    }

    // 2. Positive read_file & grep dispatch succeed, while edit_file, bash, and direct execBash are refused
    //    even if `nw.allow` is forcefully mutated (defense-in-depth).
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    const nw = try NativeWorker.create(a, io, &tel, .{
        .worker_id = "ro-1",
        .worker_name = "reviewer",
        .cwd = root_real,
        .model = "test-model",
        .sushi_url = "http://127.0.0.1:1",
        .tools = "read_file,edit_file,bash,grep",
        .access_mode = .read_only,
        .initial_prompt = "review only",
    });
    defer nw.deinit();

    try std.testing.expect(nw.allow.read_file);
    try std.testing.expect(nw.allow.grep);
    try std.testing.expect(!nw.allow.edit_file);
    try std.testing.expect(!nw.allow.bash);

    const read_res = try nw.dispatchTool("read_file", "{\"path\":\"readme.txt\"}");
    defer a.free(read_res.output);
    try std.testing.expect(!read_res.is_error);
    try std.testing.expect(std.mem.indexOf(u8, read_res.output, "hello ro world") != null);

    const grep_res = try nw.dispatchTool("grep", "{\"pattern\":\"hello ro\"}");
    defer a.free(grep_res.output);
    try std.testing.expect(!grep_res.is_error);
    try std.testing.expect(std.mem.indexOf(u8, grep_res.output, "readme.txt:1:") != null);

    // Force-enable write flags to prove `access_mode = .read_only` still blocks dispatch & direct `execBash`.
    nw.allow.edit_file = true;
    nw.allow.bash = true;

    const edit_res = try nw.dispatchTool("edit_file", "{\"path\":\"x.txt\",\"old_string\":\"\",\"new_string\":\"nope\"}");
    defer a.free(edit_res.output);
    try std.testing.expect(edit_res.is_error);
    try std.testing.expect(std.mem.indexOf(u8, edit_res.output, "is not allowed") != null);

    const bash_res = try nw.dispatchTool("bash", "{\"command\":\"echo hi\"}");
    defer a.free(bash_res.output);
    try std.testing.expect(bash_res.is_error);
    try std.testing.expect(std.mem.indexOf(u8, bash_res.output, "is not allowed") != null);

    var bash_args = try std.json.parseFromSlice(std.json.Value, a, "{\"command\":\"echo direct\"}", .{});
    defer bash_args.deinit();
    const direct_bash = try nw.execBash(bash_args.value.object);
    defer a.free(direct_bash.output);
    try std.testing.expect(direct_bash.is_error);
    try std.testing.expect(std.mem.indexOf(u8, direct_bash.output, "is not allowed") != null);

    // Even with mutated allowlist, `buildChatRequestJson` with `enforceAccessMode` omits write tools.
    const gated_req = try buildChatRequestJson(a, nw.model, nw.worker_id, null, nw.allow.enforceAccessMode(nw.access_mode), &.{}, .{});
    defer a.free(gated_req);
    try std.testing.expect(std.mem.indexOf(u8, gated_req, "\"name\":\"edit_file\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, gated_req, "\"name\":\"bash\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, gated_req, "\"name\":\"read_file\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, gated_req, "\"name\":\"grep\"") != null);
}

// ── Wave 2 D1: Compactor, Context Accounting, Overflow Recovery, Anti-Thrash, Pause/Resume Tests ──

fn bindLoopbackListener() !struct { fd: posix.socket_t, port: u16, addr: posix.sockaddr.in } {
    const lfd_raw = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (lfd_raw < 0) return error.SocketFailed;
    const lfd: posix.socket_t = @intCast(lfd_raw);
    errdefer _ = std.c.close(lfd);
    const one: c_int = 1;
    _ = std.c.setsockopt(lfd, posix.SOL.SOCKET, posix.SO.REUSEADDR, @ptrCast(&one), @sizeOf(c_int));

    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = 0,
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.BindFailed;
    if (std.c.listen(lfd, 16) != 0) return error.ListenFailed;

    var bound_addr: posix.sockaddr.in = undefined;
    var bound_len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    if (std.c.getsockname(lfd, @ptrCast(&bound_addr), &bound_len) != 0) return error.GetSockNameFailed;
    return .{ .fd = lfd, .port = std.mem.bigToNative(u16, bound_addr.port), .addr = bound_addr };
}

fn wakeLoopbackListener(bound_addr: posix.sockaddr.in) void {
    const wake = std.c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (wake >= 0) {
        var wa = bound_addr;
        _ = std.c.connect(wake, @ptrCast(&wa), @sizeOf(posix.sockaddr.in));
        _ = std.c.close(wake);
    }
}

fn readHttpReqBuf(cfd: posix.fd_t, buf: []u8) ?struct { head: []const u8, body: []const u8 } {
    var total: usize = 0;
    while (total < buf.len) {
        const n = std.c.read(cfd, buf[total..].ptr, buf.len - total);
        if (n <= 0) break;
        total += @intCast(n);
        if (std.mem.indexOf(u8, buf[0..total], "\r\n\r\n")) |sep| {
            var cl: usize = 0;
            if (std.ascii.findIgnoreCase(buf[0..sep], "content-length:")) |ci| {
                const rest = buf[ci + "content-length:".len .. sep];
                const eol = std.mem.indexOf(u8, rest, "\r\n") orelse rest.len;
                cl = std.fmt.parseInt(usize, std.mem.trim(u8, rest[0..eol], " \t"), 10) catch 0;
            }
            if (total >= sep + 4 + cl) {
                return .{ .head = buf[0..sep], .body = buf[sep + 4 .. total] };
            }
        }
    }
    const sep = std.mem.indexOf(u8, buf[0..total], "\r\n\r\n") orelse return null;
    return .{ .head = buf[0..sep], .body = buf[sep + 4 .. total] };
}

fn sendJsonHttp(cfd: posix.fd_t, status_line: []const u8, body: []const u8) void {
    var hbuf: [256]u8 = undefined;
    const h = std.fmt.bufPrint(
        &hbuf,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status_line, body.len },
    ) catch return;
    _ = std.c.write(cfd, h.ptr, h.len);
    if (body.len > 0) _ = std.c.write(cfd, body.ptr, body.len);
}

fn sendSseChunk(cfd: posix.fd_t, data: []const u8) void {
    var hbuf: [32]u8 = undefined;
    const h = std.fmt.bufPrint(&hbuf, "{x}\r\n", .{data.len}) catch return;
    _ = std.c.write(cfd, h.ptr, h.len);
    if (data.len > 0) _ = std.c.write(cfd, data.ptr, data.len);
    _ = std.c.write(cfd, "\r\n", 2);
}

fn sendSseHead(cfd: posix.fd_t) void {
    const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    _ = std.c.write(cfd, hdr.ptr, hdr.len);
}

fn verifyToolCallPairingInRequest(a: std.mem.Allocator, req_body: []const u8) !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, req_body, .{});
    defer parsed.deinit();
    const msgs = parsed.value.object.get("messages").?.array.items;
    var i: usize = 0;
    while (i < msgs.len) {
        const m = msgs[i].object;
        const role = m.get("role").?.string;
        if (std.mem.eql(u8, role, "tool")) return error.OrphanToolMessage;
        if (std.mem.eql(u8, role, "assistant")) {
            if (m.get("tool_calls")) |tcv| if (tcv == .array and tcv.array.items.len > 0) {
                const n_calls = tcv.array.items.len;
                for (0..n_calls) |k| {
                    const expected_id = tcv.array.items[k].object.get("id").?.string;
                    if (i + 1 + k >= msgs.len) return error.MissingToolResponse;
                    const tm = msgs[i + 1 + k].object;
                    if (!std.mem.eql(u8, tm.get("role").?.string, "tool")) return error.SplitToolPair;
                    if (!std.mem.eql(u8, tm.get("tool_call_id").?.string, expected_id)) return error.MismatchedToolCallId;
                }
                i += 1 + n_calls;
                continue;
            };
        }
        i += 1;
    }
}

fn waitCompactionCount(tel: *Telemetry, io: std.Io, target: u32, timeout_ms: u64) u32 {
    const deadline_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds() +
        @as(i96, @intCast(timeout_ms)) * std.time.ns_per_ms;
    tel.mu.lockUncancelable(io);
    defer tel.mu.unlock(io);
    while (tel.compactions < target or tel.compacting) {
        const now_ns = std.Io.Timestamp.now(io, .awake).toNanoseconds();
        if (now_ns >= deadline_ns) break;
        const rem_ns = deadline_ns - now_ns;
        const rem_ms: i64 = @intCast(@max(@as(i96, 1), @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms)));
        tel.cv.waitTimeout(io, &tel.mu, .{
            .duration = .{ .raw = .fromMilliseconds(rem_ms), .clock = .awake },
        }) catch {};
    }
    return tel.compactions;
}

test "mcp_native_worker: 90% auto-compaction, /v1/models max_model_len, fast-model resolver, tool-pair boundary, and manual requestCompact" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const sample = try std.fs.path.join(a, &.{ root_real, "app.py" });
    defer a.free(sample);
    try mcp_http.writeFileAtomic(a, io, sample, "def run():\n    return 42\n");

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockSrv = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        models_hits: std.atomic.Value(u32) = .init(0),
        stream_turns: std.atomic.Value(u32) = .init(0),
        compact_calls: std.atomic.Value(u32) = .init(0),
        compact_used_fast_model: std.atomic.Value(bool) = .init(false),
        compact_temp_and_off: std.atomic.Value(bool) = .init(false),
        turn4_saw_summary: std.atomic.Value(bool) = .init(false),
        turn4_preserved_brief: std.atomic.Value(bool) = .init(false),
        turn4_pairs_valid: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.startsWith(u8, req.head, "GET /v1/models ")) {
                    _ = self.models_hits.fetchAdd(1, .acq_rel);
                    sendJsonHttp(cfd, "200 OK", "{\"data\":[{\"id\":\"primary-70b\",\"loaded\":true,\"max_model_len\":1000}]}");
                    continue;
                }

                // Non-streaming compaction request (`"stream":false`).
                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    _ = self.compact_calls.fetchAdd(1, .acq_rel);
                    if (std.mem.indexOf(u8, req.body, "\"model\":\"fast-mini-4bpw\"") != null) {
                        self.compact_used_fast_model.store(true, .release);
                    }
                    if (std.mem.indexOf(u8, req.body, "\"temperature\":0.1") != null and
                        std.mem.indexOf(u8, req.body, "\"reasoning_effort\":\"none\"") != null and
                        std.mem.indexOf(u8, req.body, "\"max_tokens\":125") != null)
                    {
                        self.compact_temp_and_off.store(true, .release);
                    }
                    sendJsonHttp(
                        cfd,
                        "200 OK",
                        "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: inspect app.py\\n2. Files: None\\n3. Findings: run() returns 42\\n4. Next: report result\"}}]}",
                    );
                    continue;
                }

                const turn = self.stream_turns.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                switch (turn) {
                    0 => {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"app.py\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":300,\"completion_tokens\":20}}\n\n");
                    },
                    1 => {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_2\",\"function\":{\"name\":\"grep\",\"arguments\":\"{\\\"pattern\\\":\\\"42\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":600,\"completion_tokens\":20}}\n\n");
                    },
                    2 => {
                        // Crosses 90% threshold (920 / 1000 = 92%) -> triggers auto-compaction before turn 3!
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"tc_3\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"app.py\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":920,\"completion_tokens\":20}}\n\n");
                    },
                    else => {
                        if (std.mem.indexOf(u8, req.body, "<compaction_summary>") != null and
                            std.mem.indexOf(u8, req.body, "run() returns 42") != null)
                        {
                            self.turn4_saw_summary.store(true, .release);
                        }
                        if (std.mem.indexOf(u8, req.body, "ORIGINAL_TASK_BRIEF_ALPHA") != null) {
                            self.turn4_preserved_brief.store(true, .release);
                        }
                        if (verifyToolCallPairingInRequest(std.testing.allocator, req.body)) {
                            self.turn4_pairs_valid.store(true, .release);
                        } else |_| {}
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"compacted-turn-done\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":280,\"completion_tokens\":10}}\n\n");
                    },
                }
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockSrv = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockSrv.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const FastCtx = struct {
        fn resolve(_: *anyopaque, _: []const u8, out_buf: []u8) ?[]const u8 {
            const name = "fast-mini-4bpw";
            @memcpy(out_buf[0..name.len], name);
            return out_buf[0..name.len];
        }
    };
    var dummy_ctx: u8 = 0;

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "cmp1",
        .worker_name = "amber-fox-1",
        .cwd = root_real,
        .cwd_rel = "backend/api",
        .model = "primary-70b",
        .sushi_url = url,
        .initial_prompt = "ORIGINAL_TASK_BRIEF_ALPHA",
        .query_model_max_context = true,
        .compact_threshold_pct = 90,
        .fast_model_resolver = .{ .ctx = &dummy_ctx, .resolveFn = FastCtx.resolve },
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 5000));

    try std.testing.expectEqual(@as(u32, 1), mock.models_hits.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), mock.compact_calls.load(.acquire));
    try std.testing.expect(mock.compact_used_fast_model.load(.acquire));
    try std.testing.expect(mock.compact_temp_and_off.load(.acquire));
    try std.testing.expect(mock.turn4_saw_summary.load(.acquire));
    try std.testing.expect(mock.turn4_preserved_brief.load(.acquire));
    try std.testing.expect(mock.turn4_pairs_valid.load(.acquire));

    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u64, 1000), tel.max_context_tokens);
        try std.testing.expectEqual(@as(u32, 1), tel.compactions);
        try std.testing.expect(!tel.compacting);
        try std.testing.expectEqualStrings("fast-mini-4bpw", tel.lastCompactModelLocked());
        try std.testing.expectEqualStrings("backend/api", tel.cwdRelLocked());
        try std.testing.expectEqual(@as(u8, 28), tel.ctx_pct);
        try std.testing.expectEqualStrings("compacted-turn-done", tel.latest_assistant_text.items);
    }

    // Verify compaction log event exists in WorkerLog with structured metadata.
    const log_json = try tel.getLog().?.queryJsonWithLive(a, "cmp1", "amber-fox-1", .lifecycle, 0, 50, null);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"kind\":\"compaction\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"model_used\":\"fast-mini-4bpw\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"fallback\":false") != null);

    // Manual `requestCompact()` while `.idle` compacts in place without consuming an extra LLM turn!
    const turns_before_manual = mock.stream_turns.load(.acquire);
    nw.requestCompact();
    try std.testing.expectEqual(@as(u32, 2), waitCompactionCount(&tel, io, 2, 3000));
    try std.testing.expectEqual(turns_before_manual, mock.stream_turns.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(WorkerState.idle, tel.state);
        try std.testing.expectEqual(@as(u32, 2), tel.compactions);
    }
}

test "mcp_native_worker: HTTP 400 context overflow recovery compacts once and retries cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const sample = try std.fs.path.join(a, &.{ root_real, "notes.txt" });
    defer a.free(sample);
    try mcp_http.writeFileAtomic(a, io, sample, "some workspace content\n");

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const Mock400 = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        returned_400: std.atomic.Value(bool) = .init(false),
        compact_calls: std.atomic.Value(u32) = .init(0),
        stream_calls: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    _ = self.compact_calls.fetchAdd(1, .acq_rel);
                    // First compaction call simulates a model that refuses `reasoning_effort:"none"` ->
                    // compactor retries cleanly without `reasoning_effort`!
                    if (std.mem.indexOf(u8, req.body, "\"reasoning_effort\":\"none\"") != null) {
                        sendJsonHttp(cfd, "400 Bad Request", "{\"error\":{\"message\":\"reasoning_effort off is not supported by this model\"}}");
                    } else {
                        sendJsonHttp(cfd, "200 OK", "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: finish notes\\n2. Files: None\\n3. Findings: read notes.txt\\n4. Next: conclude\"}}]}");
                    }
                    continue;
                }

                const n = self.stream_calls.fetchAdd(1, .acq_rel);
                if (n == 0) {
                    sendSseHead(cfd);
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"notes.txt\\\"}\"}}]}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":200,\"completion_tokens\":10}}\n\n");
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                } else if (n == 1) {
                    // Simulate unexpected HTTP 400 context overflow on Turn 2!
                    self.returned_400.store(true, .release);
                    sendJsonHttp(cfd, "400 Bad Request", "{\"error\":{\"message\":\"prompt exceeds max_kv_tokens 1000\"}}");
                } else {
                    // Retried Turn 2 must include `<compaction_summary>`!
                    sendSseHead(cfd);
                    if (std.mem.indexOf(u8, req.body, "<compaction_summary>") != null) {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"recovered-from-400-ok\"}}]}\n\n");
                    } else {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"missing-summary\"}}]}\n\n");
                    }
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":150,\"completion_tokens\":8}}\n\n");
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                }
            }
        }
    };

    var mock: Mock400 = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, Mock400.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "ovf1",
        .worker_name = "cobalt-owl-2",
        .cwd = root_real,
        .model = "glm-always-think",
        .sushi_url = url,
        .initial_prompt = "Read notes.txt and summarize.",
        .max_context_tokens = 1000,
        .compact_threshold_pct = 90,
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 5000));
    try std.testing.expect(mock.returned_400.load(.acquire));
    // 2 compaction HTTP calls: 1st rejected `reasoning_effort:"none"`, 2nd retried without it and succeeded.
    try std.testing.expectEqual(@as(u32, 2), mock.compact_calls.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u32, 1), tel.compactions);
        try std.testing.expectEqualStrings("glm-always-think", tel.lastCompactModelLocked());
        try std.testing.expectEqualStrings("recovered-from-400-ok", tel.latest_assistant_text.items);
    }
}

test "mcp_native_worker: compaction timeout triggers deterministic fallback without wedging worker" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // Create a file with ~3 KB body so tool output is large enough to truncate deterministically.
    const big_file = try std.fs.path.join(a, &.{ root_real, "dump.log" });
    defer a.free(big_file);
    const big_body = try a.alloc(u8, 3000);
    defer a.free(big_body);
    @memset(big_body, 'L');
    try mcp_http.writeFileAtomic(a, io, big_file, big_body);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockTimeout = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        stream_turns: std.atomic.Value(u32) = .init(0),
        stalled_compact: std.atomic.Value(bool) = .init(false),
        saw_truncated_tool: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    // Stall longer than `compact_timeout_sec = 1` so RCVTIMEO fires, exiting promptly once peer closes!
                    self.stalled_compact.store(true, .release);
                    var waited_ms: usize = 0;
                    while (waited_ms < 2500 and !self.stop.load(.acquire)) : (waited_ms += 25) {
                        var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                        if (std.c.poll(&pfd, 1, 25) > 0 and (pfd[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) != 0) {
                            break;
                        }
                    }
                    continue;
                }

                const turn = self.stream_turns.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                switch (turn) {
                    0 => {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t1\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"dump.log\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":400,\"completion_tokens\":10}}\n\n");
                    },
                    1 => {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t2\",\"function\":{\"name\":\"grep\",\"arguments\":\"{\\\"pattern\\\":\\\"NOMATCH\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1500,\"completion_tokens\":10}}\n\n");
                    },
                    2 => {
                        // Crosses 90% of 2000 -> compaction fires, stalls, times out -> fallback truncates t1!
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t3\",\"function\":{\"name\":\"grep\",\"arguments\":\"{\\\"pattern\\\":\\\"NOMATCH\\\"}\"}}]}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1850,\"completion_tokens\":10}}\n\n");
                    },
                    else => {
                        if (std.mem.indexOf(u8, req.body, "compaction fallback: truncated") != null and
                            std.mem.indexOf(u8, req.body, "ORIGINAL_GOAL_TIMEOUT") != null)
                        {
                            self.saw_truncated_tool.store(true, .release);
                        }
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"survived-timeout-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":500,\"completion_tokens\":10}}\n\n");
                    },
                }
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockTimeout = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockTimeout.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "to1",
        .worker_name = "frost-jay-3",
        .cwd = root_real,
        .model = "primary-model",
        .sushi_url = url,
        .initial_prompt = "ORIGINAL_GOAL_TIMEOUT",
        .max_context_tokens = 2000,
        .compact_threshold_pct = 90,
        .compact_timeout_sec = 1,
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 8000));
    try std.testing.expect(mock.stalled_compact.load(.acquire));
    try std.testing.expect(mock.saw_truncated_tool.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u32, 1), tel.compactions);
        try std.testing.expectEqualStrings("survived-timeout-ok", tel.latest_assistant_text.items);
    }

    const log_json = try tel.getLog().?.queryJsonWithLive(a, "to1", "frost-jay-3", .lifecycle, 0, 50, null);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"kind\":\"compaction\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"fallback\":true") != null);
}

test "mcp_native_worker: anti-thrash guard posts @coordinator warning and pauses worker after 2 consecutive tight compactions" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);
    const sample = try std.fs.path.join(a, &.{ root_real, "data.txt" });
    defer a.free(sample);
    try mcp_http.writeFileAtomic(a, io, sample, "ok\n");

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockThrash = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        stream_turns: std.atomic.Value(u32) = .init(0),
        compact_calls: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    _ = self.compact_calls.fetchAdd(1, .acq_rel);
                    // Return a fairly verbose summary so compacted context remains >= 85% of the tiny 220-token window!
                    sendJsonHttp(
                        cfd,
                        "200 OK",
                        "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: keep checking data.txt thoroughly with all constraints preserved across turns. 2. Files: data.txt inspected repeatedly. 3. Findings: line 1 has ok and details remain large relative to the tiny context window budget. 4. Next: continue inspection.\"}}]}",
                    );
                    continue;
                }

                const turn = self.stream_turns.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                if (turn < 6) {
                    var chunk_buf: [256]u8 = undefined;
                    const c = std.fmt.bufPrint(
                        &chunk_buf,
                        "data: {{\"choices\":[{{\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"thr_{d}\",\"function\":{{\"name\":\"read_file\",\"arguments\":\"{{\\\"path\\\":\\\"data.txt\\\"}}\"}}}}]}}}}]}}\n\n",
                        .{turn},
                    ) catch unreachable;
                    sendSseChunk(cfd, c);
                    // Report 95% usage on every turn so consecutive compactions fire on back-to-back turns.
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":210,\"completion_tokens\":10}}\n\n");
                } else {
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":5}}\n\n");
                }
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockThrash = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockThrash.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const CaptureBoard = struct {
        mu: std.Io.Mutex = .init,
        posted: std.ArrayList(u8) = .empty,
        post_count: u32 = 0,

        fn post(raw: *anyopaque, alloc: std.mem.Allocator, agent: []const u8, text: []const u8, _: DeliveryMode) anyerror![]u8 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.mu.lockUncancelable(std.testing.io);
            defer self.mu.unlock(std.testing.io);
            self.post_count += 1;
            self.posted.clearRetainingCapacity();
            try self.posted.appendSlice(std.testing.allocator, text);
            return std.fmt.allocPrint(alloc, "{{\"seq\":1,\"agent\":{f}}}", .{json_text.Str{ .s = agent }});
        }

        fn read(_: *anyopaque, alloc: std.mem.Allocator, _: u64, _: usize) anyerror![]u8 {
            return alloc.dupe(u8, "{\"head\":0,\"messages\":[]}");
        }
    };
    var board: CaptureBoard = .{};
    defer board.posted.deinit(a);

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    // Small 220-token window + ~140-token system prompt + verbose summary => compacted context stays >= 85%!
    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "thr1",
        .worker_name = "jade-lynx-4",
        .cwd = root_real,
        .model = "tiny-ctx-model",
        .sushi_url = url,
        .system_prompt = "You are a diligent project-agnostic assistant working inside a constrained context window. Always preserve full factual accuracy across steps and inspect files carefully before reporting results.",
        .initial_prompt = "Read data.txt repeatedly until finished.",
        .max_context_tokens = 220,
        .compact_threshold_pct = 90,
        .board_hooks = .{ .ctx = &board, .postFn = CaptureBoard.post, .readFn = CaptureBoard.read },
    });
    defer nw.deinit();

    // Anti-thrash guard must pause the worker instead of looping forever!
    try std.testing.expectEqual(WorkerState.paused, waitTelNotRunning(&tel, io, 5000));
    try std.testing.expectEqual(@as(u32, 2), mock.compact_calls.load(.acquire));

    {
        board.mu.lockUncancelable(io);
        defer board.mu.unlock(io);
        try std.testing.expectEqual(@as(u32, 1), board.post_count);
        try std.testing.expect(std.mem.indexOf(u8, board.posted.items, "@coordinator") != null);
        // Must be 100% project-agnostic!
        try std.testing.expect(std.ascii.findIgnoreCase(board.posted.items, "sushi") == null);
        try std.testing.expect(std.ascii.findIgnoreCase(board.posted.items, "zig") == null);
    }

    const log_json = try tel.getLog().?.queryJsonWithLive(a, "thr1", "jade-lynx-4", .lifecycle, 0, 50, null);
    defer a.free(log_json);
    try std.testing.expect(std.mem.indexOf(u8, log_json, "\"kind\":\"compaction_thrash\"") != null);
}

test "mcp_native_worker: pause() mid-stream, @steer while paused, and resumePaused() preserve full conversation history" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockPause = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        calls: std.atomic.Value(u32) = .init(0),
        turn2_streaming: std.atomic.Value(bool) = .init(false),
        resumed_preserved_history: std.atomic.Value(bool) = .init(false),
        resumed_board_mention: std.atomic.Value(bool) = .init(false),
        resumed_from_idle_pause: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                const call = self.calls.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                switch (call) {
                    0 => {
                        // Turn 1 completes cleanly and leaves distinctive marker in assistant history.
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"TURN1_ASSISTANT_FACT_987\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":10}}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    },
                    1 => {
                        // Turn 2 stalls mid-stream so `pause()` cancels it in-flight without killing the worker.
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"halfway-before-pause\"}}]}\n\n");
                        self.turn2_streaming.store(true, .release);
                        var w: usize = 0;
                        while (w < 3000 and !self.stop.load(.acquire)) : (w += 10) {
                            var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                            if (std.c.poll(&pfd, 1, 10) > 0 and (pfd[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) != 0) {
                                break;
                            }
                        }
                    },
                    2 => {
                        // Turn 3 (after pause -> @steer -> resumePaused) MUST still see Turn 1's assistant fact AND the steer!
                        if (std.mem.indexOf(u8, req.body, "TURN1_ASSISTANT_FACT_987") != null and
                            std.mem.indexOf(u8, req.body, "STEER_WHILE_PAUSED_XYZ") != null)
                        {
                            self.resumed_preserved_history.store(true, .release);
                        }
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"resumed-with-steer-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":180,\"completion_tokens\":10}}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    },
                    3 => {
                        // Turn 4 drains the board mention queued while paused!
                        if (std.mem.indexOf(u8, req.body, "TURN1_ASSISTANT_FACT_987") != null and
                            std.mem.indexOf(u8, req.body, "BOARD_MENTION_WHILE_PAUSED") != null)
                        {
                            self.resumed_board_mention.store(true, .release);
                        }
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"resumed-with-board-mention-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":195,\"completion_tokens\":10}}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    },
                    else => {
                        // Turn 5 (after pause while idle -> resumePaused with empty queue).
                        if (std.mem.indexOf(u8, req.body, "TURN1_ASSISTANT_FACT_987") != null and
                            std.mem.indexOf(u8, req.body, "Resumed.") != null)
                        {
                            self.resumed_from_idle_pause.store(true, .release);
                        }
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"resumed-from-idle-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":210,\"completion_tokens\":8}}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    },
                }
            }
        }
    };

    var mock: MockPause = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockPause.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "pau1",
        .worker_name = "silver-otter-5",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "Start task step 1.",
    });
    defer nw.deinit();

    // 1. Wait for Turn 1 to finish cleanly to `.idle`.
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    // `resumePaused()` on a non-paused worker returns `false`.
    try std.testing.expect(!nw.resumePaused());

    // 2. Wake with follow-up (Turn 2), wait until mid-stream, then call `pause()`.
    const fu = try nw.followUp("Start step 2.");
    a.free(fu);
    for (0..300) |_| {
        if (mock.turn2_streaming.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(mock.turn2_streaming.load(.acquire));

    try std.testing.expect(nw.pause());
    try std.testing.expectEqual(WorkerState.paused, waitTelNotRunning(&tel, io, 3000));

    // 3. Deliver `@steer` + board mention while `.paused` -> stays `.paused` with messages queued.
    const st = try nw.steer("STEER_WHILE_PAUSED_XYZ");
    a.free(st);
    try std.testing.expectEqual(
        NativeWorker.DeliverOutcome.skipped,
        try nw.deliverBoardMessageWithSeqFiltered(10, 0, "skip-running-only", .auto, .only_running),
    );
    try std.testing.expectEqual(
        NativeWorker.DeliverOutcome.queued,
        try nw.deliverBoardMessageWithSeqFiltered(11, 0, "BOARD_MENTION_WHILE_PAUSED", .auto, .any),
    );
    try std.testing.expectEqual(@as(usize, 2), nw.queuedSteers());
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(WorkerState.paused, tel.state);
    }

    // 4. `resumePaused()` wakes the worker, drains queued steer + board mention, and preserves Turn 1 history!
    try std.testing.expect(nw.resumePaused());
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(mock.resumed_preserved_history.load(.acquire));
    try std.testing.expect(mock.resumed_board_mention.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqualStrings("resumed-with-board-mention-ok", tel.latest_assistant_text.items);
    }

    // 5. `pause()` while `.idle` transitions immediately to `.paused`; `resumePaused()` with empty queue resumes cleanly.
    try std.testing.expect(nw.pause());
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(WorkerState.paused, tel.state);
    }
    try std.testing.expect(nw.resumePaused());
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(mock.resumed_from_idle_pause.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqualStrings("resumed-from-idle-ok", tel.latest_assistant_text.items);
    }
}

test "mcp_native_worker: SSE usage omission falls back to conservative chars/3.5 context accounting" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockNoUsage = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                _ = readHttpReqBuf(cfd, &buf) orelse continue;

                // Deliberately omit `usage` from SSE stream.
                sendSseHead(cfd);
                sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"ok-no-usage\"}}]}\n\n");
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockNoUsage = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockNoUsage.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    // 700-byte prompt -> ~200 tokens alone plus system prompt -> ctx_pct clearly > 0 out of 1000!
    const long_prompt = try a.alloc(u8, 700);
    defer a.free(long_prompt);
    @memset(long_prompt, 'P');

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "nou1",
        .worker_name = "quiet-wren-6",
        .cwd = root_real,
        .model = "no-usage-model",
        .sushi_url = url,
        .initial_prompt = long_prompt,
        .max_context_tokens = 1000,
        .compact_threshold_pct = 90,
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expect(tel.context_tokens >= 200);
        try std.testing.expect(tel.ctx_pct >= 20);
        try std.testing.expectEqualStrings("ok-no-usage", tel.latest_assistant_text.items);
    }
}

test "mcp_native_worker: pause() cancels active bash subprocess, preserves tool-call pairing, and resumePaused() continues cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockBashPause = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        turn: std.atomic.Value(u32) = .init(0),
        resumed_pairs_valid: std.atomic.Value(bool) = .init(false),
        saw_second_tool_paused: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                const t = self.turn.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                if (t == 0) {
                    // Emit 2 tool calls: a slow `bash` sleep + a 2nd `read_file` to verify mid-batch pause pairing!
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"bp_1\",\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"sleep 10\\\"}\"}},{\"index\":1,\"id\":\"bp_2\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"missing.txt\\\"}\"}}]}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20}}\n\n");
                } else {
                    if (verifyToolCallPairingInRequest(std.testing.allocator, req.body)) {
                        self.resumed_pairs_valid.store(true, .release);
                    } else |_| {}
                    if (std.mem.indexOf(u8, req.body, "error: paused") != null) {
                        self.saw_second_tool_paused.store(true, .release);
                    }
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"bash-pause-resumed-ok\"}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":150,\"completion_tokens\":10}}\n\n");
                }
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockBashPause = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockBashPause.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "bp1",
        .worker_name = "brisk-badger-1",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "Run bash sleep.",
    });
    defer nw.deinit();

    // Wait until `active_tool == "bash"` is actually executing.
    var saw_bash = false;
    for (0..300) |_| {
        tel.mu.lockUncancelable(io);
        const is_bash = if (tel.active_tool) |at| std.mem.eql(u8, at, "bash") else false;
        tel.mu.unlock(io);
        if (is_bash) {
            saw_bash = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(saw_bash);

    const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    try std.testing.expect(nw.pause());
    try std.testing.expectEqual(WorkerState.paused, waitTelNotRunning(&tel, io, 3000));
    const pause_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms;
    // Must cancel `sleep 10` promptly (well under 3s) without killing the actor!
    try std.testing.expect(pause_ms < 3000);

    try std.testing.expect(nw.resumePaused());
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(mock.resumed_pairs_valid.load(.acquire));
    try std.testing.expect(mock.saw_second_tool_paused.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqualStrings("bash-pause-resumed-ok", tel.latest_assistant_text.items);
    }
}

test "mcp_native_worker: pause() immediately followed by resumePaused() never wedges in .paused or sets aborted" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockRace = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        calls: std.atomic.Value(u32) = .init(0),
        turn1_streaming: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                _ = readHttpReqBuf(cfd, &buf) orelse continue;

                const call = self.calls.fetchAdd(1, .acq_rel);
                sendSseHead(cfd);
                if (call == 0) {
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"mid-stream\"}}]}\n\n");
                    self.turn1_streaming.store(true, .release);
                    var w: usize = 0;
                    while (w < 3000 and !self.stop.load(.acquire)) : (w += 10) {
                        var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                        if (std.c.poll(&pfd, 1, 10) > 0 and (pfd[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) != 0) {
                            break;
                        }
                    }
                } else {
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"immediate-resume-ok\"}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":80,\"completion_tokens\":6}}\n\n");
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                }
            }
        }
    };

    var mock: MockRace = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockRace.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "pr1",
        .worker_name = "keen-kestrel-2",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "Do task.",
    });
    defer nw.deinit();

    for (0..300) |_| {
        if (mock.turn1_streaming.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(mock.turn1_streaming.load(.acquire));

    // Fire `pause()` immediately followed by `resumePaused()` with zero delay while Turn 1 is unwinding!
    try std.testing.expect(nw.pause());
    try std.testing.expect(nw.resumePaused());

    // Must settle cleanly to `.idle` (NOT wedged in `.paused`) with `aborted == false`!
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 4000));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expect(!tel.aborted);
        try std.testing.expectEqualStrings("immediate-resume-ok", tel.latest_assistant_text.items);
    }
}

test "mcp_native_worker: requestCompact() while .paused stays .paused, and pause() cancels in-flight idle requestCompact()" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockCompactCancel = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        stall_next_compact: std.atomic.Value(bool) = .init(false),
        compact_in_flight: std.atomic.Value(bool) = .init(false),
        compact_calls: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    _ = self.compact_calls.fetchAdd(1, .acq_rel);
                    if (self.stall_next_compact.load(.acquire)) {
                        self.compact_in_flight.store(true, .release);
                        var w: usize = 0;
                        while (w < 10_000 and !self.stop.load(.acquire)) : (w += 15) {
                            var pfd = [_]posix.pollfd{.{ .fd = cfd, .events = posix.POLL.IN, .revents = 0 }};
                            if (std.c.poll(&pfd, 1, 15) > 0 and (pfd[0].revents & (posix.POLL.IN | posix.POLL.HUP | posix.POLL.ERR)) != 0) {
                                break;
                            }
                        }
                        continue;
                    }
                    sendJsonHttp(cfd, "200 OK", "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: keep going\\n2. Files: None\\n3. Findings: ok\\n4. Next: resume\"}}]}");
                    continue;
                }

                sendSseHead(cfd);
                sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"turn-ok\"}}]}\n\n");
                sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":8}}\n\n");
                sendSseChunk(cfd, "data: [DONE]\n\n");
                sendSseChunk(cfd, "");
            }
        }
    };

    var mock: MockCompactCancel = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockCompactCancel.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "pc1",
        .worker_name = "lunar-llama-3",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "Step 1.",
        .max_context_tokens = 2000,
        .compact_timeout_sec = 10,
    });
    defer nw.deinit();

    // 1. Settle to `.idle`, then pause and call `requestCompact()` while `.paused` -> compacts & stays `.paused`.
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try std.testing.expect(nw.pause());
    nw.requestCompact();
    try std.testing.expectEqual(@as(u32, 1), waitCompactionCount(&tel, io, 1, 3000));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(WorkerState.paused, tel.state);
        try std.testing.expectEqual(@as(u32, 1), tel.compactions);
    }

    // 2. Resume to `.idle`, start a stalled idle `requestCompact()`, then call `pause()` -> cancels HTTP promptly!
    try std.testing.expect(nw.resumePaused());
    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));

    mock.stall_next_compact.store(true, .release);
    nw.requestCompact();
    for (0..300) |_| {
        if (mock.compact_in_flight.load(.acquire)) break;
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    try std.testing.expect(mock.compact_in_flight.load(.acquire));

    const t0_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds();
    try std.testing.expect(nw.pause());
    // Wait for `compacting == false` and `state == .paused`.
    var reached_paused = false;
    for (0..300) |_| {
        tel.mu.lockUncancelable(io);
        const done_c = !tel.compacting and tel.state == .paused;
        tel.mu.unlock(io);
        if (done_c) {
            reached_paused = true;
            break;
        }
        std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
    }
    const cancel_ms = std.Io.Timestamp.now(io, .awake).toMilliseconds() - t0_ms;
    try std.testing.expect(reached_paused);
    // Must cancel the 10s stalled compaction immediately (<2s), not wait for socket timeout!
    try std.testing.expect(cancel_ms < 2000);
}

test "mcp_native_worker: back-to-back HTTP 400 context overflow settles cleanly to error after exactly 1 retry" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const MockDouble400 = struct {
        lfd: posix.socket_t,
        stop: std.atomic.Value(bool) = .init(false),
        stream_400_count: std.atomic.Value(u32) = .init(0),
        compact_calls: std.atomic.Value(u32) = .init(0),
        turn1_done: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                const cfd = std.c.accept(self.lfd, null, null);
                if (cfd < 0) break;
                defer _ = std.c.close(cfd);

                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(cfd, &buf) orelse continue;

                if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                    _ = self.compact_calls.fetchAdd(1, .acq_rel);
                    sendJsonHttp(cfd, "200 OK", "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: retry\\n2. Files: None\\n3. Findings: compacted\\n4. Next: retry\"}}]}");
                    continue;
                }

                if (!self.turn1_done.swap(true, .acq_rel)) {
                    // Turn 1 succeeds so Turn 2 has history to compact.
                    sendSseHead(cfd);
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"turn-1-ok\"}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":8}}\n\n");
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                    continue;
                }

                // Every Turn 2 attempt returns HTTP 400 context overflow!
                _ = self.stream_400_count.fetchAdd(1, .acq_rel);
                sendJsonHttp(cfd, "400 Bad Request", "{\"error\":{\"message\":\"context_length_exceeded: prompt too long\"}}");
            }
        }
    };

    var mock: MockDouble400 = .{ .lfd = lis.fd };
    const srv_t = try std.Thread.spawn(.{}, MockDouble400.run, .{&mock});
    defer {
        mock.stop.store(true, .release);
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        srv_t.join();
    }

    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();

    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "d400",
        .worker_name = "maple-mink-4",
        .cwd = root_real,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "Step 1.",
        .max_context_tokens = 1000,
        .compact_threshold_pct = 90,
    });
    defer nw.deinit();

    try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    const fu = try nw.followUp("Step 2 triggers persistent 400.");
    a.free(fu);

    // Must compact ONCE, retry ONCE (2 total 400s), then settle cleanly to `.@"error"` (no infinite loop!).
    try std.testing.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel, io, 4000));
    try std.testing.expectEqual(@as(u32, 1), mock.compact_calls.load(.acquire));
    try std.testing.expectEqual(@as(u32, 2), mock.stream_400_count.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try std.testing.expectEqual(@as(u32, 1), tel.compactions);
        try std.testing.expect(tel.run_had_error);
    }
}

test "mcp_native_worker: thinking watchdog deduplicates nudges and preserves user steer order" {
    const t = std.testing;
    const a = t.allocator;
    var tel: Telemetry = .{ .allocator = a, .io = t.io, .state = .running };
    defer tel.deinit();
    var nw: NativeWorker = .{
        .allocator = a,
        .io = t.io,
        .tel = &tel,
        .worker_id = &.{},
        .worker_name = &.{},
        .cwd = &.{},
        .model = &.{},
        .sushi_url = &.{},
        .system_prompt_text = &.{},
        .allow = .{},
        .api_key = null,
        .thinking = null,
        .board_hooks = null,
        .max_turns = 8,
        .abort_pipe = .{ -1, -1 },
    };
    defer {
        while (nw.steer_queue.popFront()) |m| a.free(m.text);
        nw.steer_queue.deinit(a);
    }
    a.free(try nw.steer("first"));
    nw.enqueueWatchdogSoftNudge(32_000, 64_000);
    nw.enqueueWatchdogSoftNudge(32_001, 64_000);
    a.free(try nw.steer("last"));
    {
        nw.mailbox_mu.lockUncancelable(t.io);
        defer nw.mailbox_mu.unlock(t.io);
        try t.expectEqual(@as(u64, 3), nw.cmd_seq);
        try t.expectEqual(@as(usize, 3), nw.steer_queue.len);
        var it = nw.steer_queue.iterator();
        _ = it.next();
        const nudge = it.next().?;
        try t.expect(nudge.is_watchdog_nudge);
        try t.expectEqualStrings("You're thinking too much, act now!", nudge.text);
        nw.clearWatchdogNudgesLocked();
        try t.expectEqual(@as(usize, 2), nw.steer_queue.len);
        it = nw.steer_queue.iterator();
        try t.expectEqualStrings("first", it.next().?.text);
        try t.expectEqualStrings("last", it.next().?.text);
    }

    // Enqueueing soft nudges must be ignored when abort/pause is active, and pause() clears pending nudges.
    nw.enqueueWatchdogSoftNudge(32_000, 64_000);
    try t.expectEqual(@as(usize, 3), nw.queuedSteers());
    try t.expect(nw.pause());
    try t.expectEqual(@as(usize, 2), nw.queuedSteers());
    nw.enqueueWatchdogSoftNudge(32_000, 64_000);
    try t.expectEqual(@as(usize, 2), nw.queuedSteers());
}

test "mcp_native_worker: thinking watchdog halfway nudge, budget cap, error/exhaustion settlement, and 400 retry" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const prev_limit = worker_types.thinkingWatchdogChars().swap(20, .monotonic);
    defer worker_types.thinkingWatchdogChars().store(prev_limit, .monotonic);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_real = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_real);

    // 1. Halfway nudge delivers once without extending turn_budget, and at max_turns=1 settles cleanly
    //    to `.idle` without looping into a brand-new burst.
    {
        const lis = try bindLoopbackListener();
        defer _ = std.c.close(lis.fd);

        const MockHalfway = struct {
            lfd: posix.socket_t,
            stop: std.atomic.Value(bool) = .init(false),
            calls: std.atomic.Value(u32) = .init(0),
            saw_nudge_in_req2: std.atomic.Value(bool) = .init(false),

            fn run(self: *@This()) void {
                while (!self.stop.load(.acquire)) {
                    const cfd = std.c.accept(self.lfd, null, null);
                    if (cfd < 0) break;
                    defer _ = std.c.close(cfd);

                    var buf: [65536]u8 = undefined;
                    const req = readHttpReqBuf(cfd, &buf) orelse continue;
                    const call_no = self.calls.fetchAdd(1, .acq_rel) + 1;

                    if (call_no == 2 and std.mem.indexOf(u8, req.body, sse_client.WATCHDOG_SOFT_NUDGE_MSG) != null) {
                        self.saw_nudge_in_req2.store(true, .release);
                    }
                    sendSseHead(cfd);
                    if (call_no == 1) {
                        // 12 bytes >= 20/2 (10) -> queues soft nudge, < 20 -> does NOT cancel!
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"0123456789ab\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"turn-1-answer\"}}]}\n\n");
                    } else if (call_no == 2) {
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"turn-2-acted\"}}]}\n\n");
                    } else {
                        // Burst 2 (max_turns=1): 12 bytes >= 10 queues nudge on the final budget turn.
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"0123456789cd\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"single-turn-done\"}}]}\n\n");
                    }
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                }
            }
        };

        var mock: MockHalfway = .{ .lfd = lis.fd };
        const srv_t = try std.Thread.spawn(.{}, MockHalfway.run, .{&mock});
        defer {
            mock.stop.store(true, .release);
            _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
            wakeLoopbackListener(lis.addr);
            srv_t.join();
        }

        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
        defer a.free(url);

        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "wd1",
            .worker_name = "wd-halfway",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "Do task.",
            .max_turns = 4,
        });
        defer nw.deinit();

        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 4000));
        try std.testing.expectEqual(@as(u32, 2), mock.calls.load(.acquire));
        try std.testing.expect(mock.saw_nudge_in_req2.load(.acquire));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            // Auto-nudge MUST NOT extend turn_budget past max_turns (4).
            try std.testing.expectEqual(@as(u64, 4), tel.turn_budget);
            try std.testing.expectEqualStrings("turn-2-acted", tel.latest_assistant_text.items);
            var saw_nudge_ev = false;
            for (tel.recent_events.items) |ev| {
                if (std.mem.eql(u8, ev, "{\"type\":\"thinking_watchdog\",\"action\":\"nudge\"}")) saw_nudge_ev = true;
            }
            try std.testing.expect(saw_nudge_ev);
        }

        // Now verify max_turns=1 with 50% thinking nudge on turn 1 settles cleanly to `.idle` in 1 call (no infinite loop!).
        var tel2: Telemetry = .{ .allocator = a, .io = io };
        defer tel2.deinit();
        const nw2 = try NativeWorker.start(a, io, &tel2, .{
            .worker_id = "wd2",
            .worker_name = "wd-max1",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "One turn only.",
            .max_turns = 1,
        });
        defer nw2.deinit();

        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel2, io, 4000));
        try std.testing.expectEqual(@as(u32, 3), mock.calls.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), nw2.queuedSteers());
        {
            tel2.mu.lockUncancelable(io);
            defer tel2.mu.unlock(io);
            try std.testing.expectEqual(@as(u64, 1), tel2.turn_budget);
            try std.testing.expectEqual(@as(u64, 1), tel2.turns);
        }
    }

    // 2. Hard-cap exhaustion settles cleanly to `.idle` (never blocked by stale auto-nudge) and never duplicates
    //    the auto-nudge alongside WATCHDOG_RECOVERY_MSG.
    {
        const lis = try bindLoopbackListener();
        defer _ = std.c.close(lis.fd);

        const MockExhaust = struct {
            lfd: posix.socket_t,
            stop: std.atomic.Value(bool) = .init(false),
            calls: std.atomic.Value(u32) = .init(0),
            saw_nudge_text: std.atomic.Value(bool) = .init(false),
            saw_recovery_text: std.atomic.Value(bool) = .init(false),

            fn run(self: *@This()) void {
                while (!self.stop.load(.acquire)) {
                    const cfd = std.c.accept(self.lfd, null, null);
                    if (cfd < 0) break;
                    defer _ = std.c.close(cfd);

                    var buf: [65536]u8 = undefined;
                    const req = readHttpReqBuf(cfd, &buf) orelse continue;
                    _ = self.calls.fetchAdd(1, .acq_rel);
                    if (std.mem.indexOf(u8, req.body, sse_client.WATCHDOG_SOFT_NUDGE_MSG) != null) {
                        self.saw_nudge_text.store(true, .release);
                    }
                    if (std.mem.indexOf(u8, req.body, sut.WATCHDOG_RECOVERY_MSG) != null) {
                        self.saw_recovery_text.store(true, .release);
                    }
                    sendSseHead(cfd);
                    // First delta crosses 50% (12 >= 10 -> queues soft nudge); second crosses 100% (24 >= 20 -> trips hard cap!).
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"0123456789ab\"}}]}\n\n");
                    sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"cdefghijklmn\"}}]}\n\n");
                    sendSseChunk(cfd, "data: [DONE]\n\n");
                    sendSseChunk(cfd, "");
                }
            }
        };

        var mock: MockExhaust = .{ .lfd = lis.fd };
        const srv_t = try std.Thread.spawn(.{}, MockExhaust.run, .{&mock});
        defer {
            mock.stop.store(true, .release);
            _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
            wakeLoopbackListener(lis.addr);
            srv_t.join();
        }

        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
        defer a.free(url);

        var tel: Telemetry = .{ .allocator = a, .io = io };
        defer tel.deinit();

        const nw = try NativeWorker.start(a, io, &tel, .{
            .worker_id = "wd3",
            .worker_name = "wd-exhaust",
            .cwd = root_real,
            .model = "mock-model",
            .sushi_url = url,
            .initial_prompt = "Think forever.",
            .max_turns = 8,
        });
        defer nw.deinit();

        try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 4000));
        // 1 initial + MAX_WATCHDOG_RECOVERIES (2) = 3 attempts, then clean `.idle` settlement!
        try std.testing.expectEqual(@as(u32, MAX_WATCHDOG_RECOVERIES + 1), mock.calls.load(.acquire));
        try std.testing.expect(!mock.saw_nudge_text.load(.acquire));
        try std.testing.expect(mock.saw_recovery_text.load(.acquire));
        try std.testing.expectEqual(@as(usize, 0), nw.queuedSteers());
    }

    // 3. Stream error AFTER halfway nudge settles cleanly to `.@"error"` (never auto-restarted by stale nudge),
    //    and HTTP 400 context-overflow retry preserves `.max_thinking_chars` and soft-nudge callback.
    {
        const lis = try bindLoopbackListener();
        defer _ = std.c.close(lis.fd);

        const MockErrAndRetry = struct {
            lfd: posix.socket_t,
            stop: std.atomic.Value(bool) = .init(false),
            mode: std.atomic.Value(u32) = .init(0), // 0 = err-after-nudge, 1 = 400-then-retry-nudge
            stream_calls: std.atomic.Value(u32) = .init(0),
            saw_retry_nudge: std.atomic.Value(bool) = .init(false),

            fn run(self: *@This()) void {
                while (!self.stop.load(.acquire)) {
                    const cfd = std.c.accept(self.lfd, null, null);
                    if (cfd < 0) break;
                    defer _ = std.c.close(cfd);

                    var buf: [65536]u8 = undefined;
                    const req = readHttpReqBuf(cfd, &buf) orelse continue;

                    if (std.mem.indexOf(u8, req.body, "\"stream\":false") != null) {
                        sendJsonHttp(cfd, "200 OK", "{\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"1. Goal: retry\\n2. Files: None\\n3. Findings: compacted\\n4. Next: act\"}}]}");
                        continue;
                    }

                    const call = self.stream_calls.fetchAdd(1, .acq_rel) + 1;
                    if (self.mode.load(.acquire) == 0) {
                        // Send chunked SSE crossing 50% thinking, then close WITHOUT terminal 0-chunk -> BadHttpResponse!
                        sendSseHead(cfd);
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"0123456789ab\"}}]}\n\n");
                        continue;
                    }
                    // Mode 1: Call 1 succeeds so history can compact; Call 2 returns 400 overflow;
                    // Call 3 (overflow retry) crosses 50% thinking; Call 4 receives the nudge!
                    if (call == 2) {
                        sendSseHead(cfd);
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"seed-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    } else if (call == 3) {
                        sendJsonHttp(cfd, "400 Bad Request", "{\"error\":{\"message\":\"context_length_exceeded: prompt too long\"}}");
                    } else if (call == 4) {
                        sendSseHead(cfd);
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"reasoning\":\"0123456789ab\"}}]}\n\n");
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"retried-ok\"}}]}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    } else {
                        if (std.mem.indexOf(u8, req.body, sse_client.WATCHDOG_SOFT_NUDGE_MSG) != null) {
                            self.saw_retry_nudge.store(true, .release);
                        }
                        sendSseHead(cfd);
                        sendSseChunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"after-retry-nudge\"}}]}\n\n");
                        sendSseChunk(cfd, "data: [DONE]\n\n");
                        sendSseChunk(cfd, "");
                    }
                }
            }
        };

        var mock: MockErrAndRetry = .{ .lfd = lis.fd };
        const srv_t = try std.Thread.spawn(.{}, MockErrAndRetry.run, .{&mock});
        defer {
            mock.stop.store(true, .release);
            _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
            wakeLoopbackListener(lis.addr);
            srv_t.join();
        }

        const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
        defer a.free(url);

        // 3a: Stream error after halfway nudge MUST settle to `.@"error"` on call 1 (never restart).
        {
            var tel: Telemetry = .{ .allocator = a, .io = io };
            defer tel.deinit();
            const nw = try NativeWorker.start(a, io, &tel, .{
                .worker_id = "wd4",
                .worker_name = "wd-err",
                .cwd = root_real,
                .model = "mock-model",
                .sushi_url = url,
                .initial_prompt = "Fail mid-stream.",
                .max_turns = 4,
            });
            defer nw.deinit();
            try std.testing.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel, io, 4000));
            try std.testing.expectEqual(@as(u32, 1), mock.stream_calls.load(.acquire));
            try std.testing.expectEqual(@as(usize, 0), nw.queuedSteers());
        }

        // 3b: Context-overflow HTTP 400 retry preserves `.max_thinking_chars` and soft-nudge callback.
        mock.mode.store(1, .release);
        {
            var tel: Telemetry = .{ .allocator = a, .io = io };
            defer tel.deinit();
            const nw = try NativeWorker.start(a, io, &tel, .{
                .worker_id = "wd5",
                .worker_name = "wd-400",
                .cwd = root_real,
                .model = "mock-model",
                .sushi_url = url,
                .initial_prompt = "Seed turn.",
                .max_turns = 6,
                .max_context_tokens = 1000,
                .compact_threshold_pct = 90,
            });
            defer nw.deinit();
            try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 4000));
            a.free(try nw.followUp("Trigger overflow retry."));
            try std.testing.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 4000));
            try std.testing.expect(mock.saw_retry_nudge.load(.acquire));
        }
    }
}

test "native_worker: terminal SSE errors and cut tools settle without execution or history changes" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const Mock = struct {
        fd: posix.socket_t,
        clean: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            const responses = [_][]const u8{
                \\data: {"choices":[{"delta":{"content":"discard-this-text","tool_calls":[{"id":"discard-this-id","function":{"name":"read_file","arguments":"{}"}}]}}]}
                \\
                \\data: {"error":{"message":"generation interrupted"}}
                ,
                \\data: {"choices":[{"finish_reason":"error"}]}
                ,
                \\data: {"choices":[{"delta":{"tool_calls":[{"id":"discard-this-cut","function":{"name":"read_file","arguments":""}}]}}]}
                \\
                \\data: {"choices":[{"finish_reason":"stop","finish_details":{"type":"tool_call_cut","name":"read_file"}}]}
                ,
                \\data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}
                ,
            };
            for (responses, 0..) |response, i| {
                const fd = std.c.accept(self.fd, null, null);
                if (fd < 0) return;
                defer _ = std.c.close(fd);
                var buf: [65536]u8 = undefined;
                const req = readHttpReqBuf(fd, &buf) orelse return;
                if (i == responses.len - 1) self.clean.store(std.mem.indexOf(u8, req.body, "discard-this-") == null and
                    std.mem.indexOf(u8, req.body, "original-request") != null, .release);
                sendSseHead(fd);
                sendSseChunk(fd, response);
                sendSseChunk(fd, "\n\ndata: [DONE]\n\n");
                sendSseChunk(fd, "");
            }
        }
    };
    var mock: Mock = .{ .fd = lis.fd };
    const thread = try std.Thread.spawn(.{}, Mock.run, .{&mock});
    defer {
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        thread.join();
    }
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);
    var tel: Telemetry = .{ .allocator = a, .io = io };
    defer tel.deinit();
    const nw = try NativeWorker.start(a, io, &tel, .{
        .worker_id = "terminal",
        .worker_name = "terminal",
        .cwd = root,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "original-request",
    });
    defer nw.deinit();

    for ([_][]const u8{ "generation interrupted", "finish_reason=error", "read_file" }) |detail| {
        try t.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel, io, 3000));
        {
            tel.mu.lockUncancelable(io);
            defer tel.mu.unlock(io);
            try t.expectEqual(@as(u64, 0), tel.tool_calls);
            try t.expect(std.mem.indexOf(u8, tel.last_error orelse "", detail) != null);
        }
        a.free(try nw.followUp("retry"));
    }
    try t.expectEqual(WorkerState.idle, waitTelNotRunning(&tel, io, 3000));
    try t.expect(mock.clean.load(.acquire));
    {
        tel.mu.lockUncancelable(io);
        defer tel.mu.unlock(io);
        try t.expect(!tel.run_had_error);
        try t.expect(tel.last_error == null);
    }
}

test "mcp_native_worker: resuming after tool_call_cut clears last_error while unrecovered error preserves it" {
    const t = std.testing;
    const a = t.allocator;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    const lis = try bindLoopbackListener();
    defer _ = std.c.close(lis.fd);

    const Mock = struct {
        fd: posix.socket_t,

        fn run(self: *@This()) void {
            const responses = [_][]const u8{
                // Worker 1 (resumes via pause + resumePaused): hits cut read_file, then finishes cleanly.
                \\data: {"choices":[{"delta":{"tool_calls":[{"id":"c1","function":{"name":"read_file","arguments":""}}]}}]}
                \\
                \\data: {"choices":[{"finish_reason":"stop","finish_details":{"type":"tool_call_cut","name":"read_file"}}]}
                ,
                \\data: {"choices":[{"delta":{"content":"recovered cleanly"},"finish_reason":"stop"}]}
                ,
                // Worker 2 (unrecovered): hits cut read_file and is terminated without resuming.
                \\data: {"choices":[{"delta":{"tool_calls":[{"id":"c2","function":{"name":"read_file","arguments":""}}]}}]}
                \\
                \\data: {"choices":[{"finish_reason":"stop","finish_details":{"type":"tool_call_cut","name":"read_file"}}]}
                ,
            };
            for (responses) |response| {
                const fd = std.c.accept(self.fd, null, null);
                if (fd < 0) return;
                defer _ = std.c.close(fd);
                var buf: [65536]u8 = undefined;
                _ = readHttpReqBuf(fd, &buf) orelse return;
                sendSseHead(fd);
                sendSseChunk(fd, response);
                sendSseChunk(fd, "\n\ndata: [DONE]\n\n");
                sendSseChunk(fd, "");
            }
        }
    };
    var mock: Mock = .{ .fd = lis.fd };
    const thread = try std.Thread.spawn(.{}, Mock.run, .{&mock});
    defer {
        _ = std.c.shutdown(lis.fd, std.c.SHUT.RDWR);
        wakeLoopbackListener(lis.addr);
        thread.join();
    }
    const url = try std.fmt.allocPrint(a, "http://127.0.0.1:{d}", .{lis.port});
    defer a.free(url);

    // 1. Worker hits tool_call_cut, pauses, resumes, and succeeds -> last_error MUST be cleared.
    var tel1: Telemetry = .{ .allocator = a, .io = io };
    defer tel1.deinit();
    const nw1 = try NativeWorker.start(a, io, &tel1, .{
        .worker_id = "rec-1",
        .worker_name = "rec-1",
        .cwd = root,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "read file",
    });
    defer nw1.deinit();

    try t.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel1, io, 3000));
    {
        tel1.mu.lockUncancelable(io);
        defer tel1.mu.unlock(io);
        try t.expectEqualStrings("tool call cut before completion: read_file", tel1.last_error.?);
    }
    try t.expect(nw1.pause());
    try t.expect(nw1.resumePaused());
    try t.expectEqual(WorkerState.idle, waitTelNotRunning(&tel1, io, 3000));
    {
        tel1.mu.lockUncancelable(io);
        defer tel1.mu.unlock(io);
        try t.expect(!tel1.run_had_error);
        try t.expect(tel1.last_error == null);
    }

    // 2. Worker hits tool_call_cut and does NOT resume -> last_error stays visible in error and exited states.
    var tel2: Telemetry = .{ .allocator = a, .io = io };
    defer tel2.deinit();
    const nw2 = try NativeWorker.start(a, io, &tel2, .{
        .worker_id = "err-2",
        .worker_name = "err-2",
        .cwd = root,
        .model = "mock-model",
        .sushi_url = url,
        .initial_prompt = "read file",
    });
    defer nw2.deinit();

    try t.expectEqual(WorkerState.@"error", waitTelNotRunning(&tel2, io, 3000));
    {
        tel2.mu.lockUncancelable(io);
        defer tel2.mu.unlock(io);
        try t.expect(tel2.run_had_error);
        try t.expectEqualStrings("tool call cut before completion: read_file", tel2.last_error.?);
    }
    nw2.terminateAndJoin();
    {
        tel2.mu.lockUncancelable(io);
        defer tel2.mu.unlock(io);
        try t.expectEqual(WorkerState.exited, tel2.state);
        try t.expectEqualStrings("tool call cut before completion: read_file", tel2.last_error.?);
    }
}

test "NativeWorker.ControlState tagged union preserves compaction and dominates terminal states" {
    const t = std.testing;
    var cs: NativeWorker.ControlState = .{ .running = .{} };
    try t.expect(!cs.isTerminating());
    try t.expect(!cs.cancelsInflight());
    try t.expect(!cs.compactPending());

    cs.setCompactPending(true);
    try t.expect(cs.compactPending());
    cs = .{ .pausing = .{ .compact_pending = cs.compactPending() } };
    try t.expect(cs.isPauseRequested());
    try t.expect(cs.isPausedOrPausing());
    try t.expect(cs.cancelsInflight());
    try t.expect(cs.consumeCompactPending());
    try t.expect(!cs.compactPending());

    cs = .{ .resuming = .{ .compact_pending = true } };
    try t.expect(!cs.cancelsInflight());
    cs.clearResuming();
    try t.expect(cs == .running);
    try t.expect(cs.compactPending());

    cs = .aborting;
    try t.expect(cs.isAborting());
    try t.expect(cs.isAbortedOrTerminating());
    try t.expect(cs.cancelsInflight());
    cs.setCompactPending(true);
    try t.expect(!cs.compactPending());

    cs = .terminating;
    try t.expect(cs.isTerminating());
    try t.expect(cs.isAbortedOrTerminating());
    try t.expect(cs.cancelsInflight());
    cs.setCompactPending(true);
    try t.expect(!cs.compactPending());
}

fn createReproWorker(a: std.mem.Allocator, tel: *Telemetry, id: []const u8) !*NativeWorker {
    return NativeWorker.create(a, std.testing.io, tel, .{
        .worker_id = id,
        .worker_name = id,
        .cwd = ".",
        .model = "mock-model",
        .sushi_url = "http://127.0.0.1:1",
        .initial_prompt = "work",
    });
}

test "SH-02: softAbort on paused worker is not clobbered by resumePaused" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    const nw = try createReproWorker(t.allocator, &tel, "w-sh02a");
    defer nw.deinit();

    tel.state = .idle;
    try t.expect(nw.pause());
    try t.expectEqual(WorkerState.paused, tel.state);
    t.allocator.free(try nw.softAbort());
    try t.expect(nw.isAbortRequested());

    try t.expect(!nw.resumePaused());
    try t.expect(nw.isAbortRequested());
    try t.expectEqual(WorkerState.paused, tel.state);
    try t.expectEqual(NativeWorker.CancelReason.aborted, nw.classifyCancel(false));
}

test "SH-02: softAbort on running worker is not clobbered by pause" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    const nw = try createReproWorker(t.allocator, &tel, "w-sh02b");
    defer nw.deinit();

    tel.state = .running;
    t.allocator.free(try nw.softAbort());
    try t.expect(nw.isAbortRequested());

    try t.expect(!nw.pause());
    try t.expect(nw.isAbortRequested());
    try t.expectEqual(WorkerState.running, tel.state);
    try t.expectEqual(NativeWorker.CancelReason.aborted, nw.classifyCancel(false));
}

test "SH-02: requestCompact never clears a latched abort" {
    const t = std.testing;
    var tel: Telemetry = .{ .allocator = t.allocator, .io = t.io };
    defer tel.deinit();
    const nw = try createReproWorker(t.allocator, &tel, "w-sh02c");
    defer nw.deinit();

    tel.state = .running;
    t.allocator.free(try nw.softAbort());
    nw.requestCompact();
    try t.expect(nw.isAbortRequested());
    try t.expect(!nw.control.compactPending());
}
