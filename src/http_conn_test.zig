// Unit tests extracted from src/http_conn.zig.
const std = @import("std");
const http = @import("http.zig");
const http_head = @import("http_head.zig");
const ws_mod = @import("ws.zig");
const http_routes = @import("http_routes.zig");
const ByteBudget = @import("byte_budget.zig").ByteBudget;
const server_state = @import("server_state.zig");
const runtime_state = @import("runtime_state.zig");
const sut = @import("http_conn.zig");
const expectError = @import("test_expect.zig").expectError;
const testing = std.testing;
const ChunkDecoder = sut.ChunkDecoder;
const Conn = sut.Conn;
const MAX_HEAD_BYTES = sut.MAX_HEAD_BYTES;
const ModelRegistry = sut.ModelRegistry;
const ModelRoute = sut.ModelRoute;
const ReadOutcome = sut.ReadOutcome;
const RequestHead = sut.RequestHead;
const StreamHeartbeat = sut.StreamHeartbeat;
const TestWire = sut.TestWire;
const WsBridge = sut.WsBridge;
const allowedMethods = sut.allowedMethods;
const apiKeyGateApplies = sut.apiKeyGateApplies;
const clientFrame = sut.clientFrame;
const closeEmbeddedListener = sut.closeEmbeddedListener;
const crossOriginRefusedForPeer = sut.crossOriginRefusedForPeer;
const fillSocketNonBlocking = sut.fillSocketNonBlocking;
const headerValueSafe = sut.headerValueSafe;
const isStatusRoute = sut.isStatusRoute;
const isTextGenRoute = sut.isTextGenRoute;
const methodAllowed = sut.methodAllowed;
const nowMsMonotonic = sut.nowMsMonotonic;
const payloadTooLargeMessage = sut.payloadTooLargeMessage;
const queryParamValue = sut.queryParamValue;
const rawResponseFor = sut.rawResponseFor;
const readAllFromPair = sut.readAllFromPair;
const readBodyWithin = sut.readBodyWithin;
const readBodyWithinLimit = sut.readBodyWithinLimit;
const readChunkedRequest = sut.readChunkedRequest;
const readHeadWithin = sut.readHeadWithin;
const readRequestWithin = sut.readRequestWithin;
const requestAuthorized = sut.requestAuthorized;
const routeExists = sut.routeExists;
const routeRequestModel = sut.routeRequestModel;
const seedRequestBuf = sut.seedRequestBuf;
const sendChunkedJsonHeaders = sut.sendChunkedJsonHeaders;
const sendResponse = sut.sendResponse;
const sendResponseFramed = sut.sendResponseFramed;
const sendSseHeaders = sut.sendSseHeaders;
const startListener = sut.startListener;

test "routeRequestModel: exact id or registered path routes to entry, unknown names 404" {
    const t = std.testing;
    const reg = try ModelRegistry.init(t.allocator, t.io, null, 4, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("org/good", "/m/org/good", 1);
    // The exact path wins over another pack registered under the same basename.
    _ = try reg.registerStub("good", "/elsewhere/good", 1);
    // `--model` and `/v1/load-model` register a folder under its name.
    _ = try reg.registerStub("Pack", "/x/y/Pack", 1);
    _ = try reg.registerStub("home-pack", "/Users/t/.sushi/models/home-pack", 1);
    const home: ?[]const u8 = "/Users/t";

    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "org/good", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "/m/org/good", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "org/good" }, routeRequestModel(reg, "/m/org/good/", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "Pack" }, routeRequestModel(reg, "/x/y/Pack", home));
    // A folder no entry is at names none, whatever its name: another model answering would pass for it.
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/elsewhere/Pack", home));
    try t.expectEqualDeep(ModelRoute{ .entry = "home-pack" }, routeRequestModel(reg, "~/.sushi/models/home-pack", home));

    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/m/org/missing", home));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "~/.sushi/models/missing", home));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "~/.sushi/models/home-pack", null));
    try t.expectEqualDeep(ModelRoute.not_found_path, routeRequestModel(reg, "/", home));

    // Unknown plain or HF-style org/repo ids are rejected strictly rather than silently routed to default.
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "gpt-4", home));
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "org/unknown", home));
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "beamster/Pack", home));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "sushi", home));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "", home));
}

test "issue #1155: routeRequestModel routes alias, sushi, empty, and path to aliased launch model and 404s replaced folder id" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = buf[0..try tmp.dir.realPath(io, &buf)];
    const model_dir = try std.fmt.allocPrint(t.allocator, "{s}/beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", .{root});
    defer t.allocator.free(model_dir);

    const reg = try ModelRegistry.init(t.allocator, io, null, 4, 0, null);
    defer reg.deinit();
    const entry = try reg.registerLaunchFolderWithAlias(model_dir, "anthropic/claude-sonnet-4-5");
    try reg.setDefault(entry.id);

    try t.expectEqualDeep(ModelRoute{ .entry = "anthropic/claude-sonnet-4-5" }, routeRequestModel(reg, "anthropic/claude-sonnet-4-5", root));
    try t.expectEqualDeep(ModelRoute{ .entry = "anthropic/claude-sonnet-4-5" }, routeRequestModel(reg, model_dir, root));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "sushi", root));
    try t.expectEqualDeep(ModelRoute.default, routeRequestModel(reg, "", root));
    // Replaced folder/discovery IDs do not match once aliased.
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "Qwen3.8-Flash-Next-Sushi-STQ-4bpw", root));
    try t.expectEqualDeep(ModelRoute.not_found_id, routeRequestModel(reg, "beamster/Qwen3.8-Flash-Next-Sushi-STQ-4bpw", root));
}

test "allowedMethods names each route's methods, and HEAD rides GET" {
    const t = std.testing;
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/health").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/chat/completions").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/models/rescan").?);
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/v1/models/load-preview").?);
    try t.expectEqualStrings("GET, HEAD", allowedMethods("/v1/models/some-id").?);
    try t.expectEqualStrings("GET, HEAD, DELETE", allowedMethods("/v1/responses/resp_1").?);
    try t.expectEqualStrings("POST", allowedMethods("/v1/responses/compact").?);
    try t.expect(allowedMethods("/nope") == null);
    try t.expect(methodAllowed("GET, HEAD", "HEAD"));
    try t.expect(!methodAllowed("POST", "GET"));
    // Every served route has an Allow entry.
    for (http_routes.table) |r| if (r.match == .exact) try t.expect(allowedMethods(r.pattern) != null);
}

test "apiKeyGateApplies: strict removes exactly the loopback exemption" {
    // No key: fully open regardless of strictness or peer.
    try std.testing.expect(!apiKeyGateApplies(false, false, true));
    try std.testing.expect(!apiKeyGateApplies(false, true, false));
    // Key, default: loopback exempt, network gated.
    try std.testing.expect(!apiKeyGateApplies(true, false, true));
    try std.testing.expect(apiKeyGateApplies(true, false, false));
    // Key, strict: everyone gated.
    try std.testing.expect(apiKeyGateApplies(true, true, true));
    try std.testing.expect(apiKeyGateApplies(true, true, false));
}

test "requestAuthorized accepts Bearer, x-api-key, Basic, and query param" {
    // Bearer
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Bearer s3cret\r\n", "/v1/chat/completions"));
    // x-api-key (Anthropic)
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "x-api-key: s3cret\r\n", "/v1/messages"));
    // x-goog-api-key (Gemini)
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "x-goog-api-key: s3cret\r\n", "/v1beta/models/m:generateContent"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "X-Goog-Api-Key: s3cret\r\n", "/v1beta/models/m:streamGenerateContent?alt=sse"));
    // Basic — base64("user:s3cret") = "dXNlcjpzM2NyZXQ="
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Basic dXNlcjpzM2NyZXQ=\r\n", "/"));
    // Query param (browser fallback), including percent-encoded parameter names
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api_key=s3cret"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics?key=s3cret"));
    try std.testing.expectEqualStrings("s3cret", queryParamValue("/metrics?api%5Fkey=s3cret", "api_key").?);
    try std.testing.expectEqualStrings("s3cret", queryParamValue("/metrics?%6bey=s3cret", "key").?);
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api%5Fkey=s3cret"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics?%6bey=s3cret"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "", "/metrics.json?api%5Fkey=wrong"));

    // Wrong / missing key is rejected
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "Authorization: Bearer wrong\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "x-api-key: nope\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "x-goog-api-key: nope\r\n", "/v1beta/models/m:generateContent"));
    // RFC 7235: the auth scheme is case-insensitive.
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "authorization: bearer s3cret\r\n", "/v1/models"));
    try std.testing.expect(requestAuthorized("s3cret", null, false, false, false, false, "Authorization: BASIC dXNlcjpzM2NyZXQ=\r\n", "/"));
    try std.testing.expect(!requestAuthorized("s3cret", null, false, false, false, false, "", "/v1/models"));

    // No key configured ⇒ always authorized (open mode)
    try std.testing.expect(requestAuthorized(null, null, false, false, false, false, "", "/v1/chat/completions"));
}

test "requestAuthorized: --admin-key gates admin routes including loopback while keeping inference keyless" {
    const t = std.testing;
    // 1. --admin-key only (no --api-key): inference open, admin gated on BOTH loopback and non-loopback.
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/v1/chat/completions"));
    try t.expect(requestAuthorized(null, "adm-secret", false, true, false, false, "", "/v1/chat/completions"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/v1/models"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, false, "", "/props"));
    try t.expect(!requestAuthorized(null, "adm-secret", false, false, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized(null, "adm-secret", false, false, false, true, "Authorization: Bearer wrong\r\n", "/v1/downloads"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "Authorization: Bearer adm-secret\r\n", "/v1/downloads"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "x-api-key: adm-secret\r\n", "/v1/models/loop/download"));
    try t.expect(requestAuthorized(null, "adm-secret", false, false, false, true, "", "/v1/settings?api_key=adm-secret"));
    // Issue #1645: explicit --admin-key MUST NOT be bypassed on loopback even without --api-key-strict.
    try t.expect(!requestAuthorized(null, "adm-secret", false, true, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized(null, "adm-secret", false, true, false, true, "Authorization: Bearer wrong\r\n", "/v1/settings"));
    try t.expect(requestAuthorized(null, "adm-secret", false, true, false, true, "Authorization: Bearer adm-secret\r\n", "/v1/settings"));
    try t.expect(!requestAuthorized(null, "adm-secret", true, true, false, true, "", "/v1/settings"));
    try t.expect(requestAuthorized(null, "adm-secret", true, true, false, true, "Authorization: Bearer adm-secret\r\n", "/v1/settings"));
    // Under --api-key-strict with --admin-key only, inference still stays keyless.
    try t.expect(requestAuthorized(null, "adm-secret", true, true, false, false, "", "/v1/chat/completions"));

    // 2. Both --api-key and --admin-key: inference accepts either; admin requires --admin-key everywhere (incl. loopback).
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, false, "", "/v1/chat/completions"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, false, "Authorization: Bearer inf-key\r\n", "/v1/chat/completions"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, false, "Authorization: Bearer adm-key\r\n", "/v1/chat/completions"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, true, false, false, "", "/v1/chat/completions"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, true, "", "/v1/load-model"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, false, false, true, "Authorization: Bearer inf-key\r\n", "/v1/load-model"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, false, false, true, "Authorization: Bearer adm-key\r\n", "/v1/load-model"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, true, false, true, "", "/v1/load-model"));
    try t.expect(!requestAuthorized("inf-key", "adm-key", false, true, false, true, "Authorization: Bearer inf-key\r\n", "/v1/load-model"));
    try t.expect(requestAuthorized("inf-key", "adm-key", false, true, false, true, "Authorization: Bearer adm-key\r\n", "/v1/load-model"));

    // 3. --admin-key unset: existing default policy preserved (loopback exempt unless --api-key-strict).
    try t.expect(requestAuthorized(null, null, false, true, false, true, "", "/v1/settings"));
    try t.expect(requestAuthorized(null, null, false, false, false, true, "", "/v1/settings"));
    try t.expect(requestAuthorized("inf-key", null, false, true, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized("inf-key", null, true, true, false, true, "", "/v1/settings"));
    try t.expect(!requestAuthorized("inf-key", null, false, false, false, true, "", "/v1/settings"));
    try t.expect(requestAuthorized("inf-key", null, false, false, false, true, "Authorization: Bearer inf-key\r\n", "/v1/settings"));

    // 4. Exempt GET/HEAD with no body stays open regardless of keys or strictness.
    try t.expect(requestAuthorized("inf-key", "adm-key", true, false, true, false, "", "/health"));
    try t.expect(requestAuthorized("inf-key", "adm-key", true, false, true, false, "", "/settings"));
}

test "issue #1645: requestAuthorizedParsed enforces --admin-key on loopback and preserves unset default" {
    const t = std.testing;
    const no_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n");
    const wrong_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer wrong\r\n\r\n");
    const api_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer inf-key\r\n\r\n");
    const admin_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer adm-key\r\n\r\n");

    // --admin-key set: loopback admin requires adm-key (rejects missing, wrong, and --api-key).
    try t.expect(!sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, no_auth, "/v1/settings"));
    try t.expect(!sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, wrong_auth, "/v1/settings"));
    try t.expect(sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, admin_auth, "/v1/settings"));
    try t.expect(sut.requestAuthorizedParsed(null, "adm-key", false, false, false, true, admin_auth, "/v1/settings"));
    try t.expect(!sut.requestAuthorizedParsed("inf-key", "adm-key", false, true, false, true, api_auth, "/v1/settings"));
    try t.expect(sut.requestAuthorizedParsed("inf-key", "adm-key", false, true, false, true, admin_auth, "/v1/settings"));
    // Non-admin inference stays open on loopback when only --admin-key is set.
    try t.expect(sut.requestAuthorizedParsed(null, "adm-key", false, true, false, false, no_auth, "/v1/models"));

    // --admin-key unset: loopback stays exempt when strict=false.
    try t.expect(sut.requestAuthorizedParsed(null, null, false, true, false, true, no_auth, "/v1/settings"));
    try t.expect(sut.requestAuthorizedParsed("inf-key", null, false, true, false, true, no_auth, "/v1/settings"));
    try t.expect(!sut.requestAuthorizedParsed("inf-key", null, true, true, false, true, no_auth, "/v1/settings"));

    // Constant-time key comparison rejects length prefixes, extensions, and 1-bit flips.
    const prefix_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer adm-ke\r\n\r\n");
    const ext_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer adm-keyx\r\n\r\n");
    const bitflip_auth = try http_head.parse("GET /v1/settings HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer adm-kez\r\n\r\n");
    try t.expect(!sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, prefix_auth, "/v1/settings"));
    try t.expect(!sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, ext_auth, "/v1/settings"));
    try t.expect(!sut.requestAuthorizedParsed(null, "adm-key", false, true, false, true, bitflip_auth, "/v1/settings"));

    // Both --api-key and --admin-key: non-admin routes accept either key on remote/strict peers (no WebUI conflict).
    const models_no = try http_head.parse("GET /v1/models HTTP/1.1\r\nHost: 192.0.2.1:12345\r\n\r\n");
    const models_api = try http_head.parse("GET /v1/models HTTP/1.1\r\nHost: 192.0.2.1:12345\r\nAuthorization: Bearer inf-key\r\n\r\n");
    const models_adm = try http_head.parse("GET /v1/models HTTP/1.1\r\nHost: 192.0.2.1:12345\r\nAuthorization: Bearer adm-key\r\n\r\n");
    for ([_]bool{ false, true }) |strict| {
        const peer_lb = strict; // remote when !strict, loopback when strict
        try t.expect(!sut.requestAuthorizedParsed("inf-key", "adm-key", strict, peer_lb, false, false, models_no, "/v1/models"));
        try t.expect(sut.requestAuthorizedParsed("inf-key", "adm-key", strict, peer_lb, false, false, models_api, "/v1/models"));
        try t.expect(sut.requestAuthorizedParsed("inf-key", "adm-key", strict, peer_lb, false, false, models_adm, "/v1/models"));
    }
}

test "routeExists answers endpoint existence without consulting the model" {
    // Whether a path EXISTS has nothing to do with which models are loaded, but
    // model resolution runs ahead of dispatch — so on a headless boot (`--serve
    // --model-dir`, no `--model`, how the app always launches) an unknown path
    // never reached the 404 branch and came back 503 "No default model
    // configured". Any client that maps endpoints by probing them then concludes
    // the server implements EVERYTHING (llmprobe: "server answers unknown paths
    // with HTTP 503" → every surface scored absent, live 2026-07-25).
    try std.testing.expect(routeExists("/v1/chat/completions"));
    try std.testing.expect(!routeExists("/v1/embeddings")); // not served: an unknown path
    try std.testing.expect(routeExists("/health"));
    try std.testing.expect(routeExists("/downloads") and routeExists("/v1/downloads") and routeExists("/v1/downloads/cancel"));
    // `/v1/responses/{id}` is served by prefix, not by an exact literal.
    try std.testing.expect(routeExists("/v1/responses/resp_abc123"));
    try std.testing.expect(routeExists("/v1/responses/compact"));

    try std.testing.expect(!routeExists("/v1/__llmprobe_no_such_endpoint__"));
    try std.testing.expect(!routeExists("/v1/audio/transcriptions")); // real OpenAI route we don't serve
    try std.testing.expect(!routeExists("/v1/images/generations")); // media generation left this build
    try std.testing.expect(!routeExists("/nope"));
    try std.testing.expect(!routeExists(""));
}

const WsConnT = ws_mod.WsConn(Conn);

test "Conn.peerClosed: alive socket returns false, closed peer returns true" {
    // Create a connected socket pair (AF_UNIX SOCK_STREAM via socketpair).
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    const rc = std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv);
    try testing.expect(rc == 0);

    const server_fd = sv[0];
    const client_fd = sv[1];

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = server_fd, .address = undefined } }, testing.io);

    // Healthy connection: no data pending, no FIN → peerClosed returns false.
    try testing.expect(!conn.peerClosed());

    // Client closes its side → server should observe FIN/HUP.
    _ = std.c.close(client_fd);

    // socketpair() returns connected sockets in the kernel; close-of-peer
    // is observable immediately on the other side without delay.
    const closed = conn.peerClosed();
    _ = std.c.close(server_fd);
    try testing.expect(closed);
    try testing.expect(conn.peer_gone);
}

fn tcpLoopbackPairForTest() !struct { server_fd: std.posix.fd_t, client_fd: std.posix.fd_t } {
    var listener = try startListener("127.0.0.1", 0);
    defer listener.deinit(testing.io);
    const client_stream = try listener.socket.address.connect(testing.io, .{ .mode = .stream });
    const client_fd = client_stream.socket.handle;
    errdefer _ = std.c.close(client_fd);
    const accepted = std.c.accept(listener.socket.handle, null, null);
    if (accepted < 0) return error.AcceptFailed;
    return .{ .server_fd = accepted, .client_fd = client_fd };
}

fn waitUntilReadableForTest(fd: std.posix.fd_t, timeout_ms: i32) bool {
    var fds = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
    return (std.posix.poll(&fds, timeout_ms) catch 0) > 0;
}

test "M-34: Conn.peerClosed distinguishes AF_UNIX shutdown(SHUT_WR) from close()" {
    // 1. Non-streaming half-close stays open (peerClosed == false), then full close returns true.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[0]);
        var client_open = true;
        defer if (client_open) {
            _ = std.c.close(sv[1]);
        };

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.peerClosed());

        // Server can still deliver a full response to the half-closed client.
        try conn.writeAll("ok");
        var buf: [8]u8 = undefined;
        const n = std.c.recv(sv[1], &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, 2), n);
        try testing.expectEqualStrings("ok", buf[0..2]);

        _ = std.c.close(sv[1]);
        client_open = false;
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }

    // 2. Gemini SSE (sse_comments_ok == false) never emits ":\n\n" on AF_UNIX shutdown(SHUT_WR).
    {
        var sv: [2]std.posix.fd_t = undefined;
        try testing.expect(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
        conn.wire_mode = .{ .sse = .{ .comments_ok = false } };
        _ = std.posix.system.shutdown(sv[1], std.posix.SHUT.WR);
        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.fin_probed);
        _ = std.c.close(sv[0]);

        var buf: [16]u8 = undefined;
        try testing.expectEqual(@as(usize, 0), readAllFromPair(sv[1], &buf).len);
    }
}

test "M-34: Conn.peerClosed on AF_INET TCP distinguishes shutdown(SHUT_WR) from close(fd) and RST" {
    // 1. Non-streaming TCP shutdown(SHUT_WR): peerClosed returns false and response delivers cleanly.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.peer_gone);
        try conn.writeAll("{\"ok\":true}");

        var buf: [64]u8 = undefined;
        const n = std.c.recv(pair.client_fd, &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, 11), n);
        try testing.expectEqualStrings("{\"ok\":true}", buf[0..11]);
    }

    // 2. Non-streaming TCP RST (SO_LINGER={1,0}): peerClosed returns true and latches peer_gone.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&linger), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
        // Must remain latched true on subsequent calls even though SO_ERROR clears on read.
        try testing.expect(conn.peerClosed());
    }

    // 3. SSE TCP shutdown(SHUT_WR): one-shot ":\n\n" probe is ACKed, peerClosed stays false, data flows.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .sse = .{} };
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(!conn.peer_gone);
        // Second call must not emit a duplicate probe.
        try testing.expect(!conn.peerClosed());

        try conn.writeAll("data: ok\n\n");
        var buf: [64]u8 = undefined;
        var got: usize = 0;
        while (got < ":\n\ndata: ok\n\n".len) {
            const n = std.c.recv(pair.client_fd, buf[got..].ptr, buf.len - got, 0);
            try testing.expect(n > 0);
            got += @intCast(n);
        }
        try testing.expectEqualStrings(":\n\ndata: ok\n\n", buf[0..got]);
    }

    // 4. SSE TCP clean close(fd): one-shot ":\n\n" probe triggers RST and detects disconnect on call 1.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .sse = .{} };
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(conn.peer_gone);
    }

    // 5. Gemini SSE (sse_comments_ok == false) TCP shutdown(SHUT_WR): never writes ":\n\n".
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .sse = .{ .comments_ok = false } };
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(!conn.fin_probed);
        try conn.writeAll("data: {}\n\n");
        _ = std.c.close(pair.server_fd);

        var buf: [64]u8 = undefined;
        const got = readAllFromPair(pair.client_fd, &buf);
        try testing.expectEqualStrings("data: {}\n\n", got);
    }

    // 6. D2-01: SSE FIN probe uses bounded backoff rather than latching permanently: a half-closed
    //    client that later closes its fd is caught on the next probe window.
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .sse = .{} };
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        // First probe is ACKed by the half-closed reader; immediate repeat does not re-probe.
        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        const first_next = conn.fin_probe_next_ms;
        try testing.expect(!conn.peerClosed());
        try testing.expectEqual(first_next, conn.fin_probe_next_ms);

        // Drain the first probe, then close the client socket completely.
        var drain: [16]u8 = undefined;
        try testing.expectEqual(@as(isize, 3), std.c.recv(pair.client_fd, &drain, drain.len, 0));
        _ = std.c.close(pair.client_fd);

        // Simulate elapsed backoff window: re-probe elicits RST and catches the close.
        conn.fin_probe_next_ms = nowMsMonotonic(testing.io);
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }

    // 7. D2-01 + D2-02: chunked JSON array stream probes FIN with valid JSON whitespace ("1\r\n \r\n").
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        defer _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .chunked_json = .{} };
        _ = std.posix.system.shutdown(pair.client_fd, std.posix.SHUT.WR);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(!conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(!conn.peer_gone);
        var buf: [32]u8 = undefined;
        const n = std.c.recv(pair.client_fd, &buf, buf.len, 0);
        try testing.expectEqual(@as(isize, "1\r\n \r\n".len), n);
        try testing.expectEqualStrings("1\r\n \r\n", buf[0..@intCast(n)]);
    }
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        conn.wire_mode = .{ .chunked_json = .{} };
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        try testing.expect(conn.peerClosed());
        try testing.expect(conn.fin_probed);
        try testing.expect(conn.peer_gone);
    }

    // 8. D2-01: Darwin TCP_CONNECTION_INFO (TCPS_CLOSED) detects RST even if SO_ERROR was already cleared.
    if (@import("builtin").os.tag == .macos) {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, testing.io);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const linger: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&linger), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);
        try testing.expect(waitUntilReadableForTest(pair.server_fd, 1000));

        // Consume and clear SO_ERROR before calling peerClosed().
        _ = Conn.socketError(pair.server_fd);
        try testing.expectEqual(@as(c_int, 0), Conn.socketError(pair.server_fd));
        try testing.expect(conn.peerClosed());
        try testing.expect(conn.peer_gone);
    }
}

/// Runs `Conn.close` after one response, with a peer that stays connected, and checks whether it
/// held the socket (`close_delimited`) or returned at once.
fn expectCloseWaitsForPeer(close_delimited: bool, stop_server: bool) !void {
    Conn.linger_ms = 20;
    defer Conn.linger_ms = Conn.LINGER_MS;
    const was_shutdown = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(was_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    var sv: [2]std.posix.fd_t = undefined;
    const AF_UNIX: c_uint = 1;
    const SOCK_STREAM: c_uint = 1;
    try testing.expect(std.c.socketpair(AF_UNIX, SOCK_STREAM, 0, &sv) == 0);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, testing.io);
    const tail: []const u8 = if (close_delimited) "data: [DONE]\n\n" else "{}";
    if (close_delimited) {
        try sendSseHeaders(&conn, "test", http.SSE_ALLOW_HEADERS_DEFAULT);
        try conn.writeAll(tail);
    } else {
        try sendResponseFramed(&conn, "200 OK", "application/json", tail);
    }

    var closed = std.atomic.Value(bool).init(false);
    const closer = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, done: *std.atomic.Value(bool)) void {
            c.close();
            done.store(true, .release);
        }
    }.run, .{ &conn, &closed });
    var client_open = true;
    defer closer.join();
    defer if (client_open) {
        _ = std.c.close(sv[1]);
    };

    // The reader gets the whole response and then EOF ...
    var buf: [2048]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(sv[1], &buf[got], buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    try testing.expect(std.mem.endsWith(u8, buf[0..got], tail));

    // ... a Content-Length body lingers only briefly, and only a close-delimited body keeps the server's end
    // open, so the kernel cannot reset a lagging reader. The held socket is watched for twice the linger; the
    // lingering one is given up to a second (the 5-minute close wait is what it must not take).
    var waited: u32 = 0;
    const watch_ms: u32 = if (close_delimited) @intCast(2 * Conn.linger_ms) else 1000;
    while (!closed.load(.acquire) and waited < watch_ms) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(1), .real) catch {};
    }
    try testing.expectEqual(!close_delimited, closed.load(.acquire));

    if (stop_server) {
        runtime_state.shared().shutdown_requested.store(true, .release);
        server_state.wakeShutdown();
        // A stray byte wakes the close's poll when no wake pipe is open yet.
        _ = std.c.send(sv[1], "x", 1, 0);
    } else {
        _ = std.c.close(sv[1]);
        client_open = false;
    }
    waited = 0;
    while (!closed.load(.acquire) and waited < 3000) : (waited += 1) {
        std.Io.sleep(testing.io, .fromMilliseconds(1), .real) catch {};
    }
    try testing.expect(closed.load(.acquire));
}

test "Conn.close keeps the socket until the peer hangs up, after a close-delimited body" {
    try expectCloseWaitsForPeer(true, false);
}

test "Conn.close lingers only briefly for the peer after a Content-Length response" {
    try expectCloseWaitsForPeer(false, false);
}

test "Conn.close stops waiting when the server shuts down" {
    try expectCloseWaitsForPeer(true, true);
}

test "StreamHeartbeat: a write resets the deadline, silence expires it" {
    var hb = StreamHeartbeat{ .last_write_ms = 1_000, .interval_ms = 5_000 };

    // Silent, but not yet for a full interval.
    try testing.expect(!hb.due(1_000));
    try testing.expect(!hb.due(5_999));
    // Exactly the interval is due (the client's clock is not ours to trust).
    try testing.expect(hb.due(6_000));
    try testing.expect(hb.due(60_000));

    // Any byte written to the socket pushes the deadline out.
    hb.noteWrite(60_000);
    try testing.expect(!hb.due(60_001));
    try testing.expect(hb.due(65_000));
}

test "StreamHeartbeat: buffered tokens do NOT reset the deadline" {
    // The regression this guards: the old code beat only when NO token was
    // available (`.idle`). A tool call buffers tokens continuously while
    // writing nothing, so token arrival must not be mistaken for liveness —
    // only `noteWrite` (bytes on the socket) counts.
    var hb = StreamHeartbeat{ .last_write_ms = 0, .interval_ms = 5_000 };
    var now: i64 = 0;
    // 300 tokens arrive over 30s. Not one is written out (buffered tool call).
    var i: usize = 0;
    while (i < 300) : (i += 1) now += 100;
    try testing.expectEqual(@as(i64, 30_000), now);
    try testing.expect(hb.due(now));
}

test "effort notice rides the response header and does not replace the answer" {
    var sv: [2]std.posix.fd_t = undefined;
    try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
    defer _ = std.c.close(sv[1]);
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
    const notice = "Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`";
    conn.effort_notice = notice;
    conn.effort_notice_json = ",\"effort_notice\":\"Qwen3.8-Flash-Next has no `high` effort; served at `xhigh`\"";
    try sendResponseFramed(&conn, "200 OK", "application/json", "{\"content\":\"page summary\"}");
    conn.close();
    var buf: [2048]u8 = undefined;
    var got: usize = 0;
    while (got < buf.len) {
        const n = std.c.recv(sv[1], buf[got..].ptr, buf.len - got, 0);
        if (n <= 0) break;
        got += @intCast(n);
    }
    const raw = buf[0..got];
    try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice: " ++ notice ++ "\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Effort-Notice\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"content\":\"page summary\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"effort_notice\":\"" ++ notice ++ "\"") != null);
}

test "served model rides X-Sushi-Model on 2xx JSON/SSE/chunked responses and rejects unsafe header bytes" {
    // 1. 200 JSON response carries X-Sushi-Model + CORS expose header.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B-A3B-Sushi-STQ-4bpw";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B-A3B-Sushi-STQ-4bpw\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 2. SSE headers carry X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "DeepSeek-V4.1-Flash";
        try sendSseHeaders(&conn, "chat", http.CORS_ALLOW_HEADERS);
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: DeepSeek-V4.1-Flash\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 3. Chunked JSON headers carry X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B";
        try sendChunkedJsonHeaders(&conn, "gemini", http.CORS_ALLOW_HEADERS);
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers: X-Sushi-Model\r\n") != null);
    }
    // 4. Non-2xx status and control characters never emit X-Sushi-Model.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "400 Bad Request", "application/json", "{\"error\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
    }
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.served_model = "bad\r\nInjected: yes";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Injected:") == null);
    }
    // 5. cors_restricted emits X-Sushi-Model without Access-Control-Expose-Headers.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.cors_restricted = true;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, raw, "Access-Control-Expose-Headers:") == null);
    }
    // 6. HEAD 2xx response carries X-Sushi-Model (matching GET metadata), while HEAD non-2xx and unsafe bytes omit it.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.wire_mode = .head_only;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "200 OK", "application/json", "{\"ok\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model: Qwen4-35B\r\n") != null);
        try std.testing.expect(std.mem.endsWith(u8, raw, "\r\n\r\n"));
    }
    {
        var sv: [2]std.posix.fd_t = undefined;
        try std.testing.expect(std.c.socketpair(1, 1, 0, &sv) == 0);
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, std.testing.io);
        conn.wire_mode = .head_only;
        conn.served_model = "Qwen4-35B";
        try sendResponseFramed(&conn, "404 Not Found", "application/json", "{\"error\":true}");
        var buf: [2048]u8 = undefined;
        const raw = try rawResponseFor(&conn, sv[1], &buf);
        try std.testing.expect(std.mem.indexOf(u8, raw, "X-Sushi-Model:") == null);
    }
}

test "isTextGenRoute covers exactly the guarded surfaces" {
    try std.testing.expect(isTextGenRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/completions"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/messages"));
    try std.testing.expect(isTextGenRoute("POST", "/v1/responses"));
    try std.testing.expect(isTextGenRoute("GET", "/v1/responses")); // WS upgrade
    try std.testing.expect(!isTextGenRoute("GET", "/v1/models"));
}

test "isStatusRoute: only /props reaches the shared release" {
    try std.testing.expect(isStatusRoute("GET", "/props"));
    // Generation is use.
    try std.testing.expect(!isStatusRoute("POST", "/v1/chat/completions"));
    try std.testing.expect(!isStatusRoute("POST", "/v1/completions"));
    // An explicit load is use — it is the whole point of the request.
    try std.testing.expect(!isStatusRoute("POST", "/v1/load-model"));
    // Method matters: the path alone is not the predicate.
    try std.testing.expect(!isStatusRoute("POST", "/props"));
}

test "the 413 names both counts it compared, and the setting that moves the limit" {
    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("Request body too large: 98 MB exceeds the 64 MB limit (server.max_request_mb)", payloadTooLargeMessage(&buf, 97 * 1024 * 1024 + 1, 64 * 1024 * 1024));
    try std.testing.expectEqualStrings("Request body too large: over the 64 MB limit (server.max_request_mb)", payloadTooLargeMessage(&buf, null, 64 * 1024 * 1024));
    // At the widest counts both still fit the 123 bytes a WebSocket close reason carries, so no 413 or 1009 is cut.
    var close: [123]u8 = undefined;
    const most = std.math.maxInt(usize);
    try std.testing.expect(std.mem.endsWith(u8, payloadTooLargeMessage(&close, most, most), "(server.max_request_mb)"));
    try std.testing.expect(std.mem.endsWith(u8, payloadTooLargeMessage(&close, null, most), "(server.max_request_mb)"));
}

test "startListener: a second bind on the same port is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var p: u16 = 23850;
    var a: std.Io.net.Server = undefined;
    var got = false;
    while (p < 23950) : (p += 1) {
        a = startListener("127.0.0.1", p) catch |e| switch (e) {
            error.AddressInUse => continue,
            else => return e,
        };
        got = true;
        break;
    }
    if (!got) return error.NoFreeTestPort;
    defer a.deinit(io);
    try expectError(error.AddressInUse, startListener("127.0.0.1", p));
}

test "one-shot listener reports its private ephemeral port" {
    var listener = try startListener("127.0.0.1", 0);
    defer listener.deinit(std.testing.io);
    try std.testing.expect(listener.socket.address.ip4.port != 0);
    try std.testing.expectEqualSlices(u8, &.{ 127, 0, 0, 1 }, &listener.socket.address.ip4.bytes);
}

test "one-shot shutdown closes an unaccepted connection before joining its client" {
    const Waiter = struct {
        fd: std.posix.socket_t,
        disconnected: bool = false,
        fn run(self: *@This()) void {
            var fds = [_]std.posix.pollfd{.{ .fd = self.fd, .events = std.posix.POLL.IN, .revents = 0 }};
            self.disconnected = (std.posix.poll(&fds, 500) catch 0) > 0;
        }
    };
    var listener = try startListener("127.0.0.1", 0);
    const client = try listener.socket.address.connect(std.testing.io, .{ .mode = .stream });
    defer client.close(std.testing.io);
    var waiter: Waiter = .{ .fd = client.socket.handle };
    const thread = try std.Thread.spawn(.{}, Waiter.run, .{&waiter});
    closeEmbeddedListener(std.testing.io, &listener, thread);
    try std.testing.expect(waiter.disconnected);
}

test "cross-origin policy: a foreign Origin is refused on the state-changing routes only" {
    const t = std.testing;
    const ws = "Upgrade: websocket\r\nConnection: Upgrade\r\n";
    const Case = struct { method: []const u8, path: []const u8, headers: []const u8, host: []const u8 = "127.0.0.1", refused: bool };
    for ([_]Case{
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Origin: null\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/rescan", .headers = "ORIGIN: http://127.0.0.1:12346\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/prefix-cache/clear", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/prefix-cache/clear", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/metrics/enable", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/downloads", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/downloads", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/downloads/cancel", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/download", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/check", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/models/loop/download", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/models/loop/check", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/slots/cancel", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "DELETE", .path = "/v1/responses/resp_abc", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/responses/compact", .headers = "Origin: http://evil.test\r\n", .refused = true },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses/resp_abc", .headers = "", .refused = false },
        .{ .method = "POST", .path = "/v1/responses/compact", .headers = "", .refused = false },
        .{ .method = "POST", .path = "/v1/slots/cancel", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/downloads", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/metrics/enable", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/models/rescan", .headers = "Origin: http://127.0.0.1:12345\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://127.0.0.1:12345\r\n", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        // DNS rebinding: a foreign name pointed at this Mac sends its own name as both Origin and Host.
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: evil.test:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/settings", .headers = "Origin: http://mac.example:12345\r\nHost: mac.example:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\nHost: localhost:12345\r\n", .host = "0.0.0.0", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12346\r\nHost: 192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 127.0.0.1:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test\r\nHost: 192.168.1.5:12345\r\n", .refused = true },
        .{ .method = "POST", .path = "/v1/unload-model", .headers = "Host: x\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws, .refused = false },
        // IPv6 wildcard (`::`, `[::]`) and explicit IPv6 bind hosts (D2-03).
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "[::]", .refused = false },
        .{ .method = "POST", .path = "/v1/settings", .headers = "Origin: http://[fe80::1]:12345\r\nHost: [fe80::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = ws ++ "Origin: http://[::1]:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://localhost:12345\r\nHost: localhost:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\nHost: 192.168.1.5:12345\r\n", .host = "::", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://192.168.1.5:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: [::1]:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\nHost: evil.test:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12346\r\nHost: [::1]:12345\r\n", .host = "::", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\nHost: [::1]evil.test\r\n", .host = "0.0.0.0", .refused = true },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "::1", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://[::1]:12345\r\n", .host = "[::1]", .refused = false },
        .{ .method = "POST", .path = "/v1/load-model", .headers = "Origin: http://evil.test:12345\r\n", .host = "::1", .refused = true },
        // The inference routes stay open to any page.
        .{ .method = "POST", .path = "/v1/chat/completions", .headers = "Origin: http://evil.test\r\n", .refused = false },
        .{ .method = "GET", .path = "/v1/responses", .headers = "Origin: http://evil.test\r\n", .refused = false },
    }) |c| try t.expectEqual(c.refused, crossOriginRefusedForPeer(c.method, c.path, c.headers, c.host, 12345, false, null));
}

test "cross-origin policy: SSH loopback port-forward allows exact Origin == http://Host and refuses cross-port CSRF" {
    const t = std.testing;
    const Case = struct {
        headers: []const u8,
        host: []const u8 = "127.0.0.1",
        peer_loopback: bool = true,
        refused: bool,
    };
    for ([_]Case{
        // SSH local port forwards (`ssh -L 12355:127.0.0.1:12345`): exact Host + Origin loopback match allowed.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = false },
        .{ .headers = "Host: localhost:12355\r\nOrigin: http://localhost:12355\r\n", .refused = false },
        .{ .headers = "Host: LOCALHOST:12355\r\nOrigin: http://localhost:12355\r\n", .refused = false },
        .{ .headers = "Host: [::1]:12355\r\nOrigin: http://[::1]:12355\r\n", .refused = false },
        // Implicit HTTP :80 port matching.
        .{ .headers = "Host: 127.0.0.1\r\nOrigin: http://127.0.0.1\r\n", .refused = false },
        .{ .headers = "Host: 127.0.0.1:80\r\nOrigin: http://127.0.0.1\r\n", .refused = false },
        .{ .headers = "Host: localhost\r\nOrigin: http://localhost\r\n", .refused = false },
        .{ .headers = "Host: [::1]\r\nOrigin: http://[::1]\r\n", .refused = false },
        // Also works when the server itself bound wildcard `0.0.0.0`.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .host = "0.0.0.0", .refused = false },
        // Security invariant: cross-port local CSRF MUST be refused.
        .{ .headers = "Host: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12345\r\nOrigin: http://localhost:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://localhost:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: https://127.0.0.1:12355\r\n", .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://evil.test:12355\r\n", .refused = true },
        .{ .headers = "Host: localhost.evil.test:12355\r\nOrigin: http://localhost.evil.test:12355\r\n", .refused = true },
        .{ .headers = "Origin: http://127.0.0.1:12355\r\n", .refused = true },
        // Duplicate Host header refused.
        .{ .headers = "Host: 127.0.0.1:12355\r\nHost: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .refused = true },
        // Security invariant: non-loopback peer spoofing loopback Host + Origin MUST be refused.
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: 127.0.0.1:12355\r\nOrigin: http://127.0.0.1:12355\r\n", .host = "0.0.0.0", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: localhost:12355\r\nOrigin: http://localhost:12355\r\n", .host = "0.0.0.0", .peer_loopback = false, .refused = true },
        .{ .headers = "Host: [::1]:12355\r\nOrigin: http://[::1]:12355\r\n", .host = "::", .peer_loopback = false, .refused = true },
    }) |c| {
        try t.expectEqual(c.refused, crossOriginRefusedForPeer("POST", "/v1/settings", c.headers, c.host, 12345, c.peer_loopback, null));
    }
}

test "cross-origin policy: wildcard bind allows own .local mDNS hostname and refuses foreign/rebound names" {
    const t = std.testing;
    const Case = struct {
        headers: []const u8,
        host: []const u8 = "0.0.0.0",
        port: u16 = 12345,
        own_local: ?[]const u8 = "msmax.local",
        refused: bool,
    };
    for ([_]Case{
        // Own .local hostname on IPv4/IPv6 wildcard bind (case-insensitive, port explicit or omitted on Host).
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: MSMAX.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://MSMAX.LOCAL:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local\r\nOrigin: http://msmax.local:12345\r\n", .refused = false },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "::", .refused = false },
        .{ .headers = "Host: msmax.local\r\nOrigin: http://msmax.local\r\n", .port = 80, .refused = false },
        // Security invariants: wrong .local, external DNS rebinding, port mismatch, non-wildcard bind, null own host MUST be refused.
        .{ .headers = "Host: other.local:12345\r\nOrigin: http://other.local:12345\r\n", .refused = true },
        .{ .headers = "Host: evil.com:12345\r\nOrigin: http://evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local.evil.com:12345\r\nOrigin: http://msmax.local.evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://evil.com:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12346\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12346\r\nOrigin: http://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: https://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Origin: http://msmax.local:12345\r\n", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "127.0.0.1", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .host = "192.168.1.42", .refused = true },
        .{ .headers = "Host: msmax.local:12345\r\nOrigin: http://msmax.local:12345\r\n", .own_local = null, .refused = true },
    }) |c| {
        try t.expectEqual(c.refused, crossOriginRefusedForPeer("POST", "/v1/load-model", c.headers, c.host, c.port, false, c.own_local));
    }
}

test "seedRequestBuf drops bytes past the allocation" {
    const buf = try std.testing.allocator.alloc(u8, 4);
    defer std.testing.allocator.free(buf);
    try std.testing.expectEqual(@as(usize, 4), seedRequestBuf(buf, "abcdefgh"));
    try std.testing.expectEqualStrings("abcd", buf);
    try std.testing.expectEqual(@as(usize, 2), seedRequestBuf(buf, "xy"));
}

/// Runs `readRequestWithin(limit_ms)` against a client that sends `sent`, then one byte per
/// `drip_ms` (0 = nothing more), and never finishes; true when the reader gave up on its own.
fn readerGivesUp(sent: []const u8, limit_ms: i64, drip_ms: u64) !bool {
    const t = std.testing;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expect(std.c.socketpair(1, 1, 0, &sv) == 0); // AF_UNIX, SOCK_STREAM
    // Wide enough that `sent` lands whole, so the first read can take more than the head.
    const wide: c_int = 256 * 1024;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    _ = std.c.send(sv[1], sent.ptr, sent.len, 0);

    var done = std.atomic.Value(bool).init(false);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, limit: i64, d: *std.atomic.Value(bool)) void {
            if (readRequestWithin(t.allocator, c, limit) catch null) |o| if (o == .request) t.allocator.free(o.request.buf);
            d.store(true, .release);
        }
    }.run, .{ &conn, limit_ms, &done });
    var waited: u64 = 0;
    while (!done.load(.acquire) and waited < 2000) : (waited += 10) {
        std.Io.sleep(t.io, .fromMilliseconds(10), .real) catch {};
        if (drip_ms > 0 and waited % drip_ms == 0) _ = std.c.send(sv[1], "x", 1, 0);
    }
    const gave_up = done.load(.acquire);
    _ = std.c.close(sv[1]);
    reader.join();
    return gave_up;
}

test "readRequest: a client that stalls its head or body, or drips its head, is dropped" {
    const head = "POST /v1/chat/completions HTTP/1.1\r\n";
    try std.testing.expect(try readerGivesUp(head, 40, 0));
    try std.testing.expect(try readerGivesUp(head, 60, 10));
    try std.testing.expect(try readerGivesUp(head ++ "Content-Length: 100\r\n\r\n{}", 40, 0));
}

test "readRequest: a body read past the reader's buffer and then stalled is dropped at the limit, by length or chunked" {
    const pad: [24_000]u8 = @splat('a');
    try std.testing.expect(try readerGivesUp("POST /v1/completions HTTP/1.1\r\nContent-Length: 40000\r\n\r\n" ++ pad, 40, 0));
    try std.testing.expect(try readerGivesUp("POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n9c40\r\n" ++ pad, 40, 0));
}

test "chunked decoder: any split of the bytes decodes the same body" {
    const t = std.testing;
    const wire = "5\r\nhello\r\n6;ext=1\r\n world\r\nA\r\n0123456789\r\n0\r\nX-Trailer: 1\r\n\r\n";
    var step: usize = 1;
    while (step <= wire.len) : (step += 1) {
        var d: ChunkDecoder = .{};
        var budget = ByteBudget.init(1024);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(t.allocator);
        var at: usize = 0;
        while (at < wire.len) : (at += step) _ = try d.feed(t.allocator, &out, wire[at..@min(wire.len, at + step)], &budget);
        try t.expectEqualStrings("hello world0123456789", out.items);
        try t.expect(d.state == .done);
    }
}

test "chunked decoder: a bad size, an over-cap body and a bare line are refused" {
    const t = std.testing;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    var roomy = ByteBudget.init(1024);
    var bad: ChunkDecoder = .{};
    try expectError(error.BadChunk, bad.feed(t.allocator, &out, "zz\r\nab\r\n", &roomy));
    var small = ByteBudget.init(8);
    var big: ChunkDecoder = .{};
    try expectError(error.TooLarge, big.feed(t.allocator, &out, "20\r\n" ++ "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" ++ "\r\n", &small));
    var stray: ChunkDecoder = .{};
    try expectError(error.BadChunk, stray.feed(t.allocator, &out, "1\r\nab\r\n", &roomy));
}

/// A client for the read tests: sends `sent` whole (a wide socket, so the first read can take past the head), then
/// drips, floods or stalls; the shutdown flag is set after `shutdown_after_ms`.
const ReadOpts = struct {
    sent: []const u8,
    /// Sent one byte per `drip_ms` after `sent`.
    drip: []const u8 = "",
    drip_ms: u64 = 0,
    limit_ms: i64,
    shutdown_after_ms: ?u64 = null,
    /// Sent forever after `sent` (and `drip`), as fast as the socket takes it.
    flood: ?[]const u8 = null,
    wait_ms: u64 = 2000,
    /// The WebSocket message cap `wsReadAgainst` reads with.
    ws_limit: usize = 1 << 20,
    /// The shutdown flag is set before the read starts, with every byte of `sent` already waiting.
    shutdown_first: bool = false,
    /// The client closes its side after `sent` and `drip`.
    half_close: bool = false,
    /// `WsConnT.frame_limit_ms` for `wsReadAgainst`.
    ws_frame_limit_ms: ?i64 = null,
};
const ReadResult = struct { returned: bool, ms: i64, outcome: ?std.meta.Tag(ReadOutcome), len: ?usize, reply: []u8, body: []u8 };

const FeedClient = struct {
    fd: std.posix.fd_t,
    o: ReadOpts,
    stop: *std.atomic.Value(bool),
    fn sendAllNb(fd: std.posix.fd_t, bytes: []const u8, stop: *std.atomic.Value(bool)) bool {
        var off: usize = 0;
        while (off < bytes.len) {
            if (stop.load(.acquire)) return false;
            const n = std.c.send(fd, bytes[off..].ptr, bytes.len - off, std.posix.MSG.DONTWAIT);
            if (n > 0) {
                off += @intCast(n);
                continue;
            }
            if (n < 0 and std.posix.errno(n) == .AGAIN) {
                std.Io.sleep(std.testing.io, .fromMilliseconds(1), .real) catch {};
                continue;
            }
            return false;
        }
        return true;
    }
    fn run(c: *FeedClient) void {
        if (!c.o.shutdown_first and !sendAllNb(c.fd, c.o.sent, c.stop)) return;
        for (c.o.drip) |b| {
            std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(c.o.drip_ms)), .real) catch {};
            if (!sendAllNb(c.fd, &.{b}, c.stop)) return;
        }
        if (c.o.half_close) _ = std.c.shutdown(c.fd, std.posix.SHUT.WR);
        if (c.o.flood) |f| {
            var block: [64 * 1024]u8 = undefined;
            var i: usize = 0;
            while (i + f.len <= block.len) : (i += f.len) @memcpy(block[i..][0..f.len], f);
            while (!c.stop.load(.acquire)) if (!sendAllNb(c.fd, block[0..i], c.stop)) return;
        }
    }
};

fn widePair() ![2]std.posix.fd_t {
    var sv: [2]std.posix.fd_t = undefined;
    if (std.c.socketpair(1, 1, 0, &sv) != 0) return error.SocketPairFailed;
    const wide: c_int = 256 * 1024;
    for (sv) |fd| {
        _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
        _ = std.c.setsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&wide), @sizeOf(c_int));
    }
    // The client's send gives up after 20 ms when the server stops reading (MSG_DONTWAIT alone can still block here).
    const send_limit: std.posix.timeval = .{ .sec = 0, .usec = 20_000 };
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.SNDTIMEO, std.mem.asBytes(&send_limit), @sizeOf(std.posix.timeval));
    return sv;
}

fn drainReply(a: std.mem.Allocator, fd: std.posix.fd_t) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.recv(fd, &buf, buf.len, std.posix.MSG.DONTWAIT);
        if (n <= 0) break;
        try out.appendSlice(a, buf[0..@intCast(n)]);
    }
    return out.toOwnedSlice(a);
}

/// `readRequestWithin(limit_ms)` against a client that sends `o.sent` whole (a wide socket, so the first read can take
/// past the head), then drips, floods or stalls; the shutdown flag set after `shutdown_after_ms`.
fn readAgainst(o: ReadOpts) !ReadResult {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    var stop = std.atomic.Value(bool).init(false);
    var client: FeedClient = .{ .fd = sv[1], .o = o, .stop = &stop };
    const State = struct {
        done: std.atomic.Value(bool) = .init(false),
        outcome: ?ReadOutcome = null,
        len: ?usize = null,
        body: []u8 = &.{},
        ms: i64 = 0,
    };
    var st: State = .{};
    if (o.shutdown_first) {
        _ = std.c.send(sv[1], o.sent.ptr, o.sent.len, 0);
        runtime_state.shared().shutdown_requested.store(true, .release);
    }
    const t0 = nowMsMonotonic(t.io);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, limit: i64, s: *State, start: i64) void {
            if (readRequestWithin(t.allocator, c, limit) catch null) |got| {
                s.outcome = got;
                if (got == .request) {
                    s.len = got.request.end;
                    s.body = t.allocator.dupe(u8, got.request.buf[got.request.header_end..got.request.end]) catch &.{};
                    t.allocator.free(got.request.buf);
                }
            }
            s.ms = nowMsMonotonic(t.io) - start;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, o.limit_ms, &st, t0 });
    const sender = try std.Thread.spawn(.{}, FeedClient.run, .{&client});
    var shut_at: i64 = 0;
    var waited: u64 = 0;
    while (!st.done.load(.acquire) and waited < o.wait_ms) : (waited += 5) {
        std.Io.sleep(t.io, .fromMilliseconds(5), .real) catch {};
        if (o.shutdown_after_ms) |s| if (waited >= s and shut_at == 0) {
            runtime_state.shared().shutdown_requested.store(true, .release);
            server_state.wakeShutdown();
            shut_at = nowMsMonotonic(t.io) - t0;
        };
    }
    const returned = st.done.load(.acquire);
    stop.store(true, .release);
    sender.join();
    const reply = try drainReply(t.allocator, sv[1]);
    _ = std.c.close(sv[1]);
    reader.join();
    runtime_state.shared().shutdown_requested.store(false, .release);
    server_state.drainShutdownWakeIfNotRequested();
    conn.close();
    return .{ .returned = returned, .ms = if (returned) st.ms - shut_at else -1, .outcome = if (st.outcome) |x| std.meta.activeTag(x) else null, .len = st.len, .reply = reply, .body = st.body };
}

fn freeRead(r: ReadResult) void {
    std.testing.allocator.free(r.reply);
    if (r.body.len > 0) std.testing.allocator.free(r.body);
}

/// `WsConnT.readMessage` in a loop (pings and pongs are messages) over a `Conn`, against a `ReadOpts` client.
const WsReadResult = struct { returned: bool, ms: i64, err: ?anyerror, messages: usize };

/// `readMessage` in a loop (pings and pongs are messages) until it fails, against a client that sends `o.sent` whole
/// and then stalls, drips or floods; the shutdown flag set after `shutdown_after_ms`.
fn wsReadAgainst(o: ReadOpts) !WsReadResult {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    var stop = std.atomic.Value(bool).init(false);
    var client: FeedClient = .{ .fd = sv[1], .o = o, .stop = &stop };
    const State = struct { done: std.atomic.Value(bool) = .init(false), err: ?anyerror = null, ms: i64 = 0, messages: usize = 0 };
    var st: State = .{};
    var limit = std.atomic.Value(usize).init(o.ws_limit);
    if (o.shutdown_first) {
        _ = std.c.send(sv[1], o.sent.ptr, o.sent.len, 0);
        runtime_state.shared().shutdown_requested.store(true, .release);
    }
    const t0 = nowMsMonotonic(t.io);
    const use_arena = o.sent.len >= (2 << 20);
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, lim: *std.atomic.Value(usize), frame_limit: ?i64, s: *State, start: i64, fast_arena: bool) void {
            var ws = WsConnT.init(c, lim);
            ws.frame_limit_ms = frame_limit;
            // Fast path: a >=2 MiB wire burst (e.g. 1 MiB message in 1-byte frames) would
            // otherwise hit the Debug GPA's per-alloc stack-trace capture 1M+ times.
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const ra = if (fast_arena) arena.allocator() else t.allocator;
            defer ws.deinit(ra);
            while (true) {
                const m = ws.readMessage(ra) catch |e| {
                    s.err = e;
                    break;
                };
                ra.free(m.payload);
                s.messages += 1;
            }
            s.ms = nowMsMonotonic(t.io) - start;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, &limit, o.ws_frame_limit_ms, &st, t0, use_arena });
    const sender = try std.Thread.spawn(.{}, FeedClient.run, .{&client});
    var shut_at: i64 = 0;
    var waited: u64 = 0;
    while (!st.done.load(.acquire) and waited < o.wait_ms) : (waited += 5) {
        std.Io.sleep(t.io, .fromMilliseconds(5), .real) catch {};
        if (o.shutdown_after_ms) |s| if (waited >= s and shut_at == 0) {
            runtime_state.shared().shutdown_requested.store(true, .release);
            server_state.wakeShutdown();
            shut_at = nowMsMonotonic(t.io) - t0;
        };
    }
    const returned = st.done.load(.acquire);
    stop.store(true, .release);
    sender.join();
    _ = std.c.close(sv[1]);
    reader.join();
    runtime_state.shared().shutdown_requested.store(false, .release);
    server_state.drainShutdownWakeIfNotRequested();
    conn.close();
    return .{ .returned = returned, .ms = if (returned) st.ms - shut_at else -1, .err = st.err, .messages = st.messages };
}

const chunked_head = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";

test "read: a shutdown answers a request still arriving with the shutdown error, never reads it on" {
    // The whole request is waiting: a reader that takes waiting bytes before the flag would read it to its end.
    const r = try readAgainst(.{ .sent = chunked_head ++ "4e20\r\n" ++ @as([20_000]u8, @splat('a')) ++ "\r\n0\r\n\r\n", .limit_ms = 30_000, .shutdown_first = true });
    defer freeRead(r);
    if (!r.returned or r.len != null or !std.mem.startsWith(u8, r.reply, "HTTP/1.1 503 ") or std.mem.indexOf(u8, r.reply, http.shutting_down_type) == null) {
        std.debug.print("a request waiting at a shutdown: returned={any} len={?d} reply '{s}'\n", .{ r.returned, r.len, r.reply[0..@min(r.reply.len, 120)] });
        return error.ReadOnPastShutdown;
    }
}

test "read: a chunked body of carriage returns alone stops at the request cap" {
    const previous = server_state.shared().max_request_bytes.swap(4096, .monotonic);
    defer server_state.shared().max_request_bytes.store(previous, .monotonic);
    const r = try readAgainst(.{ .sent = chunked_head, .flood = "\r", .limit_ms = 30_000, .wait_ms = 3000 });
    defer freeRead(r);
    if (!r.returned or r.len != null or !(std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ") or std.mem.startsWith(u8, r.reply, "HTTP/1.1 413 "))) {
        std.debug.print("a CR flood under a 4 KB cap: returned={any} reply '{s}'\n", .{ r.returned, r.reply[0..@min(r.reply.len, 60)] });
        return error.UncappedRead;
    }
}

test "ws: a shutdown ends a fragmented message whose empty continuation frames are already waiting" {
    const a = std.testing.allocator;
    var frames: std.ArrayList(u8) = .empty;
    defer frames.deinit(a);
    try frames.appendSlice(a, comptime clientFrame(0x01, "{"));
    for (0..1000) |_| try frames.appendSlice(a, comptime clientFrame(0x00, ""));
    try frames.appendSlice(a, comptime clientFrame(0x80, "}"));
    const r = try wsReadAgainst(.{ .sent = frames.items, .limit_ms = 0, .shutdown_first = true });
    if (!r.returned or r.messages != 0 or r.err == null or r.err.? != error.Shutdown) {
        std.debug.print("a fragmented message waiting at a shutdown: returned={any} messages={d} err={s}\n", .{ r.returned, r.messages, if (r.err) |e| @errorName(e) else "none" });
        return error.ReadOnPastShutdown;
    }
}

test "ws: empty continuation frames end at the framing allowance" {
    const r = try wsReadAgainst(.{ .sent = comptime clientFrame(0x01, "{"), .flood = comptime clientFrame(0x00, ""), .limit_ms = 0, .wait_ms = 3000, .ws_limit = 4096 });
    if (!r.returned or r.err == null or r.err.? != error.WsFraming) {
        std.debug.print("an empty-continuation flood under a 4 KB cap: returned={any} err={s}\n", .{ r.returned, if (r.err) |e| @errorName(e) else "none" });
        return error.UncappedMessage;
    }
}

test "Conn.read: a shutdown ends a read with bytes waiting, held by the reader or in the socket" {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    // The peer goes first, so the close does not wait for it.
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    const sent: [64]u8 = @splat('x');
    _ = std.c.send(sv[1], &sent, sent.len, 0);
    // The first read takes 8 bytes and leaves the rest held by the reader.
    var buf: [8]u8 = undefined;
    try t.expectEqual(@as(usize, 8), try conn.read(&buf, null));
    try t.expect(conn.reader().bufferedLen() > 0);
    runtime_state.shared().shutdown_requested.store(true, .release);
    defer runtime_state.shared().shutdown_requested.store(false, .release);
    try expectError(error.Shutdown, conn.read(&buf, null));
    // Bytes in the socket and none held.
    conn.reader().tossBuffered();
    _ = std.c.send(sv[1], &sent, sent.len, 0);
    try expectError(error.Shutdown, conn.read(&buf, 1000));
}

test "Conn.read: unbounded wait with wake pipe wakes immediately on shutdown" {
    const t = std.testing;
    try t.expect(server_state.ensureShutdownWake() >= 0);
    const prev = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(prev, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);

    const State = struct { err: ?anyerror = null, done: std.atomic.Value(bool) = .init(false) };
    var st: State = .{};
    const before = Conn.awaitingReaders();
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, s: *State) void {
            var b: [8]u8 = undefined;
            _ = c.read(&b, null) catch |e| {
                s.err = e;
            };
            s.done.store(true, .release);
        }
    }.run, .{ &conn, &st });
    var wait: @import("test_wait.zig").Bounded = .{ .what = "unbounded Conn.read to park" };
    while (Conn.awaitingReaders() <= before) try wait.tick();
    runtime_state.shared().shutdown_requested.store(true, .release);
    server_state.wakeShutdown();
    reader.join();
    try t.expect(st.done.load(.acquire));
    try t.expectEqual(@as(?anyerror, error.Shutdown), st.err);
}

test "read: a head over 16 KB is answered 431, never closed bare" {
    const r = try readAgainst(.{ .sent = "GET /health HTTP/1.1\r\nX-Pad: " ++ @as([17_000]u8, @splat('p')) ++ "\r\n\r\n", .limit_ms = 1000 });
    defer freeRead(r);
    if (r.outcome != .head_too_large or !std.mem.startsWith(u8, r.reply, "HTTP/1.1 431 Request Header Fields Too Large\r\n") or std.mem.indexOf(u8, r.reply, "16 KB") == null) {
        std.debug.print("a 17 KB head: outcome={?} {d}-byte answer '{s}'\n", .{ r.outcome, r.reply.len, r.reply[0..@min(r.reply.len, 80)] });
        return error.HeadOverLimitUnanswered;
    }
}

test "read: a body cut short by the client's EOF is dropped, by length or chunked, never routed truncated" {
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 100\r\n\r\n{\"model\":\"tiny\"}",
        chunked_head ++ "40\r\n{\"model\":\"tiny\"}",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 2000, .half_close = true });
        defer freeRead(r);
        if (!r.returned or r.outcome != .cut_short) {
            std.debug.print("EOF mid-body ({s}): returned={any} outcome={?} body='{s}'\n", .{ sent[0..20], r.returned, r.outcome, r.body });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a Content-Length the reader does not take whole (no space, a tab, junk, two values) is never routed with its body dropped" {
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length:16\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length:\t16\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 16\t\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1_6\r\n\r\n{\"model\":\"tiny\"}",
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 0\r\nContent-Length: 16\r\n\r\n{\"model\":\"tiny\"}",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        // The contract: routed with its whole body, or refused (400). Never routed with the body left behind.
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, "{\"model\":\"tiny\"}");
        const refused = r.outcome == .bad_framing and std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) {
            const hl = std.mem.indexOf(u8, sent, "Content-Length") orelse 0;
            std.debug.print("'{s}': outcome={s} routed body='{s}' ({d} B)\n", .{ sent[hl .. std.mem.indexOf(u8, sent, "\r\n\r\n") orelse sent.len], if (r.outcome) |x| @tagName(x) else "none", r.body, r.body.len });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

/// A request head of exactly `total` bytes: `line`, one pad header, the blank line.
fn headOfSize(a: std.mem.Allocator, line: []const u8, extra: []const u8, total: usize) ![]u8 {
    const fixed = line.len + "X-Pad: ".len + "\r\n".len + extra.len + "\r\n".len;
    const pad = total - fixed;
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, line);
    try out.appendSlice(a, "X-Pad: ");
    try out.appendNTimes(a, 'p', pad);
    try out.appendSlice(a, "\r\n");
    try out.appendSlice(a, extra);
    try out.appendSlice(a, "\r\n");
    std.debug.assert(out.items.len == total);
    return out.toOwnedSlice(a);
}

test "read: a HEAD refused by the reader (431, 413, 503 at a shutdown) carries no body" {
    const a = std.testing.allocator;
    var bad: usize = 0;
    const big = try headOfSize(a, "HEAD /health HTTP/1.1\r\n", "", 17_000);
    defer a.free(big);
    const previous = server_state.shared().max_request_bytes.swap(4096, .monotonic);
    defer server_state.shared().max_request_bytes.store(previous, .monotonic);
    for ([_]struct { what: []const u8, o: ReadOpts }{
        .{ .what = "431", .o = .{ .sent = big, .limit_ms = 1000 } },
        .{ .what = "413", .o = .{ .sent = "HEAD /v1/models HTTP/1.1\r\nContent-Length: 999999\r\n\r\n", .limit_ms = 1000 } },
        .{ .what = "503 shutdown", .o = .{ .sent = "HEAD /v1/models HTTP/1.1\r\nHost: x\r\n\r\n", .limit_ms = 1000, .shutdown_first = true } },
    }) |c| {
        const r = try readAgainst(c.o);
        defer freeRead(r);
        const body = http.responseBody(r.reply);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 ") or body.len != 0) {
            std.debug.print("HEAD {s}: outcome={s} {d}-byte body: '{s}'\n", .{ c.what, if (r.outcome) |x| @tagName(x) else "none", body.len, body[0..@min(body.len, 120)] });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "ws: a message of exactly the cap, its last fragment empty, is read, never refused as over it" {
    const a = std.testing.allocator;
    const pay: [4096]u8 = @splat('m');
    var bad: usize = 0;
    for ([_][]const []const u8{
        // 4096 bytes, then an empty final continuation.
        &.{ comptime clientFrame(0x01, &pay), comptime clientFrame(0x80, "") },
        // An empty first fragment, then 4096 bytes.
        &.{ comptime clientFrame(0x01, ""), comptime clientFrame(0x80, &pay) },
        // Control: 4096 bytes in two halves.
        &.{ comptime clientFrame(0x01, pay[0..2048]), comptime clientFrame(0x80, pay[2048..]) },
    }, 0..) |frames, i| {
        const sent = try std.mem.concat(a, u8, frames);
        defer a.free(sent);
        const r = try wsReadAgainst(.{ .sent = sent, .limit_ms = 0, .ws_limit = 4096, .half_close = true, .wait_ms = 2000 });
        if (r.messages != 1) {
            std.debug.print("ws exact-cap message {d}: messages={d} err={s}\n", .{ i, r.messages, if (r.err) |e| @errorName(e) else "none" });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: chunk-size lines (extensions) count toward the request cap, so raw bytes stop near it" {
    const a = std.testing.allocator;
    const previous = server_state.shared().max_request_bytes.swap(4096, .monotonic);
    defer server_state.shared().max_request_bytes.store(previous, .monotonic);
    // Each chunk: an 80-byte size line (1 data byte and an extension), its byte, CRLF: 85 raw bytes per decoded byte.
    const chunk = "1;" ++ @as([78]u8, @splat('e')) ++ "\r\nA\r\n";
    var sent: std.ArrayList(u8) = .empty;
    defer sent.deinit(a);
    try sent.appendSlice(a, chunked_head);
    // 200 decoded bytes, far under the 4 KB cap, in 17 KB of raw bytes: 4x the cap.
    for (0..200) |_| try sent.appendSlice(a, chunk);
    try sent.appendSlice(a, "0\r\n\r\n");
    const r = try readAgainst(.{ .sent = sent.items, .limit_ms = 1000 });
    defer freeRead(r);
    if (r.outcome == .request) {
        std.debug.print("chunk extensions: {d} raw bytes under a 4096 B cap routed as a request of {d} B (body {d} B)\n", .{ sent.items.len, r.len orelse 0, r.body.len });
        return error.RawBytesUncapped;
    }
}

fn statusLineOf(reply: []const u8) []const u8 {
    return reply[0..@min(reply.len, std.mem.indexOf(u8, reply, "\r\n") orelse reply.len)];
}

test "read: a field name with whitespace before its colon, a folded line or a bare LF is a 400, never a body dropped" {
    // RFC 9112 §5.1: whitespace between a field name and its colon MUST be a 400. §5.2: an obs-fold MUST be a 400 or
    // read as SP ("1 6" is then no number, a 400). §2.2: a bare LF may end a line (then Content-Length is 16) or be
    // refused. The contract of the h15-1 test: routed with its whole body, or refused 400; never routed with it dropped.
    const body = "{\"model\":\"tiny\"}";
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/load-model HTTP/1.1\r\nContent-Length : 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length\t: 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1\r\n 6\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nContent-Length: 1\r\n\t6\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nHost: x\nContent-Length: 16\r\n\r\n" ++ body,
        "POST /v1/load-model HTTP/1.1\r\nTransfer-Encoding : chunked\r\n\r\n10\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "POST /v1/load-model HTTP/1.1\r\nHost: x\nTransfer-Encoding: chunked\r\n\r\n10\r\n" ++ body ++ "\r\n0\r\n\r\n",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, body);
        const refused = std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) {
            const he = std.mem.indexOf(u8, sent, "\r\n\r\n").?;
            std.debug.print("head '{f}': outcome={s} routed body='{s}' ({d} B) reply='{s}'\n", .{ std.zig.fmtString(sent[30..he]), if (r.outcome) |x| @tagName(x) else "none", r.body, r.body.len, statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: Content-Length without space after colon is accepted and malformed Content-Length headers are 400, never dropped" {
    const body = "{\"model\":\"tiny2\"}";
    const ok = try readAgainst(.{
        .sent = "POST /v1/unload-model HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length:17\r\n\r\n" ++ body,
        .limit_ms = 500,
    });
    defer freeRead(ok);
    try std.testing.expect(ok.outcome == .request and std.mem.eql(u8, ok.body, body));
    var bad: usize = 0;
    for ([_][]const u8{
        "Content-Length : 17\r\n",
        "Content-Length\t:17\r\n",
        "Content-Length: 1\r\n 7\r\n",
        "X-A: b\nContent-Length: 17\r\n",
    }) |field| {
        const sent = try std.mem.concat(std.testing.allocator, u8, &.{ "POST /v1/unload-model HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n", field, "\r\n", body });
        defer std.testing.allocator.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        const whole = r.outcome == .request and std.mem.eql(u8, r.body, body);
        const refused = std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ");
        if (!whole and !refused) bad += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a chunk size is hex digits alone: a sign, an underscore or a negative zero is a 400" {
    // RFC 9112 §7.1: chunk-size = 1*HEXDIG. The sibling rule http_head took for Content-Length ("1_6" and "+16" are a
    // 400, its own test): Zig's parseInt also reads '+', '_' and "-0".
    const body = "{\"model\":\"tiny\"}";
    var bad: usize = 0;
    for ([_][]const u8{
        "+10\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "1_0\r\n" ++ body ++ "\r\n0\r\n\r\n",
        "10\r\n" ++ body ++ "\r\n-0\r\n\r\n",
        "10\r\n" ++ body ++ "\r\n+0\r\n\r\n",
        "0_10\r\n" ++ body ++ "\r\n0\r\n\r\n",
    }) |chunks| {
        const whole = try std.mem.concat(std.testing.allocator, u8, &.{ chunked_head, chunks });
        defer std.testing.allocator.free(whole);
        const r = try readAgainst(.{ .sent = whole, .limit_ms = 500 });
        defer freeRead(r);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ")) {
            std.debug.print("chunks '{f}': outcome={s} routed body='{s}' reply='{s}'\n", .{ std.zig.fmtString(chunks[0..@min(chunks.len, 8)]), if (r.outcome) |x| @tagName(x) else "none", r.body, statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a HEAD whose request line alone runs past 16 KB gets its 431 without a body" {
    // docs/server-http-apis.md: "a HEAD gets every refusal (431, 413, 501, 417, 400, the shutdown 503) without a body".
    const a = std.testing.allocator;
    const line = try std.mem.concat(a, u8, &.{ "HEAD /health?x=", &@as([17_000]u8, @splat('q')), " HTTP/1.1\r\n\r\n" });
    defer a.free(line);
    const r = try readAgainst(.{ .sent = line, .limit_ms = 1000 });
    defer freeRead(r);
    const body = http.responseBody(r.reply);
    if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 431 ") or body.len != 0) {
        std.debug.print("HEAD with a 17 KB target: outcome={s} reply='{s}' {d}-byte body: '{s}'\n", .{ if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply), body.len, body[0..@min(body.len, 120)] });
        return error.HeadBodySent;
    }
}

fn chunkedBodyOf(a: std.mem.Allocator, head: []const u8, payload: usize, chunk: usize) ![]u8 {
    var sent: std.ArrayList(u8) = .empty;
    errdefer sent.deinit(a);
    try sent.appendSlice(a, head);
    var left = payload;
    while (left > 0) {
        const n = @min(chunk, left);
        var size_buf: [20]u8 = undefined;
        try sent.appendSlice(a, try std.fmt.bufPrint(&size_buf, "{x}\r\n", .{n}));
        try sent.appendNTimes(a, 'b', n);
        try sent.appendSlice(a, "\r\n");
        left -= n;
    }
    try sent.appendSlice(a, "0\r\n\r\n");
    return sent.toOwnedSlice(a);
}

test "read: a chunked body of exactly the cap is read whatever its chunk size" {
    // docs/server-lifecycle.md: ByteBudget "charges decoded payload against the cap (a message of exactly the cap is
    // read)"; docs/server-http-apis.md: the cap includes "headers and the decoded chunked body". 1 MiB is the
    // smallest server.max_request_mb.
    const a = std.testing.allocator;
    const cap: usize = 1 << 20;
    const previous = server_state.shared().max_request_bytes.swap(cap, .monotonic);
    defer server_state.shared().max_request_bytes.store(previous, .monotonic);
    var bad: usize = 0;
    for ([_]usize{ 4096, 128, 64, 32, 16, 1 }) |chunk| {
        const sent = try chunkedBodyOf(a, chunked_head, cap - chunked_head.len, chunk);
        defer a.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 2000, .wait_ms = 10_000 });
        defer freeRead(r);
        if (r.outcome != .request or r.body.len != cap - chunked_head.len) {
            std.debug.print("exact-cap chunked body in {d}-byte chunks ({d} raw B): outcome={s} reply='{s}'\n", .{ chunk, sent.len, if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: a small chunked body in 1-byte chunks, far under the cap, is read" {
    // A 1 KiB body under a 4 KiB cap: the cap is on the decoded body (docs/server-http-apis.md).
    const a = std.testing.allocator;
    const previous = server_state.shared().max_request_bytes.swap(4096, .monotonic);
    defer server_state.shared().max_request_bytes.store(previous, .monotonic);
    var bad: usize = 0;
    for ([_]usize{ 1024, 2048 }) |n| {
        const sent = try chunkedBodyOf(a, chunked_head, n, 1);
        defer a.free(sent);
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 1000 });
        defer freeRead(r);
        if (r.outcome != .request or r.body.len != n) {
            std.debug.print("{d}-byte body in 1-byte chunks under a 4096 B cap: outcome={s} reply='{s}'\n", .{ n, if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

fn wsFragmentsOf(a: std.mem.Allocator, payload: usize, frag: usize) ![]u8 {
    const full = payload / frag;
    const rem = payload % frag;
    const full_hdr: usize = if (frag < 126) 6 else 8;
    const rem_hdr: usize = if (rem == 0) 0 else if (rem < 126) 6 else 8;
    const total = full * (full_hdr + frag) + rem_hdr + rem;
    const buf = try a.alloc(u8, total);
    errdefer a.free(buf);
    var pos: usize = 0;
    var left = payload;
    var first = true;
    while (left > 0) {
        const n = @min(frag, left);
        const fin: u8 = if (n == left) 0x80 else 0;
        const op: u8 = if (first) 0x01 else 0x00;
        first = false;
        if (n < 126) {
            @memcpy(buf[pos..][0..6], &[_]u8{ fin | op, 0x80 | @as(u8, @intCast(n)), 0, 0, 0, 0 });
            pos += 6;
        } else {
            @memcpy(buf[pos..][0..8], &[_]u8{ fin | op, 0x80 | 126, @as(u8, @intCast(n >> 8)), @as(u8, @intCast(n & 0xff)), 0, 0, 0, 0 });
            pos += 8;
        }
        @memset(buf[pos..][0..n], 'm');
        pos += n;
        left -= n;
    }
    return buf;
}

test "ws: a message of exactly the cap is read whatever its fragment size" {
    // docs/server-lifecycle.md: "a message of exactly the cap is read"; docs/server-http-apis.md: a WebSocket message
    // over the limit closes with 1009, so one at it must not.
    const cap: usize = 1 << 20;
    const Ctx = struct {
        frag: usize,
        bad: usize = 0,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .{};
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const wa = w_gpa.allocator();
            const sent = wsFragmentsOf(wa, cap, self.frag) catch |e| {
                self.err = e;
                return;
            };
            defer wa.free(sent);
            const r = wsReadAgainst(.{ .sent = sent, .limit_ms = 0, .ws_limit = cap, .half_close = true, .wait_ms = 10_000 }) catch |e| {
                self.err = e;
                return;
            };
            self.bad = if (r.messages != 1) 1 else 0;
        }
    };
    var ctxs: [5]Ctx = undefined;
    var threads: [4]std.Thread = undefined;
    var spawned: usize = 0;
    const frags = [_]usize{ 4096, 128, 64, 32, 1 };
    for (frags, 0..) |frag, i| {
        ctxs[i] = .{ .frag = frag };
    }
    for (0..4) |i| {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctxs[i]}) catch {
            Ctx.run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    Ctx.run(&ctxs[4]);
    for (threads[0..spawned]) |t| t.join();
    var bad: usize = 0;
    for (ctxs) |c| {
        if (c.err) |e| return e;
        bad += c.bad;
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "read: bytes sent past a request in the same write are kept for the connection, never dropped" {
    const frame = comptime clientFrame(0x89, "hi");
    for ([_][]const u8{
        "GET /v1/responses HTTP/1.1\r\nUpgrade: websocket\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}",
        chunked_head ++ "2\r\n{}\r\n0\r\n\r\n",
    }) |head| {
        const t = std.testing;
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);
        const sent = try std.mem.concat(t.allocator, u8, &.{ head, frame });
        defer t.allocator.free(sent);
        _ = std.c.send(sv[1], sent.ptr, sent.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 1000);
        try t.expect(got == .request);
        defer t.allocator.free(got.request.buf);
        try t.expectEqualStrings(frame, got.request.buf[got.request.end..]);
    }
}

test "ws: a frame stalled mid-payload is dropped at the frame read limit" {
    const r = try wsReadAgainst(.{ .sent = comptime clientFrame(0x81, &@as([20_000]u8, @splat('w')))[0..18_000], .limit_ms = 0, .ws_frame_limit_ms = 200, .wait_ms = 3000 });
    if (!r.returned or r.err == null or r.err.? != error.ReadStalled) {
        std.debug.print("a half frame under a 200 ms frame limit: returned={any} err={s}\n", .{ r.returned, if (r.err) |e| @errorName(e) else "none" });
        return error.HalfFrameHeld;
    }
}

test "read: RFC 9112 framing statuses: chunked not last is a 400, Transfer-Encoding on HTTP/1.0 is faulty" {
    // RFC 9112 §6.3 (4): Transfer-Encoding whose final coding is not chunked: MUST 400 and close. §6.1: Transfer-Encoding
    // in an HTTP/1.0 request MUST be treated as faulty framing.
    var bad: usize = 0;
    for ([_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked, gzip\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n{}",
        "POST /v1/completions HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
    }) |sent| {
        const r = try readAgainst(.{ .sent = sent, .limit_ms = 500 });
        defer freeRead(r);
        if (!std.mem.startsWith(u8, r.reply, "HTTP/1.1 400 ")) {
            const he = std.mem.indexOf(u8, sent, "\r\n\r\n").?;
            std.debug.print("'{f}': outcome={s} reply='{s}'\n", .{ std.zig.fmtString(sent[0..he]), if (r.outcome) |x| @tagName(x) else "none", statusLineOf(r.reply) });
            bad += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "SocketWriter: a shutdown wakes a write blocked on a full socket buffer and close does not wait out a second send limit" {
    const t = std.testing;
    const prev_limit = sut.sendLimitMsPtr().*;
    sut.sendLimitMsPtr().* = 2000;
    defer sut.sendLimitMsPtr().* = prev_limit;
    const prev_shutdown = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(prev_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    _ = server_state.ensureShutdownWake();
    server_state.drainShutdownWakeIfNotRequested();

    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);
    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    const State = struct {
        conn: *Conn,
        peer: std.posix.fd_t,
        started: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        write_err: ?anyerror = null,
        flushes_in_close: u32 = 0,
        watchdog_fired: std.atomic.Value(bool) = .init(false),
        fn run(s: *@This()) void {
            var chunk: [4096]u8 = @splat('y');
            s.started.set(s.conn.io);
            s.conn.writeAll(&chunk) catch |e| {
                s.write_err = e;
            };
            const before = Conn.close_flushes_for_test.load(.acquire);
            s.conn.close();
            s.flushes_in_close = Conn.close_flushes_for_test.load(.acquire) - before;
            s.done.set(s.conn.io);
        }
        fn watch(s: *@This()) void {
            s.done.waitTimeout(s.conn.io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch {
                s.watchdog_fired.store(true, .release);
                _ = std.c.shutdown(s.peer, std.posix.SHUT.RDWR);
            };
        }
    };
    var st: State = .{ .conn = &conn, .peer = sv[1] };
    const th = try std.Thread.spawn(.{}, State.run, .{&st});
    const wd = try std.Thread.spawn(.{}, State.watch, .{&st});
    st.started.waitUncancelable(t.io);
    runtime_state.shared().shutdown_requested.store(true, .release);
    server_state.wakeShutdown();
    th.join();
    wd.join();
    if (st.watchdog_fired.load(.acquire)) {
        std.debug.print("SocketWriter writeAll/close waiting on shutdown did not return within 10000 ms\n", .{});
        return error.WriteOutlivedShutdown;
    }
    try t.expectEqual(@as(?anyerror, error.WriteFailed), st.write_err);
    try t.expectEqual(@as(?anyerror, error.Shutdown), conn.write_state.rawError());
    try t.expectEqual(@as(u32, 0), st.flushes_in_close);
}

test "Conn.close does not wait out a second send limit after a write fails" {
    const t = std.testing;
    const prev_limit = sut.sendLimitMsPtr().*;
    sut.sendLimitMsPtr().* = 300;
    defer sut.sendLimitMsPtr().* = prev_limit;
    const prev_linger = Conn.linger_ms;
    Conn.linger_ms = 10;
    defer Conn.linger_ms = prev_linger;
    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);
    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    conn.wire_mode = .length_framed;
    var chunk: [4096]u8 = @splat('y');
    try expectError(error.WriteFailed, conn.writeAll(&chunk));
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.rawError());
    const Watch = struct {
        io: std.Io,
        peer: std.posix.fd_t,
        done: std.Io.Event = .unset,
        fired: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            w.done.waitTimeout(w.io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch {
                w.fired.store(true, .release);
                _ = std.c.shutdown(w.peer, std.posix.SHUT.RDWR);
            };
        }
    };
    var watch: Watch = .{ .io = t.io, .peer = sv[1] };
    const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
    const flushes_before = Conn.close_flushes_for_test.load(.acquire);
    conn.close();
    watch.done.set(t.io);
    wd.join();
    if (watch.fired.load(.acquire)) {
        std.debug.print("Conn.close after write failure did not return within 10000 ms\n", .{});
        return error.CloseWaitedSecondSendLimit;
    }
    try t.expectEqual(flushes_before, Conn.close_flushes_for_test.load(.acquire));
}

test "readRequest: a client that drips a Content-Length or chunked body past the absolute deadline is dropped" {
    const head = "POST /v1/chat/completions HTTP/1.1\r\n";
    // Each body needs 500 bytes, dripped at 1 byte per 10 ms under a 60 ms limit: without an absolute
    // body deadline, every 10 ms drip would reset the 60 ms per-read timeout and hold the socket open.
    try std.testing.expect(try readerGivesUp(head ++ "Content-Length: 500\r\n\r\n{}", 60, 10));
    try std.testing.expect(try readerGivesUp(head ++ "Transfer-Encoding: chunked\r\n\r\n1f4\r\n{}", 60, 10));
}

test "chunked decoder: an unterminated trailer line trips FramingOverAllowance at the framing cap" {
    const t = std.testing;
    var d: ChunkDecoder = .{};
    var budget = ByteBudget.init(1024);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);

    _ = try d.feed(t.allocator, &out, "0\r\n", &budget);
    try t.expect(d.state == .trailer);
    var junk: [9000]u8 = undefined;
    @memset(&junk, 'a');
    try expectError(error.FramingOverAllowance, d.feed(t.allocator, &out, &junk, &budget));
}

test "readRequest: chunked head exceeding max_request_bytes is refused 413 and expired head deadline stalls immediately" {
    const t = std.testing;
    const prev_max = server_state.shared().max_request_bytes.swap(32, .monotonic);
    defer _ = server_state.shared().max_request_bytes.swap(prev_max, .monotonic);

    // Chunked head > max_request_bytes (32) must be refused 413 even for an empty 0-byte body.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        _ = std.c.send(sv[1], req.ptr, req.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 1000);
        try t.expect(got == .refused);
        var resp: [64]u8 = undefined;
        const rn = std.c.recv(sv[1], &resp, resp.len, 0);
        try t.expect(rn > 0);
        try t.expect(std.mem.startsWith(u8, resp[0..@intCast(rn)], "HTTP/1.1 413 "));
    }

    // Expired header deadline (limit_ms = 0) must return .stalled immediately even when bytes are readable.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const partial = "POST /v1/chat/completions HTTP/1.1\r\n";
        _ = std.c.send(sv[1], partial.ptr, partial.len, 0);
        const got = try readRequestWithin(t.allocator, &conn, 0);
        try t.expect(got == .stalled);
    }
}

test "L-25: CORS headers allow Anthropic and OpenAI SDK headers and DELETE on open routes while keeping restricted routes excluded" {
    const t = std.testing;
    // Open route response (e.g. OPTIONS preflight on /v1/messages or /v1/chat/completions).
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.cors_restricted = false;
        try sendResponse(&conn, "204 No Content", "text/plain", "");
        _ = std.c.close(sv[0]);
        var buf: [2048]u8 = undefined;
        const raw = readAllFromPair(sv[1], &buf);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Origin: *\r\n") != null);
        try t.expect(std.mem.indexOf(u8, raw, "DELETE") != null);
        for ([_][]const u8{
            "Content-Type",
            "Authorization",
            "x-api-key",
            "anthropic-version",
            "anthropic-dangerous-direct-browser-access",
            "x-stainless-lang",
            "x-stainless-os",
            "x-stainless-runtime",
        }) |hdr| {
            try t.expect(std.mem.indexOf(u8, raw, hdr) != null);
        }
    }
    // Restricted route (e.g. /v1/responses/{id}, /v1/responses/compact, /v1/tools) must still omit wildcard CORS.
    {
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.cors_restricted = true;
        try sendResponse(&conn, "204 No Content", "text/plain", "");
        _ = std.c.close(sv[0]);
        var buf: [2048]u8 = undefined;
        const raw = readAllFromPair(sv[1], &buf);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Origin:") == null);
        try t.expect(std.mem.indexOf(u8, raw, "Access-Control-Allow-Headers:") == null);
    }
}

test "M-48: readHeadWithin parses headers with zero heap allocation and defers body read to readBodyWithin" {
    const t = std.testing;
    // 1. Valid head with a multi-MB Content-Length and no body bytes sent: readHeadWithin
    //    succeeds immediately under failing_allocator (zero heap allocations) without waiting for body bytes.
    {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        const head_wire = "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Length: 33554432\r\n\r\n";
        _ = std.c.send(sv[1], head_wire.ptr, head_wire.len, 0);

        var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
        const out = try readHeadWithin(t.failing_allocator, &conn, &hdr_buf, 1000);
        try t.expect(out == .head);
        try t.expectEqualStrings(head_wire, out.head.head());
        try t.expectEqual(@as(usize, 0), out.head.leftover().len);
        try t.expectEqual(http.Api.anthropic, conn.api);
    }

    // 2. Head + partial/full body arriving in one write: readHeadWithin preserves leftover bytes
    //    and readBodyWithin assembles the complete body (both Content-Length and chunked).
    for ([_]struct { wire: []const u8, body: []const u8 }{
        .{ .wire = "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 13\r\n\r\n{\"ok\":true,1}", .body = "{\"ok\":true,1}" },
        .{ .wire = chunked_head ++ "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n", .body = "hello world" },
    }) |case| {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        _ = std.c.send(sv[1], case.wire.ptr, case.wire.len, 0);
        var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
        const head_out = try readHeadWithin(t.failing_allocator, &conn, &hdr_buf, 1000);
        try t.expect(head_out == .head);
        try t.expect(head_out.head.leftover().len > 0);

        const body_out = try readBodyWithin(t.allocator, &conn, head_out.head, 1000);
        try t.expect(body_out == .request);
        defer t.allocator.free(body_out.request.buf);
        try t.expectEqualStrings(case.body, body_out.request.buf[body_out.request.header_end..body_out.request.end]);
    }
}

/// `readHeadWithin` then `readBodyWithinLimit` over a socketpair the client sent `wire` whole, and the reply the
/// server wrote. A request that was read is freed here, so only its tag is kept.
const WholeRead = struct { outcome: std.meta.Tag(ReadOutcome), reply: []u8 };

fn readWholeRequestForTest(wire: []const u8) !WholeRead {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    _ = std.c.send(sv[1], wire.ptr, wire.len, 0);
    var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
    const head_out = try readHeadWithin(t.allocator, &conn, &hdr_buf, 1000);
    const outcome: ReadOutcome = switch (head_out) {
        .head => |h| blk: {
            const o = try readBodyWithinLimit(t.allocator, &conn, h, 1000, server_state.shared().max_request_bytes.load(.monotonic));
            if (o == .request) t.allocator.free(o.request.buf);
            break :blk o;
        },
        else => .closed,
    };
    return .{ .outcome = std.meta.activeTag(outcome), .reply = try drainReply(t.allocator, sv[1]) };
}

test "read: an Expect the server does not support is a 417 even when the body came with the head" {
    const t = std.testing;
    for ([_][]const u8{
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 200-ok\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 200-ok\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        "POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue, 200-ok\r\nContent-Length: 2\r\n\r\n{}",
    }) |wire| {
        const r = try readWholeRequestForTest(wire);
        defer t.allocator.free(r.reply);
        if (r.outcome != .refused) {
            std.debug.print("an unsupported Expect was not refused: {s}\n", .{wire});
            return error.ExpectAccepted;
        }
        try t.expect(std.mem.startsWith(u8, r.reply, "HTTP/1.1 417 Expectation Failed\r\n"));
        try t.expect(std.mem.indexOf(u8, r.reply, "100 Continue") == null);
    }
}

test "read: Expect 100-continue with the body already arrived is read without an interim answer" {
    const t = std.testing;
    const r = try readWholeRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n{}");
    defer t.allocator.free(r.reply);
    try t.expect(r.outcome == .request);
    try t.expectEqual(@as(usize, 0), r.reply.len);
}

/// `readHeadWithin` on `head_wire` alone, then `readBodyWithinLimit` in a thread while the client sends `body` after
/// `wait_ms`; the reply the server wrote before the body went out, and the outcome.
const SplitRead = struct { outcome: std.meta.Tag(ReadOutcome), interim: []u8 };

fn readSplitRequestForTest(head_wire: []const u8, body: []const u8, wait_ms: u64) !SplitRead {
    const t = std.testing;
    const sv = try widePair();
    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer conn.close();
    defer _ = std.c.close(sv[1]);
    _ = std.c.send(sv[1], head_wire.ptr, head_wire.len, 0);
    var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
    const head_out = try readHeadWithin(t.allocator, &conn, &hdr_buf, 1000);
    try t.expect(head_out == .head);
    const State = struct { done: std.atomic.Value(bool) = .init(false), outcome: ?ReadOutcome = null };
    var st: State = .{};
    const reader = try std.Thread.spawn(.{}, struct {
        fn run(c: *Conn, h: RequestHead, s: *State) void {
            s.outcome = readBodyWithin(t.allocator, c, h, 5000) catch null;
            s.done.store(true, .release);
        }
    }.run, .{ &conn, head_out.head, &st });
    var interim: std.ArrayList(u8) = .empty;
    errdefer interim.deinit(t.allocator);
    var buf: [64]u8 = undefined;
    var waited: u64 = 0;
    // Wait for the interim answer to end, or for `wait_ms` when none comes.
    while (waited < wait_ms and !std.mem.endsWith(u8, interim.items, "\r\n\r\n")) : (waited += 1) {
        const n = std.c.recv(sv[1], &buf, buf.len, std.posix.MSG.DONTWAIT);
        if (n > 0) try interim.appendSlice(t.allocator, buf[0..@intCast(n)]);
        std.Io.sleep(t.io, .fromMilliseconds(1), .real) catch {};
    }
    _ = std.c.send(sv[1], body.ptr, body.len, 0);
    while (!st.done.load(.acquire)) std.Io.sleep(t.io, .fromMilliseconds(1), .real) catch {};
    reader.join();
    const outcome: ReadOutcome = st.outcome orelse .closed;
    if (outcome == .request) t.allocator.free(outcome.request.buf);
    return .{ .outcome = std.meta.activeTag(outcome), .interim = try interim.toOwnedSlice(t.allocator) };
}

test "read: Expect 100-continue is answered before a body still to come" {
    const t = std.testing;
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 2\r\n\r\n", "{}", 5000);
    defer t.allocator.free(r.interim);
    try t.expect(std.mem.startsWith(u8, r.interim, "HTTP/1.1 100 Continue\r\n\r\n"));
    try t.expect(r.outcome == .request);
}

test "read: an empty Expect list element is ignored, never a 417" {
    const t = std.testing;
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue,\r\nContent-Length: 2\r\n\r\n", "{}", 5000);
    defer t.allocator.free(r.interim);
    try t.expect(std.mem.startsWith(u8, r.interim, "HTTP/1.1 100 Continue\r\n\r\n"));
    try t.expect(r.outcome == .request);
}

test "read: a body sent after a head with no Expect gets no interim answer" {
    const t = std.testing;
    // RFC 9110 §15.2.1: a server sends no 100 Continue to a request that did not ask for one.
    const r = try readSplitRequestForTest("POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n", "{}", 100);
    defer t.allocator.free(r.interim);
    try t.expectEqual(@as(usize, 0), r.interim.len);
    try t.expect(r.outcome == .request);
}

test "ChunkDecoder rejects bare LF in Transfer-Encoding: chunked (RFC 9112 §7.1)" {
    const t = std.testing;
    // Bare LF on size line, chunk-data terminator, or final trailer terminator must all be refused (400).
    for ([_][]const u8{
        chunked_head ++ "5\nhello\n0\n\n",
        chunked_head ++ "5\r\nhello\n0\r\n\r\n",
        chunked_head ++ "5\r\nhello\r\n0\r\n\n",
        chunked_head ++ "5\r\nhello\r\n0\r\nX-Trail: 1\n\r\n",
    }) |wire| {
        const sv = try widePair();
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        defer conn.close();
        defer _ = std.c.close(sv[1]);

        _ = std.c.send(sv[1], wire.ptr, wire.len, 0);
        _ = std.c.shutdown(sv[1], std.c.SHUT.WR);

        const out = try readRequestWithin(t.allocator, &conn, 1000);
        if (out == .request) t.allocator.free(out.request.buf);
        try t.expectEqual(std.meta.Tag(ReadOutcome).refused, std.meta.activeTag(out));
    }
}

test "import reader enforces its reserved length independently of the general request limit" {
    var wire: TestWire = undefined;
    try wire.init();
    defer wire.deinit();
    var buf: [MAX_HEAD_BYTES]u8 = undefined;
    const header = "POST /v1/cache/import HTTP/1.1\r\nContent-Length: 4\r\n\r\n";
    @memcpy(buf[0..header.len], header);
    @memcpy(buf[header.len..][0..4], "snap");
    const req: RequestHead = .{ .buf = &buf, .header_end = header.len, .total_read = header.len + 4 };
    try std.testing.expect(try readBodyWithinLimit(std.testing.allocator, &wire.conn, req, 50, header.len + 3) == .refused);
    const ok = try readBodyWithinLimit(std.testing.allocator, &wire.conn, req, 50, header.len + 4);
    try std.testing.expect(ok == .request);
    defer std.testing.allocator.free(ok.request.buf);
    try std.testing.expectEqualStrings("snap", ok.request.buf[ok.request.header_end..ok.request.end]);
}

test "Conn.close closes immediately for silent/stalled sockets and errored streams, and lingers briefly on WebSocket sessions" {
    const t = std.testing;
    const was_shutdown = runtime_state.shared().shutdown_requested.swap(false, .acq_rel);
    defer {
        runtime_state.shared().shutdown_requested.store(was_shutdown, .release);
        server_state.drainShutdownWakeIfNotRequested();
    }
    server_state.drainShutdownWakeIfNotRequested();

    const Watch = struct {
        io: std.Io,
        peer: std.posix.fd_t,
        timeout_ms: i64,
        done: std.Io.Event = .unset,
        fired: std.atomic.Value(bool) = .init(false),
        fn run(w: *@This()) void {
            w.done.waitTimeout(w.io, .{ .duration = .{ .raw = .fromMilliseconds(w.timeout_ms), .clock = .awake } }) catch {
                w.fired.store(true, .release);
                _ = std.c.shutdown(w.peer, std.posix.SHUT.RDWR);
            };
        }
    };

    // (a) Silent/stalled socket with no response started (`!length_framed and !sse_headers_sent and ws_mode == null`)
    //     skips poll completely (does not even wait out `linger_ms`, let alone `CLOSE_WAIT_MS`).
    {
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 5_000;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }

    // (b) Active SSE stream (`sse_headers_sent == true, length_framed == false`) with a real write failure
    //     (`write_state.err == error.SendTimedOut`) or `peer_gone == true` closes immediately while peer stays open.
    for ([_]bool{ false, true }) |via_peer_gone| {
        const prev_limit = sut.sendLimitMsPtr().*;
        sut.sendLimitMsPtr().* = 50;
        defer sut.sendLimitMsPtr().* = prev_limit;
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 5_000;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.wire_mode = .{ .sse = .{} };
        if (via_peer_gone) {
            conn.peer_gone = true;
        } else {
            const small: c_int = 2048;
            _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
            _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
            fillSocketNonBlocking(sv[0]);
            var chunk: [4096]u8 = @splat('y');
            try expectError(error.WriteFailed, conn.writeAll(&chunk));
            try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.rawError());
        }
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }

    // (c) WebSocket session (`ws_mode != null`, `length_framed == false`) uses `linger_ms`, not `CLOSE_WAIT_MS`.
    {
        const prev_linger = Conn.linger_ms;
        Conn.linger_ms = 20;
        defer Conn.linger_ms = prev_linger;
        var sv: [2]std.posix.fd_t = undefined;
        try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
        defer _ = std.c.close(sv[1]);

        var dummy: u8 = 0;
        var bridge: WsBridge = .{
            .impl = &dummy,
            .sendTextFn = struct {
                fn send(_: *anyopaque, _: []const u8) anyerror!void {}
            }.send,
        };
        var conn: Conn = undefined;
        Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
        conn.wire_mode = .{ .ws = &bridge };
        var watch: Watch = .{ .io = t.io, .peer = sv[1], .timeout_ms = 1_500 };
        const wd = try std.Thread.spawn(.{}, Watch.run, .{&watch});
        conn.close();
        watch.done.set(t.io);
        wd.join();
        try t.expect(!watch.fired.load(.acquire));
    }
}

test "noteRequestLine: early errors (431, 400, 503) on /v1/internal/* and /v1/cache/* omit wildcard CORS" {
    const a = std.testing.allocator;
    const t = std.testing;
    for ([_][]const u8{ "/v1/internal/foo", "/v1/internal/mode?x=1", "/v1/cache/bar", "/v1/cache/export?id=1" }) |target| {
        const line_431 = try std.fmt.allocPrint(a, "GET {s} HTTP/1.1\r\n", .{target});
        defer a.free(line_431);
        const big = try headOfSize(a, line_431, "", 17_000);
        defer a.free(big);
        const bad_head = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nBad Header : 1\r\n\r\n", .{target});
        defer a.free(bad_head);
        const shut_req = try std.fmt.allocPrint(a, "POST {s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{target});
        defer a.free(shut_req);

        for ([_]struct { prefix: []const u8, o: ReadOpts }{
            .{ .prefix = "HTTP/1.1 431 ", .o = .{ .sent = big, .limit_ms = 1000 } },
            .{ .prefix = "HTTP/1.1 400 ", .o = .{ .sent = bad_head, .limit_ms = 1000 } },
            .{ .prefix = "HTTP/1.1 503 ", .o = .{ .sent = shut_req, .limit_ms = 1000, .shutdown_first = true } },
        }) |case| {
            const r = try readAgainst(case.o);
            defer freeRead(r);
            try t.expect(std.mem.startsWith(u8, r.reply, case.prefix));
            try t.expect(std.mem.indexOf(u8, r.reply, "Access-Control-Allow-Origin:") == null);
        }
    }

    // Contrast: an open route still receives wildcard CORS on early errors.
    const open_bad = try readAgainst(.{ .sent = "POST /v1/chat/completions HTTP/1.1\r\nBad Header : 1\r\n\r\n", .limit_ms = 1000 });
    defer freeRead(open_bad);
    try t.expect(std.mem.startsWith(u8, open_bad.reply, "HTTP/1.1 400 "));
    try t.expect(std.mem.indexOf(u8, open_bad.reply, "Access-Control-Allow-Origin: *\r\n") != null);
}

test "SocketWriter.drain short-circuits immediately when w.err is latched without writing or stalling" {
    const t = std.testing;
    const prev_limit = sut.sendLimitMsPtr().*;
    sut.sendLimitMsPtr().* = 30;
    defer sut.sendLimitMsPtr().* = prev_limit;

    var sv: [2]std.posix.fd_t = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv));
    defer _ = std.c.close(sv[1]);

    const small: c_int = 2048;
    _ = std.c.setsockopt(sv[0], std.posix.SOL.SOCKET, std.posix.SO.SNDBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    _ = std.c.setsockopt(sv[1], std.posix.SOL.SOCKET, std.posix.SO.RCVBUF, std.mem.asBytes(&small), @sizeOf(c_int));
    fillSocketNonBlocking(sv[0]);

    var conn: Conn = undefined;
    Conn.init(&conn, .{ .socket = .{ .handle = sv[0], .address = undefined } }, t.io);
    defer _ = std.c.close(sv[0]);

    var chunk: [4096]u8 = @splat('y');
    try expectError(error.WriteFailed, conn.writeAll(&chunk));
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.rawError());

    // Simulate a slow peer resuming reads so the socket buffer becomes writable again.
    {
        const fl = std.posix.system.fcntl(sv[1], std.posix.F.GETFL, @as(usize, 0));
        try t.expect(fl >= 0);
        const nonblock: usize = @as(u32, @bitCast(std.c.O{ .NONBLOCK = true }));
        _ = std.posix.system.fcntl(sv[1], std.posix.F.SETFL, @as(usize, @intCast(fl)) | nonblock);
        defer _ = std.posix.system.fcntl(sv[1], std.posix.F.SETFL, @as(usize, @intCast(fl)));
        var drain_buf: [4096]u8 = undefined;
        while (std.c.recv(sv[1], &drain_buf, drain_buf.len, 0) > 0) {}
    }

    // Even with a large send limit and a writable socket, follow-up writes must fail immediately
    // with zero bytes written and preserve the original latched error.
    sut.sendLimitMsPtr().* = 5_000;
    const t0 = nowMsMonotonic(t.io);
    try expectError(error.WriteFailed, conn.writeAll("SHOULD_NOT_APPEAR"));
    const elapsed_ms = nowMsMonotonic(t.io) - t0;
    try t.expect(elapsed_ms < 500);
    try t.expectEqual(@as(?anyerror, error.SendTimedOut), conn.write_state.rawError());

    // Confirm zero bytes reached the peer after the drain.
    _ = std.c.shutdown(sv[0], std.posix.SHUT.WR);
    var after: [256]u8 = undefined;
    try t.expectEqual(@as(usize, 0), readAllFromPair(sv[1], &after).len);
}

test "headerValueSafe: bit-exact scalar parity across lengths, lanes, tails, tabs, and high bytes" {
    const t = std.testing;
    const Scalar = struct {
        fn ref(value: []const u8) bool {
            for (value) |c| if (c < 0x20 or c == 0x7f) return false;
            return true;
        }
    };

    // Exhaustive single-byte and per-lane check for all 256 byte values.
    var lane_buf: [33]u8 = undefined;
    for (0..256) |byte_val| {
        const b: u8 = @intCast(byte_val);
        const one = [_]u8{b};
        try t.expectEqual(Scalar.ref(&one), headerValueSafe(&one));

        const positions = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32 };
        for (positions) |pos| {
            @memset(&lane_buf, 'x');
            lane_buf[pos] = b;
            try t.expectEqual(Scalar.ref(&lane_buf), headerValueSafe(&lane_buf));
        }
    }

    const lengths = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 64, 257 };
    // Note: '\t' (0x09) MUST be rejected by headerValueSafe (c < 0x20), unlike http_head.isFieldValue.
    const invalid_bytes = [_]u8{ 0x00, 0x01, '\t', '\n', '\r', 0x1f, 0x7f };
    var buf: [257]u8 = undefined;

    for (lengths) |len| {
        // Fill with valid printable ASCII + high bytes 0x80..0xFF.
        for (0..len) |i| {
            buf[i] = if (i % 3 == 0) @intCast(0x80 + (i % 128)) else @intCast(0x20 + (i % 95));
        }
        try t.expect(headerValueSafe(buf[0..len]));

        for (invalid_bytes) |bad| {
            for (0..len) |pos| {
                if (len > 64 and pos > 16 and (pos < 30 or pos > 33) and (pos < 63 or pos > 65) and pos + 17 < len) continue;
                const saved = buf[pos];
                buf[pos] = bad;
                try t.expect(!headerValueSafe(buf[0..len]));
                try t.expectEqual(Scalar.ref(buf[0..len]), headerValueSafe(buf[0..len]));
                buf[pos] = saved;
            }
        }
    }
}

test "readChunkedRequest: read error mid-chunked body does not double-free out buffer" {
    const t = std.testing;
    const head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n";

    // Case 1: peer resets connection mid-chunked body (no buffered payload, SO_LINGER{1,0} sends RST -> ReadFailed).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);

        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);

        try expectError(error.ReadFailed, readChunkedRequest(t.allocator, &conn, 2_000, head, "10\r\nabc", 64 * 1024));
    }

    // Case 2: shutdown fires mid-chunked body while client is gone (refuseAtShutdown fails -> WriteFailed).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);

        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);
        // The write fails only once the RST is in.
        try t.expect(waitUntilReadableForTest(pair.server_fd, 2_000));

        const prev_shutdown = runtime_state.shared().shutdown_requested.swap(true, .acq_rel);
        defer runtime_state.shared().shutdown_requested.store(prev_shutdown, .release);

        try expectError(error.WriteFailed, readChunkedRequest(t.allocator, &conn, 2_000, head, "10\r\nabc", 64 * 1024));
    }

    // Case 3 (F2b): Conn.init on a socket whose peer already sent RST must not panic in setsockopt(SO_SNDTIMEO).
    {
        const pair = try tcpLoopbackPairForTest();
        defer _ = std.c.close(pair.server_fd);
        const Linger = extern struct { l_onoff: c_int, l_linger: c_int };
        const rst: Linger = .{ .l_onoff = 1, .l_linger = 0 };
        _ = std.c.setsockopt(pair.client_fd, std.posix.SOL.SOCKET, std.posix.SO.LINGER, @ptrCast(&rst), @sizeOf(Linger));
        _ = std.c.close(pair.client_fd);

        var conn: Conn = undefined;
        conn.init(.{ .socket = .{ .handle = pair.server_fd, .address = .{ .ip4 = .loopback(0) } } }, t.io);
    }
}

test "H2: requestAuthorizedParsed, keyMatchesParsed, and crossOriginRefusedForPeerParsed match raw-header implementations" {
    const t = std.testing;
    const heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: localhost:12345\r\nx-api-key: s3cret\r\nOrigin: http://localhost:12345\r\n\r\n",
        "POST /v1beta/models/m:generateContent HTTP/1.1\r\nHost: 192.168.1.5:12345\r\nX-Goog-Api-Key: adm-key\r\nOrigin: http://192.168.1.5:12345\r\n\r\n",
        "POST /v1/load-model HTTP/1.1\r\nHost: mymac.local:12345\r\nAuthorization: Basic dXNlcjpzM2NyZXQ=\r\nOrigin: http://mymac.local:12345\r\n\r\n",
        "POST /v1/load-model HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://evil.test\r\n\r\n",
        "POST /v1/load-model HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12345\r\nORIGIN: https://evil.test\r\n\r\n",
        "GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\nOrigin: http://evil.test\r\n\r\n",
        "GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://evil.test\r\n\r\n",
        "GET /metrics?api_key=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
    };

    for (heads) |h| {
        const parsed = try http_head.parse(h);
        const line = parsed.request_line;
        const path = line.target[0 .. std.mem.indexOfScalar(u8, line.target, '?') orelse line.target.len];
        for ([_][]const u8{ "s3cret", "adm-key", "wrong" }) |k| {
            try t.expectEqual(sut.keyMatches(k, h, line.target), sut.keyMatchesParsed(k, parsed, line.target));
        }
        for ([_]bool{ false, true }) |strict| {
            for ([_]bool{ false, true }) |loopback| {
                for ([_]bool{ false, true }) |is_admin| {
                    try t.expectEqual(
                        requestAuthorized("s3cret", "adm-key", strict, loopback, false, is_admin, h, line.target),
                        sut.requestAuthorizedParsed("s3cret", "adm-key", strict, loopback, false, is_admin, parsed, line.target),
                    );
                }
            }
        }
        for ([_][]const u8{ "127.0.0.1", "0.0.0.0", "::" }) |bind_host| {
            for ([_]bool{ false, true }) |loopback| {
                try t.expectEqual(
                    crossOriginRefusedForPeer(line.method, path, h, bind_host, 12345, loopback, "mymac.local"),
                    sut.crossOriginRefusedForPeerParsed(line.method, path, parsed, bind_host, 12345, loopback, "mymac.local"),
                );
            }
        }
    }
}

test "H4: WsBridge.sendText captures terminal response statuses in O(1) and ignores quoted prose" {
    const a = std.testing.allocator;
    const t = std.testing;
    var sent_count: usize = 0;
    var bridge: WsBridge = .{
        .impl = &sent_count,
        .sendTextFn = struct {
            fn send(ptr: *anyopaque, _: []const u8) anyerror!void {
                const c: *usize = @ptrCast(@alignCast(ptr));
                c.* += 1;
            }
        }.send,
        .allocator = a,
    };
    defer bridge.reset();

    // Non-terminal frames — including prose quoting terminal JSON — must NOT capture status.
    try bridge.sendText("");
    try t.expectEqual(@as(?[]u8, null), bridge.captured_status);
    try bridge.sendText("{\"type\":\"response.output_text.delta\",\"delta\":\"saw \\\"type\\\":\\\"response.completed\\\",\\\"status\\\":\\\"completed\\\"\"}");
    try t.expectEqual(@as(?[]u8, null), bridge.captured_status);
    try bridge.sendText("{\"type\":\"response.output_text.done\",\"text\":\"{\\\"type\\\":\\\"response.failed\\\",\\\"status\\\":\\\"failed\\\"}\"}");
    try t.expectEqual(@as(?[]u8, null), bridge.captured_status);

    // Real terminal frames capture exact response status.
    try bridge.sendText("{\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"status\":\"completed\"}}");
    try t.expectEqualStrings("completed", bridge.captured_status.?);
    try bridge.sendText("{\"type\":\"response.incomplete\",\"response\":{\"id\":\"r2\",\"status\":\"incomplete\"}}");
    try t.expectEqualStrings("incomplete", bridge.captured_status.?);
    try bridge.sendText("{\"type\":\"response.failed\",\"response\":{\"id\":\"r3\",\"status\":\"failed\"}}");
    try t.expectEqualStrings("failed", bridge.captured_status.?);
    try t.expectEqual(@as(usize, 6), sent_count);
}

test "H5: readHeadWithin finds CRLFCRLF across fragmented TCP reads at every boundary" {
    const a = std.testing.allocator;
    const t = std.testing;
    const req_head =
        "POST /v1/responses HTTP/1.1\r\n" ++
        "Host: 127.0.0.1:8080\r\n" ++
        "X-Header-1: alpha\r\n" ++
        "Content-Length: 5\r\n" ++
        "\r\n";
    const full = req_head ++ "hello";

    // Test chunk sizes 1, 2, 3, 5, 7 (splitting `\r\n\r\n` at 1+3, 2+2, 3+1 and splitting earlier `\r\n`s).
    for ([_]usize{ 1, 2, 3, 5, 7 }) |step| {
        var wire: TestWire = undefined;
        try wire.init();
        defer wire.deinit();

        const Writer = struct {
            peer: std.posix.fd_t,
            data: []const u8,
            chunk: usize,
            fn run(w: @This()) void {
                var off: usize = 0;
                while (off < w.data.len) {
                    const end = @min(off + w.chunk, w.data.len);
                    _ = std.c.send(w.peer, w.data[off..end].ptr, end - off, 0);
                    off = end;
                    std.Io.sleep(std.testing.io, .fromMilliseconds(1), .real) catch {};
                }
            }
        };
        const th = try std.Thread.spawn(.{}, Writer.run, .{Writer{ .peer = wire.peer, .data = full, .chunk = step }});
        defer th.join();

        var hdr_buf: [MAX_HEAD_BYTES]u8 = undefined;
        const outcome = try readHeadWithin(a, &wire.conn, &hdr_buf, 5_000);
        try t.expect(outcome == .head);
        const h = outcome.head;
        try t.expectEqual(req_head.len, h.header_end);
        try t.expectEqualStrings(req_head, h.head());
        try t.expect(h.parsed != null);
        try t.expectEqualStrings("POST", h.parsed.?.request_line.method);
        try t.expectEqualStrings("/v1/responses", h.parsed.?.request_line.target);
        try t.expectEqualStrings("127.0.0.1:8080", h.parsed.?.host.?);
        try t.expectEqualStrings("5", h.parsed.?.content_length_first.?);
    }
}

test "hunt repro: crossOriginRefusedForPeerParsed and crossOriginRefusedForPeer ignore duplicate malicious Origin headers" {
    const t = std.testing;
    const Case = struct {
        method: []const u8,
        path: []const u8,
        head: []const u8,
        refused: bool,
    };
    for ([_]Case{
        .{
            .method = "POST",
            .path = "/v1/load-model",
            .head = "POST /v1/load-model HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12345\r\nOrigin: https://evil.example\r\n\r\n",
            .refused = true,
        },
        .{
            .method = "POST",
            .path = "/v1/load-model",
            .head = "POST /v1/load-model HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin:\t http://127.0.0.1:12345 \t\r\noRiGiN:  http://127.0.0.1:12345 \r\n\r\n",
            .refused = true,
        },
        .{
            .method = "POST",
            .path = "/v1/load-model",
            .head = "POST /v1/load-model HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: \r\nORIGIN: http://127.0.0.1:12345\r\n\r\n",
            .refused = true,
        },
        .{
            .method = "GET",
            .path = "/v1/responses",
            .head = "GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nOrigin: http://127.0.0.1:12345\r\norigin: https://evil.example\r\n\r\n",
            .refused = true,
        },
        // Non-CSRF routes and non-upgrade GET /v1/responses must not fail on duplicate Origin headers.
        .{
            .method = "POST",
            .path = "/v1/chat/completions",
            .head = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12345\r\nOrigin: https://evil.example\r\n\r\n",
            .refused = false,
        },
        .{
            .method = "GET",
            .path = "/v1/responses",
            .head = "GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nOrigin: http://127.0.0.1:12345\r\nOrigin: https://evil.example\r\n\r\n",
            .refused = false,
        },
    }) |c| {
        const parsed = try http_head.parse(c.head);
        try t.expect(parsed.origin_multi);
        try t.expectEqual(c.refused, sut.crossOriginRefusedForPeerParsed(c.method, c.path, parsed, "127.0.0.1", 12345, true, null));
        try t.expectEqual(c.refused, crossOriginRefusedForPeer(c.method, c.path, c.head, "127.0.0.1", 12345, true, null));
    }
}

test "hunt repro: sendResponseFramed injects effort_notice with leading comma into empty JSON object producing invalid JSON" {
    const a = std.testing.allocator;
    const t = std.testing;
    const notice_json = ",\"effort_notice\":\"rerouted\"";

    // Valid JSON objects (empty, whitespace-padded, nested empty object, media-type params) remain valid JSON with matching Content-Length.
    const SpliceCase = struct { content_type: []const u8, body: []const u8 };
    for ([_]SpliceCase{
        .{ .content_type = "application/json", .body = "{}" },
        .{ .content_type = "application/json", .body = "{   }" },
        .{ .content_type = "application/json; charset=utf-8", .body = "  {\n\t}\r\n" },
        .{ .content_type = "APPLICATION/JSON ; charset=utf-8", .body = "{\"ok\":true }\n" },
        .{ .content_type = "application/json", .body = "{\"nested\":{}}" },
    }) |c| {
        var wire: TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        wire.conn.effort_notice_json = notice_json;
        try sut.sendResponseFramed(&wire.conn, "200 OK", c.content_type, c.body);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        const body = http.responseBody(raw);
        var cl_buf: [64]u8 = undefined;
        const want_cl = try std.fmt.bufPrint(&cl_buf, "Content-Length: {d}\r\n", .{body.len});
        try t.expect(std.mem.indexOf(u8, raw, want_cl) != null);
        var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
        defer parsed.deinit();
        try t.expectEqualStrings("rerouted", parsed.value.object.get("effort_notice").?.string);
    }

    // Non-JSON content types and non-object / malformed JSON bodies must pass through unchanged.
    const PassCase = struct { content_type: []const u8, body: []const u8 };
    for ([_]PassCase{
        .{ .content_type = "text/plain", .body = "{}" },
        .{ .content_type = "application/jsonl", .body = "{}" },
        .{ .content_type = "application/json", .body = "[]" },
        .{ .content_type = "application/json", .body = " }" },
        .{ .content_type = "application/json", .body = "abc}" },
        .{ .content_type = "application/json", .body = "{\"a\":1,}" },
        .{ .content_type = "application/json", .body = "{\"a\":{}" },
    }) |c| {
        var wire: TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        wire.conn.effort_notice_json = notice_json;
        try sut.sendResponseFramed(&wire.conn, "200 OK", c.content_type, c.body);
        var buf: [2048]u8 = undefined;
        const raw = wire.read(&buf);
        try t.expectEqualStrings(c.body, http.responseBody(raw));
    }

    // HEAD reports the spliced Content-Length (and notice header) without sending a body.
    for ([_]struct { content_type: []const u8, body: []const u8, want_len: usize }{
        .{ .content_type = "application/json", .body = "{}", .want_len = 2 + notice_json.len - 1 },
        .{ .content_type = "application/json", .body = "{\"ok\":true}", .want_len = 11 + notice_json.len },
        .{ .content_type = "text/plain", .body = "{}", .want_len = 2 },
    }) |c| {
        var wire: TestWire = undefined;
        try wire.init();
        defer wire.deinit();
        wire.conn.wire_mode = .head_only;
        wire.conn.effort_notice = "rerouted";
        wire.conn.effort_notice_json = notice_json;
        try sut.sendResponseFramed(&wire.conn, "200 OK", c.content_type, c.body);
        var buf: [1024]u8 = undefined;
        const raw = wire.read(&buf);
        var cl_buf: [64]u8 = undefined;
        const want_cl = try std.fmt.bufPrint(&cl_buf, "Content-Length: {d}\r\n", .{c.want_len});
        try t.expect(std.mem.indexOf(u8, raw, want_cl) != null);
        try t.expect(std.mem.indexOf(u8, raw, "X-Sushi-Effort-Notice: rerouted\r\n") != null);
        try t.expectEqualStrings("", http.responseBody(raw));
    }
}

test "repro: main API-key auth gate fails closed on duplicate credential headers and query params" {
    const t = std.testing;
    const dup_heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\nAuthorization: Bearer wrong\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\nAuthorization: Bearer s3cret\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-api-key: s3cret\r\nx-api-key: wrong\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nX-API-KEY: s3cret\r\nx-api-key: s3cret\r\n\r\n",
        "POST /v1beta/models/m:generateContent HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-goog-api-key: s3cret\r\nx-goog-api-key: wrong\r\n\r\n",
        "GET /metrics?api_key=s3cret&api_key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?api%5Fkey=wrong&api_key=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?key=s3cret&key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?api_key=s3cret&api_key=wrong HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\n\r\n",
    };
    for (dup_heads) |h| {
        const parsed = try http_head.parse(h);
        const target = parsed.request_line.target;
        try t.expect(!sut.keyMatches("s3cret", h, target));
        try t.expect(!sut.keyMatchesParsed("s3cret", parsed, target));
        try t.expect(!requestAuthorized("s3cret", "adm-key", true, true, false, false, h, target));
        try t.expect(!sut.requestAuthorizedParsed("s3cret", "adm-key", true, true, false, false, parsed, target));
    }

    // Single occurrence of each credential slot (and distinct slots together) remain accepted.
    const ok_heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer s3cret\r\n\r\n",
        "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-api-key: s3cret\r\n\r\n",
        "POST /v1beta/models/m:generateContent HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nx-goog-api-key: s3cret\r\n\r\n",
        "GET /metrics?api%5Fkey=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "GET /metrics?key=s3cret HTTP/1.1\r\nHost: 127.0.0.1:12345\r\n\r\n",
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:12345\r\nAuthorization: Bearer wrong\r\nx-api-key: s3cret\r\n\r\n",
    };
    for (ok_heads) |h| {
        const parsed = try http_head.parse(h);
        const target = parsed.request_line.target;
        try t.expect(sut.keyMatches("s3cret", h, target));
        try t.expect(sut.keyMatchesParsed("s3cret", parsed, target));
        try t.expect(requestAuthorized("s3cret", "adm-key", true, true, false, false, h, target));
        try t.expect(sut.requestAuthorizedParsed("s3cret", "adm-key", true, true, false, false, parsed, target));
    }
}

test "LatchedError pairs error and name and detaches unit-local error IDs cleanly" {
    const t = std.testing;
    var le: sut.LatchedError = .none;
    try t.expect(!le.isSet());
    try t.expectEqual(@as(?anyerror, null), le.rawError());
    try t.expectEqual(@as(?[]const u8, null), le.errorName());

    le = sut.LatchedError.fromError(error.BrokenPipe);
    try t.expect(le.isSet());
    try t.expectEqual(@as(?anyerror, error.BrokenPipe), le.rawError());
    try t.expectEqualStrings("BrokenPipe", le.errorName().?);

    le.detachUnitId();
    try t.expect(le.isSet());
    try t.expectEqual(@as(?anyerror, null), le.rawError());
    try t.expectEqualStrings("BrokenPipe", le.errorName().?);
}

test "issue #1656: CORS_ALLOW_HEADERS advertises X-Sushi-Prefix-Cache" {
    try std.testing.expect(std.mem.indexOf(u8, http.CORS_ALLOW_HEADERS, "X-Sushi-Prefix-Cache") != null);
}
