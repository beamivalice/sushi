//! Host-tier regression tests for cross-unit ABI, error marshaling, TP error latching,
//! cross-thread `err_name.last_tls` preservation, and `ArchVTable` error-path cleanup.
const std = @import("std");
const err_name = @import("err_name.zig");
const mlx = @import("tensor.zig");
const tp = @import("tp.zig");
const model_registry = @import("model_registry.zig");
const control_plane = @import("scheduler/control_plane.zig");
const arch_meta = @import("arch/meta.zig");
const arch_vtable = @import("arch/vtable.zig");
const model_parse = @import("model_parse.zig");
const unit_call = @import("unit_call.zig");
const engram_store_types = @import("engram_store_types.zig");
const engram_store_call = @import("engram_store_call.zig");
const engram_call = @import("engram_call.zig");
const engram_exports = @import("engram_exports.zig");
const media_types = @import("media_types.zig");
const media_call = @import("media_call.zig");
const media_exports = @import("media_exports.zig");
const server_api_types = @import("server_api_types.zig");
const server_api_infer_call = @import("server_api_infer_call.zig");
const server_api_infer_exports = @import("server_api_infer_exports.zig");
const server_api_admin_call = @import("server_api_admin_call.zig");
const server_api_admin_exports = @import("server_api_admin_exports.zig");
const host_http_call = @import("host_http_call.zig");
const host_net_tls_exports = @import("host_net_tls_exports.zig");
const cli_ops_call = @import("cli_ops_call.zig");
const cli_ops_exports = @import("cli_ops_exports.zig");
const mcp_call = @import("mcp_call.zig");
const mcp_exports = @import("mcp_exports.zig");
const text_chat = @import("text_chat.zig");
const text_chat_call = @import("text_chat_call.zig");
const text_chat_exports = @import("text_chat_exports.zig");
const scheduler_call = @import("scheduler_call.zig");
const scheduler_exports = @import("scheduler_exports.zig");
const mlb_call = @import("model_load_billing_call.zig");
const mlb_exports = @import("model_load_billing_exports.zig");
const trunk_kld_call = @import("trunk_kld_call.zig");
const trunk_kld_exports = @import("trunk_kld_exports.zig");
const http_conn = @import("http_conn.zig");
const expectError = @import("test_expect.zig").expectError;

test "tp: firstLostError never falls through to foreign @errorFromInt and preserves unmapped names" {
    err_name.clearLast();
    const st = tp.shared();
    const saved_code = st.lost_err_code.load(.acquire);
    const saved_state = st.lost_err_name.state.load(.acquire);
    const saved_len = st.lost_err_name.len;
    const saved_buf = st.lost_err_name.buf;
    defer {
        st.lost_err_code.store(saved_code, .release);
        st.lost_err_name.buf = saved_buf;
        st.lost_err_name.len = saved_len;
        st.lost_err_name.state.store(saved_state, .release);
    }

    // 1. Known TP error (`JacclGatherAborted`) with a foreign `u16` code matching `OutOfMemory`
    // must decode by name to `error.JacclGatherAborted`, never `error.OutOfMemory`.
    st.lost_err_name.reset();
    st.lost_err_code.store(@intFromError(error.OutOfMemory), .release);
    st.lost_err_name.latch("JacclGatherAborted");
    try std.testing.expectEqual(@as(?anyerror, error.JacclGatherAborted), tp.firstLostError());
    try std.testing.expectEqualStrings("JacclGatherAborted", tp.firstLostErrorName().?);

    // 2. Unmapped foreign error name with a foreign `u16` code must return `error.EngineFailed`
    // with `err_name.last()` populated from the latched name — never `@errorFromInt`.
    err_name.clearLast();
    st.lost_err_name.reset();
    st.lost_err_code.store(@intFromError(error.OutOfMemory), .release);
    st.lost_err_name.latch("ForeignUnitCustomTpFault");
    try std.testing.expectEqual(@as(?anyerror, error.EngineFailed), tp.firstLostError());
    try std.testing.expectEqualStrings("ForeignUnitCustomTpFault", err_name.last());
    try std.testing.expectEqualStrings("ForeignUnitCustomTpFault", tp.firstLostErrorName().?);

    // 3. Even if only `lost_err_code != 0` is visible without a name, must never call `@errorFromInt`.
    st.lost_err_name.reset();
    st.lost_err_code.store(@intFromError(error.OutOfMemory), .release);
    try std.testing.expectEqual(@as(?anyerror, error.EngineFailed), tp.firstLostError());
    try std.testing.expectEqualStrings("EngineFailed", tp.firstLostErrorName().?);
}

test "mlx.settledErrorName, LoadReport.setFailed, and LoadAttempt.Outcome.errorName preserve unmapped cross-unit error names" {
    err_name.clearLast();
    const mlx_err = err_name.toError("TensorFailure");
    try std.testing.expectEqual(error.TensorFailure, mlx_err);
    try std.testing.expectEqualStrings("TensorFailure", mlx.settledErrorName(mlx_err));

    err_name.clearLast();
    const custom_err = err_name.toError("CustomArchLoadError");
    try std.testing.expectEqual(error.EngineFailed, custom_err);
    try std.testing.expectEqualStrings("CustomArchLoadError", mlx.settledErrorName(custom_err));

    var rep: control_plane.LoadReport = .{};
    rep.setFailed(custom_err);
    try std.testing.expectEqualStrings("CustomArchLoadError", rep.failed.get().?);

    const outcome: model_registry.LoadAttempt.Outcome = .{ .failed = custom_err };
    try std.testing.expectEqualStrings("CustomArchLoadError", outcome.errorName().?);
}

test "cross-thread LoadRequest/LoadAttempt error name handoff resists stale caller last_tls bleed" {
    err_name.clearLast();
    // Caller thread previously hit an unrelated unmapped error (e.g. from probe()).
    const stale = err_name.toError("StaleProbeError");
    try std.testing.expectEqual(error.EngineFailed, stale);
    try std.testing.expectEqualStrings("StaleProbeError", err_name.last());

    var reg = try model_registry.ModelRegistry.init(std.testing.allocator, std.testing.io, null, 2, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m-cross-thread", "/tmp/m-cross-thread", 1);

    const TestReq = control_plane.LoadRequestFor(struct {});
    var req = TestReq{
        .entry = entry,
        .config = undefined,
        .tok = undefined,
        .chat_config = undefined,
        .model_dir = "",
    };

    // Worker thread fails with a DIFFERENT unmapped cross-unit error and captures err_name.format(err).
    const worker = try std.Thread.spawn(.{}, struct {
        fn run(r: *TestReq) void {
            const worker_err = err_name.toError("ActualServeLoadError");
            r.failed_name.set(err_name.format(worker_err));
            r.outcome = .{ .failed = worker_err };
        }
    }.run, .{&req});
    worker.join();

    // Caller thread still has stale TLS, yet outcomeErrorName + LoadAttempt.end + LoadReport all see the worker's error.
    try std.testing.expectEqualStrings("StaleProbeError", err_name.last());
    const captured = req.outcomeErrorName().?;
    try std.testing.expectEqualStrings("ActualServeLoadError", captured);

    var rep: control_plane.LoadReport = .{};
    rep.setFailedName(captured);
    try std.testing.expectEqualStrings("ActualServeLoadError", rep.failed.get().?);

    var attempt = reg.beginAttempt(entry);
    attempt.recordFailed(req.outcome.failed, captured);
    attempt.end();

    try std.testing.expectEqual(@TypeOf(entry.state).error_state, entry.state);
    try std.testing.expectEqualStrings("ActualServeLoadError", entry.error_name.?);
}

test "ArchVTable.state.slot_request.init_request cleans up allocated request on SlotRequest.create OOM" {
    if (comptime !@hasField(arch_meta.Tag, "mistral5")) return;
    const vt = arch_vtable.getOpt(.mistral5) orelse return;
    const sr_ops = vt.state.slot_request orelse return;
    const init_req = sr_ops.init_request orelse return;
    const fixture_json = (@import("arch/chat_vtable.zig").getOpt(.mistral5) orelse return).fixture_config orelse return;

    var cfg = try model_parse.parseConfigFromJson(std.testing.allocator, fixture_json);
    defer cfg.deinit(std.testing.allocator);

    // Exhaustively fail every allocation index 0..31 so both `initServed` internal allocations
    // and the final `handles.SlotRequest.create` allocation hit `OutOfMemory`, verifying
    // `req.deinit()` runs and zero bytes leak in `std.testing.allocator`.
    var saw_success = false;
    var saw_oom = false;
    for (0..32) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        const res = init_req(failing.allocator(), &cfg).unwrap();
        if (res) |opt_sr| {
            saw_success = true;
            if (opt_sr) |sr_const| {
                var sr = sr_const;
                sr.deinit();
            }
            break;
        } else |e| {
            try std.testing.expectEqual(error.OutOfMemory, e);
            saw_oom = true;
        }
    }
    try std.testing.expect(saw_oom);
    try std.testing.expect(saw_success);
}

test "tp.ErrorNameLatch: err_name.toError survives reset+relatch and get/reset spin through state==1" {
    var latch: tp.ErrorNameLatch = .{};
    err_name.clearLast();

    latch.latch("VeryLongUnmappedTransportFault");
    const first_err = err_name.toError(latch.get().?);
    try std.testing.expectEqual(error.EngineFailed, first_err);
    latch.reset();
    latch.latch("ShortErr");
    try std.testing.expectEqualStrings("VeryLongUnmappedTransportFault", err_name.format(first_err));

    latch.reset();
    latch.state.store(1, .release);
    const writer = try std.Thread.spawn(.{}, struct {
        fn run(l: *tp.ErrorNameLatch) void {
            std.Io.sleep(std.Io.Threaded.global_single_threaded.io(), .fromMilliseconds(2), .awake) catch {};
            const msg = "JacclQpErrorState";
            @memcpy(l.buf[0..msg.len], msg);
            l.len = msg.len;
            l.state.store(2, .release);
        }
    }.run, .{&latch});
    const observed = latch.get();
    writer.join();
    try std.testing.expect(observed != null);
    try std.testing.expectEqualStrings("JacclQpErrorState", observed.?);
    try std.testing.expectEqual(error.JacclQpErrorState, err_name.toError(observed.?));

    latch.reset();
    latch.state.store(1, .release);
    const writer2 = try std.Thread.spawn(.{}, struct {
        fn run(l: *tp.ErrorNameLatch) void {
            std.Io.sleep(std.Io.Threaded.global_single_threaded.io(), .fromMilliseconds(2), .awake) catch {};
            const msg = "JacclPeerFailed";
            @memcpy(l.buf[0..msg.len], msg);
            l.len = msg.len;
            l.state.store(2, .release);
        }
    }.run, .{&latch});
    latch.reset();
    writer2.join();
    try std.testing.expectEqual(@as(?[]const u8, null), latch.get());
}

test "engram cross-unit ABI: verifySigs, layout parity, and Engram error name marshaling" {
    comptime {
        unit_call.verifySigs(engram_store_call.Sigs, engram_exports.store_fns);
        unit_call.verifySigs(engram_call.Sigs, engram_exports.engram_fns);
    }

    // Every Engram error returned across `engram.o` must survive `err_name.toError` intact.
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "EngramGeometry", .err = error.EngramGeometry },
        .{ .name = "EngramRead", .err = error.EngramRead },
        .{ .name = "EngramReadTimeout", .err = error.EngramReadTimeout },
        .{ .name = "EngramShard", .err = error.EngramShard },
        .{ .name = "EngramTableGeometry", .err = error.EngramTableGeometry },
        .{ .name = "EngramTableHeader", .err = error.EngramTableHeader },
        .{ .name = "EngramTableMissing", .err = error.EngramTableMissing },
        .{ .name = "EngramTableRows", .err = error.EngramTableRows },
        .{ .name = "EngramTableSize", .err = error.EngramTableSize },
        .{ .name = "EngramTableSplit", .err = error.EngramTableSplit },
        .{ .name = "EngramRowCacheEmpty", .err = error.EngramRowCacheEmpty },
        .{ .name = "MissingScales", .err = error.MissingScales },
        .{ .name = "FillOpenFailed", .err = error.FillOpenFailed },
        .{ .name = "FillReadFailed", .err = error.FillReadFailed },
        .{ .name = "FillShortRead", .err = error.FillShortRead },
        .{ .name = "FillSpanPastEof", .err = error.FillSpanPastEof },
        .{ .name = "FillBounceUnavailable", .err = error.FillBounceUnavailable },
        .{ .name = "FillCancelled", .err = error.FillCancelled },
        .{ .name = "FillTimeout", .err = error.FillTimeout },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }

    // Smoke-check value-type roundtrip through `engram_store_types.RowCache` facade.
    var rc = try engram_store_types.RowCache.init(std.testing.allocator, 16, 8, 0);
    defer rc.deinit();
    try std.testing.expectEqual(@as(usize, 16), rc.keys.len);
    try std.testing.expectEqual(@as(u32, 8), rc.wl);
    try std.testing.expectEqual(@as(u32, 0), rc.sl);
}

test "media cross-unit ABI: verifySigs, layout parity, and media/vision/WebP error name marshaling" {
    comptime {
        unit_call.verifySigs(media_call.Sigs, media_exports.fns);
    }

    // Every media/vision/WebP/request-field error returned across `media.o` must survive `err_name.toError` intact.
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "ImageUndecodable", .err = error.ImageUndecodable },
        .{ .name = "MediaLayoutUnsupported", .err = error.MediaLayoutUnsupported },
        .{ .name = "MediaRefused", .err = error.MediaRefused },
        .{ .name = "NoPatchGridEncoder", .err = error.NoPatchGridEncoder },
        .{ .name = "NoVideoEncoder", .err = error.NoVideoEncoder },
        .{ .name = "MissingVisionWeights", .err = error.MissingVisionWeights },
        .{ .name = "DynamicVisionUnsupported", .err = error.DynamicVisionUnsupported },
        .{ .name = "UnexpectedQuantizeOutput", .err = error.UnexpectedQuantizeOutput },
        .{ .name = "InvalidResampleCoefficients", .err = error.InvalidResampleCoefficients },
        .{ .name = "InvalidImageDimensions", .err = error.InvalidImageDimensions },
        .{ .name = "InvalidMessages", .err = error.InvalidMessages },
        .{ .name = "MessageWrongShape", .err = error.MessageWrongShape },
        .{ .name = "ContentWrongType", .err = error.ContentWrongType },
        .{ .name = "Refused", .err = error.Refused },
        .{ .name = "BufferTooSmall", .err = error.BufferTooSmall },
        .{ .name = "CorruptBitstream", .err = error.CorruptBitstream },
        .{ .name = "DimensionsTooLarge", .err = error.DimensionsTooLarge },
        .{ .name = "Truncated", .err = error.Truncated },
        .{ .name = "UnsupportedFormat", .err = error.UnsupportedFormat },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }

    // Smoke-check value-type roundtrip through `media_types.WireMessages` & `skippedMedia` facade.
    var wire = media_types.WireMessages.init(std.testing.allocator);
    defer wire.deinit();
    try std.testing.expectEqual(@as(?media_types.MediaFault, null), wire.media.refusal());

    const blocks = [_]media_types.MediaBlock{
        .{ .kind = .image, .rows = 4 },
        .{ .kind = .video, .rows = 8 },
    };
    const skip = media_types.skippedMedia(&blocks, 5);
    try std.testing.expectEqual(@as(usize, 1), skip.blocks);
    try std.testing.expectEqual(@as(usize, 1), skip.images);
    try std.testing.expectEqual(@as(usize, 0), skip.videos);
    try std.testing.expectEqual(@as(usize, 4), skip.rows);
}

test "server_api_{infer,admin} / host_net_tls / host_cli_ops / mcp cross-unit ABI: verifySigs, TurnModels C-ABI error marshaling, and HTTP/WS/CLI/MCP error names" {
    comptime {
        unit_call.verifySigs(server_api_infer_call.Sigs, server_api_infer_exports.fns);
        unit_call.verifySigs(server_api_admin_call.Sigs, server_api_admin_exports.fns);
        unit_call.verifySigs(host_http_call.ApiSigs, host_net_tls_exports.api_fns);
        unit_call.verifySigs(host_http_call.HttpSigs, host_net_tls_exports.http_fns);
        unit_call.verifySigs(cli_ops_call.Sigs, cli_ops_exports.fns);
        unit_call.verifySigs(mcp_call.Sigs, mcp_exports.fns);
        err_name.assertNoRawErrors(host_http_call.UpdateRelease);
        const hold_cc = @typeInfo(@typeInfo(server_api_types.HoldCAbiFn).pointer.child).@"fn".attrs.@"callconv";
        const rel_cc = @typeInfo(@typeInfo(server_api_types.ReleaseCAbiFn).pointer.child).@"fn".attrs.@"callconv";
        if (!hold_cc.eql(.c) or !rel_cc.eql(.c)) @compileError("TurnModels C-ABI callbacks must use callconv(.c)");
        if (std.meta.declarations(server_api_infer_call.Sigs).len != std.meta.declarations(server_api_infer_exports.fns).len)
            @compileError("server_api_infer Sigs/fns count mismatch");
        if (std.meta.declarations(server_api_admin_call.Sigs).len != std.meta.declarations(server_api_admin_exports.fns).len)
            @compileError("server_api_admin Sigs/fns count mismatch");
        if (std.meta.declarations(host_http_call.ApiSigs).len != std.meta.declarations(host_net_tls_exports.api_fns).len)
            @compileError("host_net_tls ApiSigs/api_fns count mismatch");
        if (std.meta.declarations(host_http_call.HttpSigs).len != std.meta.declarations(host_net_tls_exports.http_fns).len)
            @compileError("host_net_tls HttpSigs/http_fns count mismatch");
    }

    // Verify TurnModels C-ABI adapter preserves both Known errors and unmapped foreign errors via err_name.
    const Stub = struct {
        fn holdKnown(_: std.mem.Allocator, _: *server_api_types.Conn, _: []const u8) anyerror!?*server_api_types.LoadedModel {
            return error.UnknownModelId;
        }
        fn holdUnmapped(_: std.mem.Allocator, _: *server_api_types.Conn, _: []const u8) anyerror!?*server_api_types.LoadedModel {
            return error.CustomWsHoldFault;
        }
        fn releaseNoop(_: *server_api_types.LoadedModel) void {}
    };
    var dummy_conn: server_api_types.Conn = undefined;
    dummy_conn.init(.{ .socket = .{ .handle = -1, .address = .{ .ip4 = .loopback(0) } } }, std.testing.io);
    const known_tm = server_api_types.cAbiTurnModels(Stub.holdKnown, Stub.releaseNoop, null);
    try expectError(error.UnknownModelId, known_tm.acquire(std.testing.allocator, &dummy_conn, "m"));

    err_name.clearLast();
    const unmapped_tm = server_api_types.cAbiTurnModels(Stub.holdUnmapped, Stub.releaseNoop, null);
    try expectError(error.EngineFailed, unmapped_tm.acquire(std.testing.allocator, &dummy_conn, "m"));
    try std.testing.expectEqualStrings("CustomWsHoldFault", err_name.last());

    // Every HTTP/WS/API error crossing `server_api.o` <-> `host.o` must survive `err_name.toError` intact.
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "BrokenPipe", .err = error.BrokenPipe },
        .{ .name = "ConnectionResetByPeer", .err = error.ConnectionResetByPeer },
        .{ .name = "SendTimedOut", .err = error.SendTimedOut },
        .{ .name = "ReadStalled", .err = error.ReadStalled },
        .{ .name = "BadChunk", .err = error.BadChunk },
        .{ .name = "BadFraming", .err = error.BadFraming },
        .{ .name = "FramingOverAllowance", .err = error.FramingOverAllowance },
        .{ .name = "UnsupportedCoding", .err = error.UnsupportedCoding },
        .{ .name = "WsClosed", .err = error.WsClosed },
        .{ .name = "WsFraming", .err = error.WsFraming },
        .{ .name = "WsHandshake", .err = error.WsHandshake },
        .{ .name = "WsProtocol", .err = error.WsProtocol },
        .{ .name = "WsTooLarge", .err = error.WsTooLarge },
        .{ .name = "WsVersion", .err = error.WsVersion },
        .{ .name = "ModelDeleting", .err = error.ModelDeleting },
        .{ .name = "ModelNotLoaded", .err = error.ModelNotLoaded },
        .{ .name = "MissingCallId", .err = error.MissingCallId },
        .{ .name = "MissingToolName", .err = error.MissingToolName },
        .{ .name = "MissingToolUseId", .err = error.MissingToolUseId },
        .{ .name = "OpenedCallMoved", .err = error.OpenedCallMoved },
        .{ .name = "TooManyInputItems", .err = error.TooManyInputItems },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }

    // Smoke-check `webui_indexHtml` through `server_api_admin_exports.fns` directly.
    try std.testing.expect(server_api_admin_exports.fns.webui_indexHtml().len > 0);
}

test "WsBridge.sendTextC marshals Known and unmapped errors across units and captures terminal status" {
    const Sink = struct {
        calls: usize = 0,
        last_len: usize = 0,

        fn sendOk(impl: *anyopaque, data: []const u8) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(impl));
            self.calls += 1;
            self.last_len = data.len;
        }

        fn sendKnown(_: *anyopaque, _: []const u8) anyerror!void {
            return error.WriteFailed;
        }

        fn sendUnmapped(_: *anyopaque, _: []const u8) anyerror!void {
            return error.CustomWsSendFault;
        }
    };

    var sink: Sink = .{};
    var ok_bridge: http_conn.WsBridge = .{
        .impl = &sink,
        .sendTextC = http_conn.WsBridge.cAbiSendText(Sink.sendOk),
        .allocator = std.testing.allocator,
    };
    defer ok_bridge.reset();
    const terminal_frame = "{\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}";
    try ok_bridge.sendText(terminal_frame);
    try std.testing.expectEqual(@as(usize, 1), sink.calls);
    try std.testing.expectEqual(terminal_frame.len, sink.last_len);
    try std.testing.expectEqualStrings("completed", ok_bridge.captured_status.?);

    var known_bridge: http_conn.WsBridge = .{
        .impl = &sink,
        .sendTextC = http_conn.WsBridge.cAbiSendText(Sink.sendKnown),
    };
    try expectError(error.WriteFailed, known_bridge.sendText("hi"));

    err_name.clearLast();
    var unmapped_bridge: http_conn.WsBridge = .{
        .impl = &sink,
        .sendTextC = http_conn.WsBridge.cAbiSendText(Sink.sendUnmapped),
    };
    try expectError(error.EngineFailed, unmapped_bridge.sendText("hi"));
    try std.testing.expectEqualStrings("CustomWsSendFault", err_name.last());
}

test "Conn.rebindLocalIoIf rebinds io/reader/writer vtables, preserves buffer state, and translates latched errors on restore" {
    const io = std.testing.io;
    var sv: [2]std.posix.socket_t = undefined;
    if (std.posix.errno(std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &sv)) != .SUCCESS) {
        return error.SocketPairFailed;
    }
    defer _ = std.posix.system.close(sv[0]);
    defer _ = std.posix.system.close(sv[1]);

    const conn = try std.testing.allocator.create(http_conn.Conn);
    defer std.testing.allocator.destroy(conn);
    http_conn.Conn.init(conn, .{ .socket = .{ .handle = sv[0], .address = .{ .ip4 = .loopback(0) } } }, io);

    // Simulate foreign compile unit's vtables on io, read_state, and write_state, plus buffered reader state.
    var foreign_io_vt: std.Io.VTable = io.vtable.*;
    const foreign_io: std.Io = .{ .userdata = io.userdata, .vtable = &foreign_io_vt };
    var foreign_r_vt: std.Io.Reader.VTable = conn.read_state.interface.vtable.*;
    var foreign_w_vt: std.Io.Writer.VTable = conn.write_state.interface.vtable.*;

    conn.io = foreign_io;
    conn.read_state.io = foreign_io;
    conn.read_state.interface.vtable = &foreign_r_vt;
    conn.read_state.interface.seek = 3;
    conn.read_state.interface.end = 11;
    conn.write_state.io = foreign_io;
    conn.write_state.interface.vtable = &foreign_w_vt;

    {
        const guard = conn.rebindLocalIoIf(true);
        defer guard.restore();

        // All three vtables rebound to local unit, buffered reader offsets preserved.
        try std.testing.expect(conn.io.vtable != &foreign_io_vt);
        try std.testing.expectEqual(io.vtable, conn.io.vtable);
        try std.testing.expectEqual(io.vtable, conn.read_state.io.vtable);
        try std.testing.expect(conn.read_state.interface.vtable != &foreign_r_vt);
        try std.testing.expectEqual(@as(usize, 3), conn.read_state.interface.seek);
        try std.testing.expectEqual(@as(usize, 11), conn.read_state.interface.end);
        try std.testing.expectEqual(io.vtable, conn.write_state.io.vtable);
        try std.testing.expect(conn.write_state.interface.vtable != &foreign_w_vt);

        // Simulate read & write errors latched while inside the foreign unit.
        conn.read_state.err = error.ConnectionResetByPeer;
        conn.write_state.latchError(error.BrokenPipe);
    }

    // Original vtables restored; raw foreign error IDs cleared; error names preserved safely.
    try std.testing.expectEqual(@as(*const std.Io.VTable, &foreign_io_vt), conn.io.vtable);
    try std.testing.expectEqual(@as(*const std.Io.VTable, &foreign_io_vt), conn.read_state.io.vtable);
    try std.testing.expectEqual(@as(*const std.Io.Reader.VTable, &foreign_r_vt), conn.read_state.interface.vtable);
    try std.testing.expectEqual(@as(*const std.Io.VTable, &foreign_io_vt), conn.write_state.io.vtable);
    try std.testing.expectEqual(@as(*const std.Io.Writer.VTable, &foreign_w_vt), conn.write_state.interface.vtable);

    try std.testing.expectEqual(@as(?std.Io.net.Stream.Reader.Error, null), conn.read_state.err);
    try std.testing.expectEqualStrings("ConnectionResetByPeer", conn.readErrorName().?);
    try std.testing.expectEqual(@as(?anyerror, null), conn.write_state.rawError());
    try std.testing.expect(conn.write_state.hasError());
    try std.testing.expectEqualStrings("BrokenPipe", conn.write_state.errorName().?);
}

test "mlx.routed_ops and shared tensor/types ABI match across mlx, storage, and api" {
    const tensor_types = @import("tensor/types.zig");
    const storage = @import("tensor/storage.zig");
    const api = @import("tensor/api.zig");

    mlx.verifyRoutedOps();
    try std.testing.expectEqual(@as(usize, 109), mlx.routed_ops.len);

    comptime {
        if (storage.Dtype != tensor_types.Dtype) @compileError("storage.Dtype != tensor/types.Dtype");
        if (api.Arr != tensor_types.Array) @compileError("api.Arr != tensor/types.Array");
        if (api.Stream != tensor_types.Stream) @compileError("api.Stream != tensor/types.Stream");
        if (api.Dtype != tensor_types.Dtype) @compileError("api.Dtype != tensor/types.Dtype");
        if (@typeInfo(tensor_types.Dtype).@"enum".tag_type != c_int) @compileError("tensor/types.Dtype backing int != c_int");
    }
}

test "cooler_call: 1-to-1 symbol_names parity with cooler_unit.fns (567 entries) and abiSigHex discrimination" {
    const cooler_call = @import("cooler_call.zig");
    const cooler_unit = @import("cooler_unit.zig");

    comptime cooler_unit.verifyExports();
    const sym_decls = comptime std.meta.declarations(cooler_call.symbol_names);
    const fn_decls = comptime std.meta.declarations(cooler_unit.fns);
    try std.testing.expectEqual(@as(usize, 567), sym_decls.len);
    try std.testing.expectEqual(sym_decls.len, fn_decls.len);

    // `unit_call.abiSigHex` is deterministic and discriminates param count, param layout, return
    // payload, and error-union status.
    try std.testing.expectEqualStrings(&unit_call.abiSigHex(fn (u32) void), &unit_call.abiSigHex(fn (u32) void));
    try std.testing.expect(!std.mem.eql(u8, &unit_call.abiSigHex(fn (u32) void), &unit_call.abiSigHex(fn (u64) void)));
    try std.testing.expect(!std.mem.eql(u8, &unit_call.abiSigHex(fn (u32) void), &unit_call.abiSigHex(fn (u32, u32) void)));
    try std.testing.expect(!std.mem.eql(u8, &unit_call.abiSigHex(fn (u32) u32), &unit_call.abiSigHex(fn (u32) anyerror!u32)));
    try std.testing.expect(!std.mem.eql(u8, &unit_call.abiSigHex(fn (u32) u32), &unit_call.abiSigHex(fn (u32) u64)));
}

test "cooler_call: validateHorizontalGridParams guards zero-div and OOB threadgroup counts" {
    const Grid = mlx.HorizontalGridParams;

    // Valid 2-arm (b_first=0 and b_first=1) and 1-arm-empty grids.
    const ok_both = Grid.init(8, 2, 4, 1, false);
    try mlx.engine.validateHorizontalGridParams(&ok_both, 20 * 128, 128);
    const ok_bfirst = Grid.init(8, 2, 4, 1, true);
    try mlx.engine.validateHorizontalGridParams(&ok_bfirst, 20 * 128, 128);
    const ok_only_a: Grid = .{ .ax = 4, .ay = 1, .bx = 0, .by = 0, .na = 4, .nb = 0, .b_first = 0 };
    try mlx.engine.validateHorizontalGridParams(&ok_only_a, 4 * 128, 128);
    const ok_only_b: Grid = .{ .ax = 0, .ay = 0, .bx = 4, .by = 1, .na = 0, .nb = 4, .b_first = 1 };
    try mlx.engine.validateHorizontalGridParams(&ok_only_b, 4 * 128, 128);

    // Reject empty grid, zero-divisor dimensions, and OOB threadgroup count > na + nb.
    const empty: Grid = .{};
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&empty, 128, 128));
    const bad_ax: Grid = .{ .ax = 0, .ay = 2, .bx = 4, .by = 1, .na = 4, .nb = 4, .b_first = 0 };
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&bad_ax, 8 * 128, 128));
    const bad_ay: Grid = .{ .ax = 2, .ay = 0, .bx = 4, .by = 1, .na = 4, .nb = 4, .b_first = 0 };
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&bad_ay, 8 * 128, 128));
    const bad_bx: Grid = .{ .ax = 2, .ay = 2, .bx = 0, .by = 1, .na = 4, .nb = 4, .b_first = 0 };
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&bad_bx, 8 * 128, 128));
    const bad_by: Grid = .{ .ax = 2, .ay = 2, .bx = 4, .by = 0, .na = 4, .nb = 4, .b_first = 0 };
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&bad_by, 8 * 128, 128));
    try expectError(error.TensorShape, mlx.engine.validateHorizontalGridParams(&ok_both, 21 * 128, 128));
}

test "err_name: centralized Known binary-search lookup round-trips every Known error and handles edge cases" {
    @setEvalBranchQuota(50_000);
    err_name.clearLast();
    const Entry = struct { name: []const u8, err: err_name.Known };
    const entries = comptime blk: {
        const names = @typeInfo(err_name.Known).error_set.error_names.?;
        var arr: [names.len]Entry = undefined;
        for (names, 0..) |ename, i| {
            arr[i] = .{ .name = ename, .err = @field(err_name.Known, ename) };
        }
        break :blk arr;
    };
    var seen_indices: [entries.len]bool = @splat(false);
    for (entries) |entry| {
        const idx = err_name.lookupKnownIndex(entry.name);
        try std.testing.expect(idx < entries.len);
        try std.testing.expect(!seen_indices[idx]);
        seen_indices[idx] = true;
        try std.testing.expectEqual(@as(anyerror, entry.err), err_name.toError(entry.name));
        try std.testing.expectEqual(@as(?err_name.Known, entry.err), err_name.tryToErrorSet(err_name.Known, entry.name));
    }
    for (seen_indices) |s| try std.testing.expect(s);
    try std.testing.expectEqualStrings("", err_name.last());

    // Empty and unknown names map to EngineFailed and preserve exact name in last().
    try std.testing.expectEqual(std.math.maxInt(u16), err_name.lookupKnownIndex(""));
    try std.testing.expectEqual(std.math.maxInt(u16), err_name.lookupKnownIndex("AaaBeforeFirst"));
    try std.testing.expectEqual(std.math.maxInt(u16), err_name.lookupKnownIndex("ZzzAfterLast"));
    try std.testing.expectEqual(@as(?err_name.Known, null), err_name.tryToErrorSet(err_name.Known, "NonExistentErr"));
    try std.testing.expectEqualStrings("", err_name.last());

    // 1-element SortedErrorTable boundary cases.
    const OnlyOne = error{OnlyOne};
    try std.testing.expectEqual(@as(?OnlyOne, null), err_name.tryToErrorSet(OnlyOne, ""));
    try std.testing.expectEqual(@as(?OnlyOne, null), err_name.tryToErrorSet(OnlyOne, "Aaa"));
    try std.testing.expectEqual(@as(?OnlyOne, error.OnlyOne), err_name.tryToErrorSet(OnlyOne, "OnlyOne"));
    try std.testing.expectEqual(@as(?OnlyOne, null), err_name.tryToErrorSet(OnlyOne, "Zzz"));
    try std.testing.expectEqualStrings("", err_name.last());

    const empty_set_res = err_name.toErrorSet(error{}, "AnyError");
    try std.testing.expectEqual(error.EngineFailed, empty_set_res);
    try std.testing.expectEqualStrings("AnyError", err_name.last());
}

test "text_chat cross-unit ABI: verifySigs, layout parity, and text/template/grammar error marshaling" {
    comptime {
        unit_call.verifySigs(text_chat_call.Sigs, text_chat_exports.fns);
    }

    // Representative text, template, tokenizer, schema, regex, and protocol errors crossing `text_chat.o`.
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "ChatTemplateInvalid", .err = error.ChatTemplateInvalid },
        .{ .name = "ChatTemplateUnusable", .err = error.ChatTemplateUnusable },
        .{ .name = "ChatRoleUnknown", .err = error.ChatRoleUnknown },
        .{ .name = "ChatTaskUnsupported", .err = error.ChatTaskUnsupported },
        .{ .name = "ChatNeedsUserTurn", .err = error.ChatNeedsUserTurn },
        .{ .name = "ContinuationDropsThought", .err = error.ContinuationDropsThought },
        .{ .name = "InvalidTokenizerConfig", .err = error.InvalidTokenizerConfig },
        .{ .name = "InvalidTokenizerJson", .err = error.InvalidTokenizerJson },
        .{ .name = "UnsupportedTekkenConfig", .err = error.UnsupportedTekkenConfig },
        .{ .name = "InvalidSchema", .err = error.InvalidSchema },
        .{ .name = "GrammarRejected", .err = error.GrammarRejected },
        .{ .name = "InvalidProtocolTransition", .err = error.InvalidProtocolTransition },
        .{ .name = "InvalidProtocolPayload", .err = error.InvalidProtocolPayload },
        .{ .name = "UnsupportedPhase", .err = error.UnsupportedPhase },
        .{ .name = "InvalidPattern", .err = error.InvalidPattern },
        .{ .name = "UnsupportedConstruct", .err = error.UnsupportedConstruct },
        .{ .name = "RegexTooDeep", .err = error.RegexTooDeep },
        .{ .name = "TemplateSyntax", .err = error.TemplateSyntax },
        .{ .name = "TemplateRuntime", .err = error.TemplateRuntime },
        .{ .name = "TemplateRaised", .err = error.TemplateRaised },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }

    // Smoke-check value/handle round-trips through `text_chat` facade.
    var tok = text_chat.tokenizer.Tokenizer.initEmpty(std.testing.allocator);
    defer text_chat.tokenizer.deinitTestTokenizer(&tok);
    try tok.addTestToken(1, "hello");
    try std.testing.expectEqual(@as(usize, 2), tok.definedVocabSize());

    // Speller round-trip via C-ABI `tokenizer_isAddedId` + `tokenizer_spellDecodeInto` (including TokenWithoutText).
    const sp = tok.speller();
    var spell_buf = std.ArrayList(u8).empty;
    defer spell_buf.deinit(std.testing.allocator);
    try sp.decode(sp.ctx, std.testing.allocator, &.{1}, &spell_buf);
    try std.testing.expectEqualStrings("hello", spell_buf.items);
    try expectError(error.TokenWithoutText, sp.decode(sp.ctx, std.testing.allocator, &.{999}, &spell_buf));

    // `tokenBytes_init` OOM safety: every fail_index must clean up without double-free or leak.
    for (0..12) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_idx });
        if (text_chat.token_mask.TokenBytes.init(failing.allocator(), &.{ "{", "}", null }, 2)) |tb_val| {
            var tb = tb_val;
            tb.deinit();
            break;
        } else |e| {
            try std.testing.expectEqual(error.OutOfMemory, e);
        }
    }

    var tc_cache = text_chat.tokenize_cache.TokenizeCache.init(std.testing.allocator, 4);
    defer tc_cache.deinit();
    try std.testing.expectEqual(@as(usize, 0), tc_cache.entryCount());

    const prev_auto = text_chat.reply.getToolAutocorrect();
    defer text_chat.reply.setToolAutocorrect(prev_auto);
    text_chat.reply.setToolAutocorrect(false);
    try std.testing.expect(!text_chat.reply.getToolAutocorrect());
}

test "err_name.Known preserves trellis, cooler, prefix/disk, and offline cross-unit errors" {
    err_name.clearLast();
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "NonStqCodebook", .err = error.NonStqCodebook },
        .{ .name = "NonStqConfigObject", .err = error.NonStqConfigObject },
        .{ .name = "BadTrellisShape", .err = error.BadTrellisShape },
        .{ .name = "BadTrellisDtype", .err = error.BadTrellisDtype },
        .{ .name = "BadTrellisGroup", .err = error.BadTrellisGroup },
        .{ .name = "InvalidExpertTensor", .err = error.InvalidExpertTensor },
        .{ .name = "GemmScopeOpen", .err = error.GemmScopeOpen },
        .{ .name = "KldNeedsTf32Off", .err = error.KldNeedsTf32Off },
        .{ .name = "KldTf32AlreadyRead", .err = error.KldTf32AlreadyRead },
        .{ .name = "KldEnvironmentFailed", .err = error.KldEnvironmentFailed },
        .{ .name = "DiskCacheCorruptChunk", .err = error.DiskCacheCorruptChunk },
        .{ .name = "DiskCacheCorruptRing", .err = error.DiskCacheCorruptRing },
        .{ .name = "SymlinkRejected", .err = error.SymlinkRejected },
        .{ .name = "UnknownTicket", .err = error.UnknownTicket },
        .{ .name = "BlockTooLarge", .err = error.BlockTooLarge },
        .{ .name = "VfsCorrupt", .err = error.VfsCorrupt },
        .{ .name = "VfsBroken", .err = error.VfsBroken },
        .{ .name = "InputOutput", .err = error.InputOutput },
        .{ .name = "CalibCaptureOpenFailed", .err = error.CalibCaptureOpenFailed },
        .{ .name = "CalibCaptureRowsMissing", .err = error.CalibCaptureRowsMissing },
        .{ .name = "CalibCaptureWriteFailed", .err = error.CalibCaptureWriteFailed },
        .{ .name = "CaptureNeedsResidentExperts", .err = error.CaptureNeedsResidentExperts },
        .{ .name = "HeaderMalformed", .err = error.HeaderMalformed },
        .{ .name = "Canceled", .err = error.Canceled },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }
    try std.testing.expectEqualStrings("", err_name.last());
}

test "sched_types.SlotView.asConst preserves allocator, eos_token_ids, and cache_key" {
    const sched_types = @import("arch/sched_types.zig");
    const trunk = @import("trunk.zig");
    const model_handle = @import("model_handle.zig");
    const generate = @import("generate.zig");

    var dummy_raw: u8 = 0;
    var kv: trunk.KVCache = undefined;
    var moe_off: usize = 7;
    var req: ?sched_types.NativeRequest = null;
    var ctx: model_handle.ForwardCtx = undefined;
    var gen: ?generate.Generator = null;
    var err_code: ?[]const u8 = null;
    const cancelled = std.atomic.Value(bool).init(false);
    const eos = [_]u32{ 1, 2, 151645 };

    const view: sched_types.SlotView = .{
        .raw = @ptrCast(&dummy_raw),
        .allocator = std.testing.allocator,
        .eos_token_ids = &eos,
        .request_id = 42,
        .cache = &kv,
        .moe_seq_offset = &moe_off,
        .request = &req,
        .ctx = &ctx,
        .legacy_gen = &gen,
        .cache_key = 0xfeedfacecafebeef,
        .error_code = &err_code,
        .cancelled = &cancelled,
    };

    const cv = view.asConst();
    try std.testing.expectEqual(view.allocator.ptr, cv.allocator.ptr);
    try std.testing.expectEqual(view.allocator.vtable, cv.allocator.vtable);
    try std.testing.expectEqualSlices(u32, &eos, cv.eos_token_ids);
    try std.testing.expectEqual(@as(u64, 0xfeedfacecafebeef), cv.cache_key);
}

test "vtable_builder.buildState.ctx_for_slot does not leak foreign request_ptr on mismatched SlotRequest tag" {
    const tags = comptime std.meta.tags(arch_meta.Tag);
    if (comptime tags.len < 2) return;
    const handles = @import("arch/handles.zig");
    const vtable_builder = @import("arch/vtable_builder.zig");

    const DummyReq = struct {
        offset: usize = 0,
        pub fn deinit(_: *@This()) void {}
        pub fn reset(_: *@This()) void {}
        pub fn residentBytes(_: *const @This()) u64 {
            return 0;
        }
    };
    const FakeMod = struct {
        pub const Ctx = struct {
            request: ?*DummyReq = null,
        };
        pub const sched = struct {};
    };

    const dst_tag = tags[0];
    const foreign_tag = tags[1];
    const st = comptime vtable_builder.buildState(dst_tag, FakeMod);
    const ctx_for_slot = st.slot_request.?.ctx_for_slot;

    var own_req = try handles.SlotRequest.create(dst_tag, std.testing.allocator, DummyReq{ .offset = 5 });
    defer own_req.deinit();
    const own_ctx = ctx_for_slot(&own_req);
    try std.testing.expectEqual(@as(?*handles.SlotRequestOpaque, own_req.ptr), own_ctx.request_ptr);

    var foreign_req = try handles.SlotRequest.create(foreign_tag, std.testing.allocator, DummyReq{ .offset = 9 });
    defer foreign_req.deinit();
    const foreign_ctx = ctx_for_slot(&foreign_req);
    try std.testing.expectEqual(@as(?*handles.SlotRequestOpaque, null), foreign_ctx.request_ptr);
    try std.testing.expectEqual(@as(?*DummyReq, null), foreign_ctx.get(FakeMod.Ctx).?.request);
}

test "scheduler, model_load_billing, and trunk_kld cross-unit ABI: verifySigs and error marshaling" {
    comptime {
        unit_call.verifySigs(scheduler_call.Sigs, scheduler_exports.fns);
        unit_call.verifySigs(mlb_call.Sigs, mlb_exports.fns);
        unit_call.verifySigs(trunk_kld_call.Sigs, trunk_kld_exports.fns);
        trunk_kld_exports.verifyHashedExports();
    }

    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "PrefillDoesNotFit", .err = error.PrefillDoesNotFit },
        .{ .name = "WarmChunkDoesNotFit", .err = error.WarmChunkDoesNotFit },
        .{ .name = "CaptureNeedsResidentExperts", .err = error.CaptureNeedsResidentExperts },
        .{ .name = "InvalidWiredMargin", .err = error.InvalidWiredMargin },
        .{ .name = "InvalidSsdBudgetGb", .err = error.InvalidSsdBudgetGb },
        .{ .name = "InvalidMemoryBudgetGb", .err = error.InvalidMemoryBudgetGb },
        .{ .name = "InvalidWeightBudgetGb", .err = error.InvalidWeightBudgetGb },
        .{ .name = "ConflictingBudgetFlags", .err = error.ConflictingBudgetFlags },
        .{ .name = "WeightBudgetExceedsMemoryBudget", .err = error.WeightBudgetExceedsMemoryBudget },
        .{ .name = "BadFlagValue", .err = error.BadFlagValue },
        .{ .name = "ExpertStreamingRequired", .err = error.ExpertStreamingRequired },
        .{ .name = "ExpertStreamingMtpUnsupported", .err = error.ExpertStreamingMtpUnsupported },
        .{ .name = "WiredPinFailed", .err = error.WiredPinFailed },
        .{ .name = "UnknownModelId", .err = error.UnknownModelId },
        .{ .name = "PackDownloading", .err = error.PackDownloading },
        .{ .name = "Shutdown", .err = error.Shutdown },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }
}

test "kv_cache_io and expert_io_tp: verifySigs parity and comptime layout verification" {
    const kv_call = @import("kv_cache_io_call.zig");
    const kv_exports = @import("kv_cache_io_exports.zig");
    const exp_call = @import("expert_io_tp_call.zig");
    const exp_exports = @import("expert_io_tp_exports.zig");
    comptime {
        unit_call.verifySigs(kv_call.Sigs, kv_exports.fns);
        unit_call.verifySigs(exp_call.Sigs, exp_exports.Impl);
        err_name.assertNoRawErrors(kv_call.PointSink);
        err_name.assertNoRawErrors(kv_call.AbiSpeller);
    }
    // Verify `expert_usage.Error` variants marshal faithfully across `expert_io_tp.o`.
    for ([_]struct { name: []const u8, err: anyerror }{
        .{ .name = "DropExpertTooMany", .err = error.DropExpertTooMany },
        .{ .name = "DropRouterTooWide", .err = error.DropRouterTooWide },
        .{ .name = "ExpertUsageMalformed", .err = error.ExpertUsageMalformed },
        .{ .name = "ExpertUsageMissing", .err = error.ExpertUsageMissing },
        .{ .name = "ExpertUsageShape", .err = error.ExpertUsageShape },
        .{ .name = "ExpertUsageVersion", .err = error.ExpertUsageVersion },
    }) |tc| {
        try std.testing.expectEqual(tc.err, err_name.toError(tc.name));
    }
}

test "cross-unit callback structs and export params use callconv(.c) and zero raw errors" {
    const services = @import("scheduler/services.zig");
    const media_state = @import("media_state.zig");
    const mcp_types = @import("mcp_types.zig");
    const kv_call = @import("kv_cache_io_call.zig");
    const exp_call = @import("expert_io_tp_call.zig");
    const reg_mod = @import("model_registry.zig");

    const Check = struct {
        fn isCabiFnPtr(comptime T: type) bool {
            const inner = switch (@typeInfo(T)) {
                .optional => |o| o.child,
                else => T,
            };
            const p = @typeInfo(inner);
            if (p != .pointer) return true;
            const c = @typeInfo(p.pointer.child);
            if (c != .@"fn") return true;
            return c.@"fn".attrs.@"callconv".eql(.c);
        }

        fn returnsRawError(comptime T: type) bool {
            const inner = switch (@typeInfo(T)) {
                .optional => |o| o.child,
                else => T,
            };
            const p = @typeInfo(inner);
            if (p != .pointer) return false;
            const c = @typeInfo(p.pointer.child);
            if (c != .@"fn") return false;
            const rt = c.@"fn".return_type orelse return false;
            return @typeInfo(rt) == .error_union;
        }

        fn checkStruct(comptime S: type) usize {
            var bad: usize = 0;
            const st = @typeInfo(S).@"struct";
            inline for (st.field_types) |ftype| {
                if (!isCabiFnPtr(ftype)) bad += 1;
                if (returnsRawError(ftype)) bad += 1;
            }
            return bad;
        }
    };

    var violations: usize = 0;
    violations += Check.checkStruct(services.AdmissionHooks);
    violations += Check.checkStruct(media_state.VisionHooks);
    violations += Check.checkStruct(services.StorageHooks);
    violations += Check.checkStruct(services.ThinkingHooks);
    violations += Check.checkStruct(services.ActivityHooks);
    violations += Check.checkStruct(services.SpecHooks);
    violations += Check.checkStruct(mcp_types.ServerHooks);

    // model_registry gate callbacks cross host -> model_load_billing.
    inline for (.{ "load_gate", "active_download_gate", "active_download_any" }) |fname| {
        const FT = @FieldType(reg_mod.ModelRegistry, fname);
        if (!Check.isCabiFnPtr(FT)) violations += 1;
        if (Check.returnsRawError(FT)) violations += 1;
    }

    // Raw callback parameters on kv_cache_io_call and expert_io_tp_call.
    inline for (.{
        @typeInfo(kv_call.Sigs.hc_evictLruToAdmitProtecting).@"fn".param_types[3].?,
        @typeInfo(kv_call.Sigs.kdc_writeSegments).@"fn".param_types[5].?,
        @typeInfo(kv_call.Sigs.kdc_joinSegments).@"fn".param_types[5].?,
        @typeInfo(exp_call.Sigs.tp_form).@"fn".param_types[8].?,
    }) |PT| {
        if (!Check.isCabiFnPtr(PT)) violations += 1;
        if (Check.returnsRawError(PT)) violations += 1;
    }

    // Check tp_types on_lost hook.
    const tp_cells = @import("expert_io_tp_cells.zig");
    if (!Check.isCabiFnPtr(tp_cells.OnLostFn)) violations += 1;

    try std.testing.expectEqual(@as(usize, 0), violations);
}

test "mcp ServerHooks.wrap copies static slices, handles overlap, and rejects overflow" {
    const mcp_types = @import("mcp_types.zig");
    const fast_model = @import("fast_model.zig");

    const Hooks = struct {
        fn fastStatic(_: ?*anyopaque, _: []const u8, _: []u8) ?[]const u8 {
            return "fast-static";
        }
        fn fastOverlap(_: ?*anyopaque, _: []const u8, out: []u8) ?[]const u8 {
            @memcpy(out[2..7], "hello");
            return out[2..7];
        }
        fn statusMixed(_: ?*anyopaque, _: []u8, _: []u8) fast_model.FastModelResolution {
            return .{ .configured = "cfg-ok", .active = "active-too-long", .mode = .explicit_loaded };
        }
        fn loadedStatic(_: ?*anyopaque, req: ?[]const u8, _: []u8) mcp_types.LoadedModelQuery {
            if (req != null) return .{ .ok = .{ .id = "model-id-too-long", .max_context_tokens = 128 } };
            return .{ .ok = .{ .id = "m-ok", .max_context_tokens = 64 } };
        }
    };

    var out: [16]u8 = @splat(0);
    var out_len: usize = 99;
    const wf = mcp_types.ServerHooks.wrapResolveFastModel(Hooks.fastStatic);
    try std.testing.expect(wf(null, "p", 1, &out, out.len, &out_len));
    try std.testing.expectEqualStrings("fast-static", out[0..out_len]);

    // Overflow on resolve_fast_model returns false and zeros out_len.
    try std.testing.expect(!wf(null, "p", 1, &out, 4, &out_len));
    try std.testing.expectEqual(@as(usize, 0), out_len);

    // Overlap sub-slice starting past dst_ptr is copied forward safely.
    const wfo = mcp_types.ServerHooks.wrapResolveFastModel(Hooks.fastOverlap);
    try std.testing.expect(wfo(null, "p", 1, &out, out.len, &out_len));
    try std.testing.expectEqualStrings("hello", out[0..out_len]);

    // Status copies fitting slice and clears overflowing slice.
    var cfg_buf: [8]u8 = @splat(0);
    var act_buf: [8]u8 = @splat(0);
    var status_abi: mcp_types.FastModelStatusAbi = .{};
    const ws = mcp_types.ServerHooks.wrapFastModelStatus(Hooks.statusMixed);
    ws(null, &cfg_buf, cfg_buf.len, &act_buf, act_buf.len, &status_abi);
    try std.testing.expect(status_abi.has_configured);
    try std.testing.expectEqualStrings("cfg-ok", cfg_buf[0..status_abi.configured_len]);
    try std.testing.expect(!status_abi.has_active);
    try std.testing.expectEqual(@as(usize, 0), status_abi.active_len);

    // Loaded model copies fitting static slice and returns tag=2 on overflow.
    var id_buf: [8]u8 = @splat(0);
    var loaded_abi: mcp_types.LoadedModelQueryAbi = .{};
    const wl = mcp_types.ServerHooks.wrapResolveLoadedModel(Hooks.loadedStatic);
    wl(null, null, 0, &id_buf, id_buf.len, &loaded_abi);
    try std.testing.expectEqual(@as(u8, 0), loaded_abi.tag);
    try std.testing.expectEqualStrings("m-ok", id_buf[0..loaded_abi.id_len]);
    try std.testing.expect(loaded_abi.has_max_context_tokens);
    try std.testing.expectEqual(@as(u64, 64), loaded_abi.max_context_tokens);

    const req = "x";
    wl(null, req.ptr, req.len, &id_buf, id_buf.len, &loaded_abi);
    try std.testing.expectEqual(@as(u8, 2), loaded_abi.tag);
    try std.testing.expectEqual(@as(usize, 0), loaded_abi.id_len);
}

const Slice3AbiCheck = struct {
    const Report = struct { checked: usize = 0, violations: usize = 0 };

    fn isFnPtr(comptime T: type) bool {
        const inner = switch (@typeInfo(T)) {
            .optional => |o| o.child,
            else => T,
        };
        const p = @typeInfo(inner);
        if (p != .pointer) return false;
        return @typeInfo(p.pointer.child) == .@"fn";
    }

    fn isCabiFnPtr(comptime T: type) bool {
        const inner = switch (@typeInfo(T)) {
            .optional => |o| o.child,
            else => T,
        };
        const p = @typeInfo(inner);
        if (p != .pointer) return true;
        const c = @typeInfo(p.pointer.child);
        if (c != .@"fn") return true;
        return c.@"fn".attrs.@"callconv".eql(.c);
    }

    fn returnsRawError(comptime T: type) bool {
        const inner = switch (@typeInfo(T)) {
            .optional => |o| o.child,
            else => T,
        };
        const p = @typeInfo(inner);
        if (p != .pointer) return false;
        const c = @typeInfo(p.pointer.child);
        if (c != .@"fn") return false;
        const rt = c.@"fn".return_type orelse return false;
        return @typeInfo(rt) == .error_union;
    }

    fn containsRawError(comptime T: type, comptime depth: usize) bool {
        if (depth == 0) return false;
        return switch (@typeInfo(T)) {
            .error_set, .error_union => true,
            .optional => |o| containsRawError(o.child, depth - 1),
            .array => |a| containsRawError(a.child, depth - 1),
            .@"struct" => |st| blk: {
                inline for (st.field_types) |ft| {
                    if (containsRawError(ft, depth - 1)) break :blk true;
                }
                break :blk false;
            },
            .@"union" => |un| blk: {
                inline for (un.field_types) |ft| {
                    if (containsRawError(ft, depth - 1)) break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn hasRawErrorInSig(comptime T: type) bool {
        const inner = switch (@typeInfo(T)) {
            .optional => |o| o.child,
            else => T,
        };
        const p = @typeInfo(inner);
        if (p != .pointer) return false;
        const c = @typeInfo(p.pointer.child);
        if (c != .@"fn") return false;
        if (c.@"fn".return_type) |rt| {
            if (containsRawError(rt, 4)) return true;
        }
        inline for (c.@"fn".param_types) |maybe_pt| {
            const pt = maybe_pt orelse continue;
            if (containsRawError(pt, 4)) return true;
            if (@typeInfo(pt) == .pointer and @typeInfo(pt).pointer.size == .one) {
                const child = @typeInfo(pt).pointer.child;
                if (child != anyopaque and @typeInfo(child) != .@"opaque" and containsRawError(child, 3)) return true;
            }
        }
        return false;
    }

    fn checkStruct(comptime S: type) Report {
        var rep: Report = .{};
        const st = @typeInfo(S).@"struct";
        inline for (st.field_types) |ftype| {
            if (isFnPtr(ftype)) {
                rep.checked += 1;
                if (!isCabiFnPtr(ftype)) rep.violations += 1;
                if (returnsRawError(ftype)) rep.violations += 1;
                if (hasRawErrorInSig(ftype)) rep.violations += 1;
            }
        }
        return rep;
    }
};

test "S2-3: Scheduler.init with use_server_defaults=true applies defaults even when scheduler is local" {
    const scheduler_state = @import("scheduler/state.zig");
    const model_load_params = @import("model_load/params.zig");

    const a = std.testing.allocator;
    const io = std.testing.io;

    const reg = try model_registry.ModelRegistry.init(a, io, null, 1, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("s2-3-stub", "/tmp/s2-3-stub", 1);

    var stub_off = try model_load_params.headlessStubCpuState(a);
    defer model_load_params.freeCpuState(a, &stub_off);

    const sch_off = try scheduler_state.Scheduler.init(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub_off.config,
        .tok = stub_off.tok,
        .chat_config = stub_off.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .use_server_defaults = false,
    }, 1);
    defer sch_off.deinit();

    try std.testing.expect(sch_off.prefix_cache_mem_resolver == null);
    try std.testing.expect(sch_off.prefix_cache_disk_resolver == null);
    try std.testing.expect(sch_off.expert_cache_fit_resolver == null);
    try std.testing.expect(sch_off.services.admission.fits == null);
    try std.testing.expect(sch_off.services.storage.disk_ask == null);

    var stub = try model_load_params.headlessStubCpuState(a);
    defer model_load_params.freeCpuState(a, &stub);

    const sch = try scheduler_state.Scheduler.init(a, io, .{
        .registry = reg,
        .entry = entry,
        .config = stub.config,
        .tok = stub.tok,
        .chat_config = stub.chat_config,
        .model_dir = "",
        .no_initial_load = true,
        .use_server_defaults = true,
    }, 1);
    defer sch.deinit();

    // `LoadParams.use_server_defaults = true` promises Scheduler.init populates null resolvers & default services.
    try std.testing.expect(sch.prefix_cache_mem_resolver != null);
    try std.testing.expect(sch.prefix_cache_disk_resolver != null);
    try std.testing.expect(sch.expert_cache_fit_resolver != null);
    try std.testing.expect(sch.services.admission.fits != null);
    try std.testing.expect(sch.services.admission.numbers != null);
    try std.testing.expect(sch.services.vision.encode_available != null);
    try std.testing.expect(sch.services.storage.disk_ask != null);
    try std.testing.expect(sch.services.shutdown_flag != null);
}

test "S2-1d: ResidencyTarget and BudgetReviseTarget callbacks use callconv(.c) and zero raw errors" {
    const r1 = Slice3AbiCheck.checkStruct(control_plane.ResidencyTarget);
    const r2 = Slice3AbiCheck.checkStruct(control_plane.BudgetReviseTarget);
    try std.testing.expectEqual(@as(usize, 4), r1.checked + r2.checked);
    try std.testing.expectEqual(@as(usize, 0), r1.violations + r2.violations);
}

test "S3-1: adaptive_serving cross-unit callbacks (cache_transfer, cache_rdma, internal_mode) use callconv(.c) and zero raw errors" {
    const cache_transfer = @import("cache_transfer.zig");
    const cache_rdma = @import("cache_rdma.zig");
    const internal_mode = @import("internal_mode.zig");

    const reps = .{
        Slice3AbiCheck.checkStruct(cache_transfer.Budget),
        Slice3AbiCheck.checkStruct(cache_transfer.Service),
        Slice3AbiCheck.checkStruct(cache_rdma.Transport),
        Slice3AbiCheck.checkStruct(cache_rdma.Manager),
        Slice3AbiCheck.checkStruct(internal_mode.Callbacks),
        Slice3AbiCheck.checkStruct(internal_mode.InternalModeController),
    };
    var checked: usize = 0;
    var violations: usize = 0;
    inline for (reps) |r| {
        checked += r.checked;
        violations += r.violations;
    }
    try std.testing.expectEqual(@as(usize, 28), checked);
    try std.testing.expectEqual(@as(usize, 0), violations);

    // Runtime C-ABI sanity: default clock callbacks and `InternalModeController.now_fn` compatibility.
    const mgr = cache_rdma.Manager.init(std.testing.allocator, cache_rdma.nativeTransport());
    try std.testing.expect(mgr.clock_fn(&std.testing.io) >= 0);
    const ctl = internal_mode.InternalModeController.init(std.testing.io, undefined);
    try std.testing.expect(ctl.now_fn(std.testing.io) >= 0);
    try std.testing.expect(ctl.wall_fn_c(&std.testing.io) > 0);
}

test "S3-2: InferenceWork and LoadParams resolver callbacks use callconv(.c) and zero raw errors" {
    const load_params = @import("model_load/params.zig");
    const budget = @import("billing/budget.zig");
    const disk_placement = @import("disk_placement_client.zig");
    const model_mod = @import("model.zig");

    const w_rep = Slice3AbiCheck.checkStruct(control_plane.InferenceWork);
    var checked: usize = w_rep.checked;
    var violations: usize = w_rep.violations;
    inline for (.{ "prefix_cache_mem_resolver", "prefix_cache_disk_resolver", "expert_cache_fit_resolver" }) |fname| {
        const FT = @FieldType(load_params.LoadParams, fname);
        try std.testing.expect(Slice3AbiCheck.isFnPtr(FT));
        checked += 1;
        if (!Slice3AbiCheck.isCabiFnPtr(FT)) violations += 1;
        if (Slice3AbiCheck.returnsRawError(FT)) violations += 1;
        if (Slice3AbiCheck.hasRawErrorInSig(FT)) violations += 1;
    }
    try std.testing.expectEqual(@as(usize, 5), checked);
    try std.testing.expectEqual(@as(usize, 0), violations);

    // Runtime round-trip through C-ABI resolver wrappers (null & non-null paths).
    const Stub = struct {
        fn mem(_: *model_mod.ModelConfig, req: u64, rev: control_plane.BudgetRevise, idle: *u64) u64 {
            idle.* = if (rev.quiet) 11 else 22;
            return req -| rev.exclude_bytes;
        }
        fn disk(_: *model_mod.ModelConfig, base: []const u8, tier: u64, quiet: bool) ?disk_placement.DefaultDiskBudget {
            if (base.len == 0) return null;
            return .{ .bytes = tier + @as(u64, if (quiet) 1 else 2), .bound = .flag, .cap = tier };
        }
        fn fit(_: *const model_mod.ModelConfig, resident: u64) ?budget.ExpertCacheRefusal {
            if (resident == 0) return null;
            return .{
                .err = if (resident == 1) error.SsdBudgetExceedsWiredLimit else error.ExpertCacheDoesNotFit,
                .refusal = .{ .needed = resident, .avail = .{ .bytes = 1, .free = 1 }, .wired_beside = 0, .check = .preflight },
                .readings = .{},
            };
        }
    };
    var cfg: model_mod.ModelConfig = .{};
    var idle: u64 = 0;
    const mem_fn = control_plane.wrapMemResolver(Stub.mem);
    try std.testing.expectEqual(@as(u64, 70), control_plane.callMemResolver(mem_fn, &cfg, 100, .{ .exclude_bytes = 30, .quiet = true }, &idle));
    try std.testing.expectEqual(@as(u64, 11), idle);

    const disk_fn = control_plane.wrapDiskResolver(Stub.disk);
    try std.testing.expectEqual(@as(?disk_placement.DefaultDiskBudget, null), control_plane.callDiskResolver(disk_fn, &cfg, "", 64, false));
    const got_disk = control_plane.callDiskResolver(disk_fn, &cfg, "/tmp", 64, true).?;
    try std.testing.expectEqual(@as(u64, 65), got_disk.bytes);

    const fit_fn = budget.wrapFitResolver(Stub.fit);
    try std.testing.expectEqual(@as(?budget.ExpertCacheRefusal, null), budget.callFitResolver(fit_fn, &cfg, 0));
    const got_wired = budget.callFitResolver(fit_fn, &cfg, 1).?;
    try std.testing.expectEqual(error.SsdBudgetExceedsWiredLimit, got_wired.err);
    const got_fit = budget.callFitResolver(fit_fn, &cfg, 4096).?;
    try std.testing.expectEqual(error.ExpertCacheDoesNotFit, got_fit.err);
    try std.testing.expectEqual(@as(u64, 4096), got_fit.refusal.needed);
}

test "VisionEncoder dynamic lease refcounting shares one attach and detaches cleanly at zero" {
    const vision = @import("vision.zig");
    const ledger_mod = @import("billing/ledger.zig");
    const model_mod_local = @import("model.zig");
    var l: ledger_mod.Ledger = .{};
    l.setBudget(4 << 30);

    var hooks: vision.DynamicTestHooks = .{};
    vision.dynamic_test_hooks = &hooks;
    defer vision.dynamic_test_hooks = null;

    const cfg: model_mod_local.ModelConfig = .{
        .has_vision = true,
        .vision_dynamic = true,
        .vision_attach_bytes = 512 << 20,
        .static_ledger = &l,
    };
    var enc = try vision.VisionEncoder.initDynamic(std.testing.io, std.testing.allocator, "/tmp/fake-model", cfg, 512 << 20);
    defer enc.deinit();

    try std.testing.expect(enc.isDynamic());
    try std.testing.expect(!enc.isAttached());
    try std.testing.expectEqual(@as(u64, 512 << 20), enc.attachBytes());
    try std.testing.expectEqual(@as(u64, 0), l.of(.vision_attach));

    // Concurrent leases share ONE attach and ONE Line.vision_attach charge.
    try enc.acquireLease();
    try std.testing.expect(enc.isAttached());
    try std.testing.expectEqual(@as(usize, 1), hooks.attach_calls);
    try std.testing.expectEqual(@as(u64, 512 << 20), l.of(.vision_attach));

    try enc.acquireLease();
    try std.testing.expectEqual(@as(usize, 1), hooks.attach_calls);
    try std.testing.expectEqual(@as(u64, 512 << 20), l.of(.vision_attach));

    enc.releaseLease();
    try std.testing.expect(enc.isAttached());
    try std.testing.expectEqual(@as(usize, 0), hooks.detach_calls);
    try std.testing.expectEqual(@as(u64, 512 << 20), l.of(.vision_attach));

    enc.releaseLease();
    try std.testing.expect(!enc.isAttached());
    try std.testing.expectEqual(@as(usize, 1), hooks.detach_calls);
    try std.testing.expectEqual(@as(u64, 0), l.of(.vision_attach));

    // Failed attach cleans up Line.vision_attach without leaking.
    hooks.fail_attach = error.MissingVisionWeights;
    try expectError(error.MissingVisionWeights, enc.acquireLease());
    try std.testing.expect(!enc.isAttached());
    try std.testing.expectEqual(@as(u64, 0), l.of(.vision_attach));

    // Late ledger binding via `setStaticLedger` (matching `model_load`: `loadVisionEncoder` before `openLedger`).
    hooks.fail_attach = null;
    var cfg_late = cfg;
    cfg_late.static_ledger = null;
    var enc_late = try vision.VisionEncoder.initDynamic(std.testing.io, std.testing.allocator, "/tmp/fake-model", cfg_late, 512 << 20);
    defer enc_late.deinit();
    enc_late.setStaticLedger(&l);
    try std.testing.expectEqual(@as(u64, 64 << 20), enc_late.emb_cache.max_bytes);
    try enc_late.acquireLease();
    try std.testing.expectEqual(@as(u64, 512 << 20), l.of(.vision_attach));
    enc_late.releaseLease();
    try std.testing.expectEqual(@as(u64, 0), l.of(.vision_attach));

    // Resident VisionEncoder (`dynamic == null`) also clamps `emb_cache.max_bytes` on `setStaticLedger`.
    var enc_res: vision.VisionEncoder = .{
        .allocator = std.testing.allocator,
        .s = .{ .ctx = null },
        .emb_cache = @import("vision_emb_cache.zig").VisionEmbCache.init(std.testing.allocator, 512 << 20),
    };
    defer enc_res.emb_cache.deinit();
    enc_res.setStaticLedger(&l);
    try std.testing.expectEqual(@as(u64, 64 << 20), enc_res.emb_cache.max_bytes);
}

test "kv_disk_client.isCompatibleFieldType and kv_cache_io_call typed opaque handles" {
    const kv_disk_client = @import("kv_disk_client.zig");
    const kv_call = @import("kv_cache_io_call.zig");

    comptime kv_disk_client.verifyCompatibilityPredicates();

    const handles = [_]type{
        kv_call.PrefixStoreHandle,
        kv_call.KvoRingHandle,
        kv_call.KvoPoolHandle,
        kv_call.KvoStoreHandle,
        kv_call.KvoBaseHandle,
        kv_call.KvoDeltaHandle,
        kv_call.KvoMgrHandle,
        kv_call.DiskWriterHandle,
        kv_call.DiskFsHandle,
        kv_call.PointJobHandle,
        kv_call.DiskTierHandle,
        kv_call.HotPrefixCacheHandle,
    };
    comptime {
        for (handles, 0..) |h, i| {
            std.debug.assert(@typeInfo(h) == .@"opaque");
            for (handles[i + 1 ..]) |other| {
                std.debug.assert(h != other);
            }
        }
        // Verify no kv_cache_io_call.Sigs receiver parameter or return type uses raw anyopaque
        // (only hc_evictLruToAdmitProtecting's caller callback closure `ctx` at param 2 is allowed).
        const isRawAnyopaquePtr = struct {
            fn check(comptime T: type) bool {
                return switch (@typeInfo(T)) {
                    .optional => |o| check(o.child),
                    .error_union => |eu| check(eu.payload),
                    .pointer => |p| p.child == anyopaque,
                    else => false,
                };
            }
        }.check;
        for (@typeInfo(kv_call.Sigs).@"struct".decl_names) |decl_name| {
            const FnT = @field(kv_call.Sigs, decl_name);
            const fi = @typeInfo(FnT).@"fn";
            if (fi.return_type) |rt| std.debug.assert(!isRawAnyopaquePtr(rt));
            for (fi.param_types, 0..) |pt_opt, idx| {
                const pt = pt_opt orelse continue;
                const allowed_cb_ctx = std.mem.eql(u8, decl_name, "hc_evictLruToAdmitProtecting") and idx == 2;
                if (!allowed_cb_ctx) std.debug.assert(!isRawAnyopaquePtr(pt));
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 12), handles.len);
}
