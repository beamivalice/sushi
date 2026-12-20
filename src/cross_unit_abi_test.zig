//! Host-tier regression tests for cross-unit ABI, error marshaling, TP error latching,
//! cross-thread `err_name.last_tls` preservation, and `ArchVTable` error-path cleanup.
const std = @import("std");
const err_name = @import("err_name.zig");
const mlx = @import("mlx.zig");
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
const server_api_call = @import("server_api_call.zig");
const server_api_exports = @import("server_api_exports.zig");
const host_call = @import("host_call.zig");
const host_exports = @import("host_exports.zig");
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
    const mlx_err = err_name.toError("MlxFailure");
    try std.testing.expectEqual(error.MlxFailure, mlx_err);
    try std.testing.expectEqualStrings("MlxFailure", mlx.settledErrorName(mlx_err));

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

test "ArchVTable.state.init_request cleans up allocated request on SlotRequest.create OOM" {
    if (comptime !@hasField(arch_meta.Tag, "step5")) return;
    const vt = arch_vtable.getOpt(.step5) orelse return;
    const init_req = vt.state.init_request orelse return;
    const fixture_json = vt.chat.fixture_config orelse return;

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

test "server_api cross-unit ABI: verifySigs, TurnModels C-ABI error marshaling, and HTTP/WS error names" {
    comptime {
        unit_call.verifySigs(server_api_call.Sigs, server_api_exports.fns);
        unit_call.verifySigs(host_call.Sigs, host_exports.fns);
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

    // Smoke-check `webui_indexHtml` through `server_api_exports.fns` directly.
    try std.testing.expect(server_api_exports.fns.webui_indexHtml().len > 0);
}
