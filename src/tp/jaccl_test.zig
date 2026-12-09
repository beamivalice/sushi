// Unit tests extracted from src/tp/jaccl.zig.
const std = @import("std");
const rpc = @import("rpc.zig");
const c = @import("ibv_shim");
const sut = @import("jaccl.zig");
const f32ToBf16 = sut.f32ToBf16;
const bf16ToF32 = sut.bf16ToF32;
const ArrivedRecv = sut.ArrivedRecv;
const Connection = sut.Connection;
const DEFAULT_COLLECTIVE_TIMEOUT_NS = sut.DEFAULT_COLLECTIVE_TIMEOUT_NS;
const DEFAULT_CONNECT_MAX_WAIT_MS = sut.DEFAULT_CONNECT_MAX_WAIT_MS;
const DEFAULT_COORD_DEADLINE_MS = sut.DEFAULT_COORD_DEADLINE_MS;
const DEFAULT_FORMATION_DEADLINE_MS = sut.DEFAULT_FORMATION_DEADLINE_MS;
const DType = sut.DType;
const FRAME_SIZE = sut.FRAME_SIZE;
const FailureState = sut.FailureState;
const FixedPeer = sut.FixedPeer;
const FormOptions = sut.FormOptions;
const Formation = sut.Formation;
const FourExchangeHost = sut.FourExchangeHost;
const IDLE_SLEEP_MAX_NS = sut.IDLE_SLEEP_MAX_NS;
const JacclGroup = sut.JacclGroup;
const Listening = sut.Listening;
const MAX_BUFFER_SIZE = sut.MAX_BUFFER_SIZE;
const MAX_PEERS = sut.MAX_PEERS;
const MESH_RS_MIN_BYTES = sut.MESH_RS_MIN_BYTES;
const MeshPeer = sut.MeshPeer;
const PIPELINE = sut.PIPELINE;
const RECV_POOL = sut.RECV_POOL;
const RECV_WR = sut.RECV_WR;
const RingGroup = sut.RingGroup;
const SEND_WR = sut.SEND_WR;
const SharedBuffer = sut.SharedBuffer;
const TcpSideChannel = sut.TcpSideChannel;
const WidePool = sut.WidePool;
const allFixedQueuesReady = sut.allFixedQueuesReady;
const bufferSizeFromMessage = sut.bufferSizeFromMessage;
const exchangeFour = sut.exchangeFour;
const finishConnect = sut.finishConnect;
const fitsFourExchange = sut.fitsFourExchange;
const fixed_sum_bytes = sut.fixed_sum_bytes;
const monotonicMs = sut.monotonicMs;
const noteRelease = sut.noteRelease;
const parseDevicesJson = sut.parseDevicesJson;
const parseHostPort = sut.parseHostPort;
const primeFixedReceives = sut.primeFixedReceives;
const reduceAddSlice = sut.reduceAddSlice;
const reduceAddTwoSlice = sut.reduceAddTwoSlice;
const reduceSum4Slice = sut.reduceSum4Slice;
const reportListening = sut.reportListening;
const ringStepTransfer = sut.ringStepTransfer;
const setNonBlocking = sut.setNonBlocking;
const sleepMs = sut.sleepMs;
const sumFourFixed = sut.sumFourFixed;
const twoRankWireBytes = sut.twoRankWireBytes;
const windowChunkPlan = sut.windowChunkPlan;

// ── Tests ──────────────────────────────────────────────────────────────────

test "jaccl: two TB5 ranks reduce short and pipelined messages" {
    const world = std.c.getenv("MLX_WORLD_SIZE") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(world), "2")) return error.SkipZigTest;
    const rank = try std.fmt.parseInt(u32, std.mem.span(std.c.getenv("MLX_RANK") orelse return error.SkipZigTest), 10);
    const devices = std.mem.span(std.c.getenv("MLX_IBV_DEVICES") orelse return error.SkipZigTest);
    const coord = std.mem.span(std.c.getenv("MLX_JACCL_COORDINATOR") orelse return error.SkipZigTest);
    const a = std.testing.allocator;
    var group = try JacclGroup.init(a, rank, 2, devices, coord, true);
    defer group.deinit();

    for ([_]usize{ 2, 5120, MAX_BUFFER_SIZE + 1 }) |count| {
        const data = try a.alloc(u16, count);
        defer a.free(data);
        for (data, 0..) |*value, i| value.* = f32ToBf16(@floatFromInt(i % 17 + rank));
        try group.allSumBF16(data.ptr, data.ptr, count);
        for (data, 0..) |value, i| try std.testing.expectEqual(f32ToBf16(@floatFromInt(2 * (i % 17) + 1)), value);
    }

    for ([_]usize{ 16, 5120, MAX_BUFFER_SIZE + 17, PIPELINE * MAX_BUFFER_SIZE + 17 }) |n_bytes| {
        const send_buf = try a.alloc(u8, n_bytes);
        defer a.free(send_buf);
        const gathered = try a.alloc(u8, 2 * n_bytes);
        defer a.free(gathered);
        @memset(gathered, 0);
        for (send_buf, 0..) |*b, i| b.* = @truncate((i * 31 + rank * 97 + 1) & 0xff);
        try group.allGather(send_buf.ptr, gathered.ptr, n_bytes);
        for (0..2) |r| {
            for (0..n_bytes) |i| {
                const want: u8 = @truncate((i * 31 + r * 97 + 1) & 0xff);
                try std.testing.expectEqual(want, gathered[r * n_bytes + i]);
            }
        }
    }

    for ([_]u32{ 0, 1 }) |root| {
        for ([_]usize{ 13, 16, 5123, MAX_BUFFER_SIZE + 16 }) |n_bytes| {
            const buf = try a.alignedAlloc(u8, .@"4", n_bytes);
            defer a.free(buf);
            for (buf, 0..) |*b, i| {
                b.* = if (rank == root)
                    @truncate((i * 17 + root * 53 + 7) & 0xff)
                else
                    0xaa;
            }
            try group.broadcast(buf.ptr, n_bytes, root);
            for (buf, 0..) |b, i| {
                const want: u8 = @truncate((i * 17 + root * 53 + 7) & 0xff);
                try std.testing.expectEqual(want, b);
            }
        }
    }
}

test "jaccl: parses TP2, TP4, multi-wire mesh and ring-only JSON topologies" {
    const t = std.testing;
    const a = t.allocator;

    // TP2 mesh
    var m2 = try parseDevicesJson(a, "[[null, \"rdma_en4\"], [\"rdma_en4\", null]]");
    defer m2.deinit();
    try t.expectEqual(@as(usize, 2), m2.size);
    try t.expect(m2.isValidMesh());
    try t.expectEqual(@as(usize, 1), m2.meshWires());
    try t.expectEqualStrings("rdma_en4", m2.at(0, 1)[0]);

    // TP4 multi-wire mesh
    var m4 = try parseDevicesJson(a,
        \\[
        \\  [null, ["rdma_en2", "rdma_en3"], "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en4", "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", null, "rdma_en5"],
        \\  ["rdma_en2", "rdma_en3", "rdma_en4", null]
        \\]
    );
    defer m4.deinit();
    try t.expectEqual(@as(usize, 4), m4.size);
    try t.expect(m4.isValidMesh());
    try t.expectEqual(@as(usize, 1), m4.meshWires());
    try t.expect(!m4.isValidRing(0));

    // Ring-only TP4 (corners null)
    var r4 = try parseDevicesJson(a,
        \\[
        \\  [null, "rdma_en2", null, "rdma_en5"],
        \\  ["rdma_en2", null, "rdma_en3", null],
        \\  [null, "rdma_en3", null, "rdma_en4"],
        \\  ["rdma_en5", null, "rdma_en4", null]
        \\]
    );
    defer r4.deinit();
    try t.expect(!r4.isValidMesh());
    try t.expect(r4.isValidRing(0));
    try t.expect(r4.isValidRing(2));

    // Invalid diagonal non-null
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[\"rdma_en4\", \"rdma_en4\"], [\"rdma_en4\", null]]"));
    // Non-square
    try t.expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[null, \"rdma_en4\"]]"));

    // Multi-wire mesh exceeding RING_MAX_CONNS must be rejected so allSumMultiWire cannot overflow stack arrays.
    var over_wired = try parseDevicesJson(a,
        \\[
        \\  [null, ["rdma_en2", "rdma_en3", "rdma_en4", "rdma_en5", "rdma_en6"]],
        \\  [["rdma_en2", "rdma_en3", "rdma_en4", "rdma_en5", "rdma_en6"], null]
        \\]
    );
    defer over_wired.deinit();
    try t.expect(!over_wired.isValidMesh());
}

test "jaccl: bufferSizeFromMessage and bf16 round-trip / sum match MLX bfloat16_t" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), bufferSizeFromMessage(512).sz);
    try t.expectEqual(@as(usize, 4096), bufferSizeFromMessage(512).bytes);
    try t.expectEqual(@as(usize, 1), bufferSizeFromMessage(8192).sz);
    try t.expectEqual(@as(usize, 7), bufferSizeFromMessage(1024 * 1024).sz);
    try t.expectEqual(@as(usize, 524288), bufferSizeFromMessage(1024 * 1024).bytes);

    // 1.0 + 2.5 = 3.5 in bf16
    const a_bits = f32ToBf16(1.0);
    const b_bits = f32ToBf16(2.5);
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(f32ToBf16(bf16ToF32(a_bits) + bf16ToF32(b_bits))), 1e-6);

    var src = [_]u16{ a_bits, f32ToBf16(-1.25) };
    var dst = [_]u16{ b_bits, f32ToBf16(0.5) };
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&src), std.mem.sliceAsBytes(&dst));
    try t.expectApproxEqAbs(@as(f32, 3.5), bf16ToF32(dst[0]), 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.75), bf16ToF32(dst[1]), 1e-6);

    var va: [17]u16 = undefined;
    var vb: [17]u16 = undefined;
    var vo1: [17]u16 = undefined;
    var vo2: [17]u16 = undefined;
    for (0..17) |i| {
        va[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * 1.375 - 5.0);
        vb[i] = f32ToBf16(@as(f32, @floatFromInt(i)) * -0.625 + 2.25);
        vo1[i] = va[i];
    }
    va[16] = 0x7fc1; // NaN
    vo1[16] = 0x7fc1;
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo1));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&va), std.mem.sliceAsBytes(&vb), std.mem.sliceAsBytes(&vo2));
    for (0..17) |i| {
        const want = f32ToBf16(bf16ToF32(va[i]) + bf16ToF32(vb[i]));
        try t.expectEqual(want, vo1[i]);
        try t.expectEqual(want, vo2[i]);
    }
}

test "jaccl: bf16 software fallback matches Zig IEEE reference and dispatched reductions across edge cases" {
    const t = std.testing;

    const Case = struct { a: u16, b: u16, want: ?u16 = null };
    const cases = [_]Case{
        // Normal values (positive, negative, cancellation, mixed magnitudes)
        .{ .a = f32ToBf16(1.0), .b = f32ToBf16(2.5), .want = f32ToBf16(3.5) },
        .{ .a = f32ToBf16(-1.25), .b = f32ToBf16(0.5), .want = f32ToBf16(-0.75) },
        .{ .a = f32ToBf16(42.0), .b = f32ToBf16(-42.0), .want = 0x0000 },
        .{ .a = f32ToBf16(1024.0), .b = f32ToBf16(0.125) },
        // Exact halfway round-to-nearest-even ties (even LSB stays, odd LSB rounds up)
        .{ .a = 0x3f80, .b = 0x3b80, .want = 0x3f80 }, // 1.0 (even) + 2^-8 -> 1.0
        .{ .a = 0x3f81, .b = 0x3b80, .want = 0x3f82 }, // (1.0 + 2^-7) (odd) + 2^-8 -> 1.0 + 2^-6
        .{ .a = 0xbf80, .b = 0xbb80, .want = 0xbf80 }, // -1.0 (even) + -2^-8 -> -1.0
        .{ .a = 0xbf81, .b = 0xbb80, .want = 0xbf82 }, // -(1.0 + 2^-7) (odd) + -2^-8 -> -(1.0 + 2^-6)
        .{ .a = 0x3f80, .b = 0x3b81, .want = 0x3f81 }, // just above halfway -> rounds up despite even LSB
        // Signed zeros
        .{ .a = 0x0000, .b = 0x0000, .want = 0x0000 }, // +0 + +0 = +0
        .{ .a = 0x8000, .b = 0x8000, .want = 0x8000 }, // -0 + -0 = -0
        .{ .a = 0x0000, .b = 0x8000, .want = 0x0000 }, // +0 + -0 = +0
        .{ .a = 0x8000, .b = 0x0000, .want = 0x0000 }, // -0 + +0 = +0
        // Infinities
        .{ .a = 0x7f80, .b = f32ToBf16(1.0), .want = 0x7f80 }, // +Inf + 1 = +Inf
        .{ .a = 0xff80, .b = f32ToBf16(-1.0), .want = 0xff80 }, // -Inf + -1 = -Inf
        .{ .a = 0x7f80, .b = 0x7f80, .want = 0x7f80 }, // +Inf + +Inf = +Inf
        .{ .a = 0x7f80, .b = 0xff80, .want = 0x7fc0 }, // +Inf + -Inf = qNaN
        // qNaN and sNaN preservation/quietening (including operand-order and -sNaN)
        .{ .a = 0x7fc1, .b = f32ToBf16(1.0), .want = 0x7fc1 }, // qNaN + 1
        .{ .a = 0xffc5, .b = f32ToBf16(1.0), .want = 0xffc5 }, // -qNaN + 1
        .{ .a = 0x7fc1, .b = 0x7fc2, .want = 0x7fc1 }, // qNaN + qNaN -> first operand (a/dst)
        .{ .a = 0x7fc2, .b = 0x7fc1, .want = 0x7fc2 }, // qNaN + qNaN reversed operand order
        .{ .a = 0x7f81, .b = f32ToBf16(1.0), .want = 0x7fc1 }, // sNaN + 1 -> quietened
        .{ .a = f32ToBf16(1.0), .b = 0x7f81, .want = 0x7fc1 }, // 1 + sNaN -> quietened
        .{ .a = 0xff81, .b = f32ToBf16(1.0), .want = 0xffc1 }, // -sNaN + 1 -> quietened, sign preserved
        .{ .a = f32ToBf16(1.0), .b = 0xff81, .want = 0xffc1 }, // 1 + -sNaN -> quietened, sign preserved
        // Subnormals (staying subnormal, crossing into normal, negative, cancellation)
        .{ .a = 0x0001, .b = 0x0001, .want = 0x0002 },
        .{ .a = 0x007f, .b = 0x0001, .want = 0x0080 },
        .{ .a = 0x8001, .b = 0x8001, .want = 0x8002 },
        .{ .a = 0x807f, .b = 0x8001, .want = 0x8080 },
        .{ .a = 0x0040, .b = 0x8040, .want = 0x0000 },
        // Overflow to Inf (direct sum and halfway-tie rounding overflow)
        .{ .a = 0x7f7f, .b = 0x7f7f, .want = 0x7f80 },
        .{ .a = 0xff7f, .b = 0xff7f, .want = 0xff80 },
        .{ .a = 0x7f7f, .b = 0x7b00, .want = 0x7f80 },
        .{ .a = 0xff7f, .b = 0xfb00, .want = 0xff80 },
        // Extra lanes so cases.len > 32 exercises the 32-elem vector loop and scalar tail
        .{ .a = f32ToBf16(-3.75), .b = f32ToBf16(1.5), .want = f32ToBf16(-2.25) },
        .{ .a = 0x0080, .b = 0x0001, .want = 0x0081 },
        .{ .a = f32ToBf16(65536.0), .b = f32ToBf16(1.0), .want = f32ToBf16(65536.0) },
    };

    var a_buf: [cases.len]u16 = undefined;
    var b_buf: [cases.len]u16 = undefined;
    var sw_inplace: [cases.len]u16 = undefined;
    var sw_sum2: [cases.len]u16 = undefined;
    var pub_inplace: [cases.len]u16 = undefined;
    var pub_sum2: [cases.len]u16 = undefined;
    for (cases, 0..) |cs, i| {
        a_buf[i] = cs.a;
        b_buf[i] = cs.b;
        sw_inplace[i] = cs.a;
        pub_inplace[i] = cs.a;
    }

    c.ibv_shim_bf16_sum_inplace_sw(&b_buf, &sw_inplace, cases.len);
    c.ibv_shim_bf16_sum2_sw(&a_buf, &b_buf, &sw_sum2, cases.len);
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&b_buf), std.mem.sliceAsBytes(&pub_inplace));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&a_buf), std.mem.sliceAsBytes(&b_buf), std.mem.sliceAsBytes(&pub_sum2));

    for (cases, 0..) |cs, i| {
        const ref = f32ToBf16(bf16ToF32(a_buf[i]) + bf16ToF32(b_buf[i]));
        if (cs.want) |w| try t.expectEqual(w, ref);
        try t.expectEqual(ref, sw_inplace[i]);
        try t.expectEqual(ref, sw_sum2[i]);
        try t.expectEqual(ref, pub_inplace[i]);
        try t.expectEqual(ref, pub_sum2[i]);

        // Also exercise the scalar tail (n = 1) for every edge case.
        var s_in = [_]u16{cs.a};
        var s_out = [_]u16{0};
        const s_b = [_]u16{cs.b};
        c.ibv_shim_bf16_sum_inplace_sw(&s_b, &s_in, 1);
        c.ibv_shim_bf16_sum2_sw(&[_]u16{cs.a}, &s_b, &s_out, 1);
        try t.expectEqual(ref, s_in[0]);
        try t.expectEqual(ref, s_out[0]);
    }

    // n = 0 must be a no-op on both software and dispatched paths.
    var sentinel_a = [_]u16{0xbeef};
    var sentinel_b = [_]u16{0xdead};
    var sentinel_out = [_]u16{0x1234};
    c.ibv_shim_bf16_sum_inplace_sw(&sentinel_b, &sentinel_a, 0);
    c.ibv_shim_bf16_sum2_sw(&sentinel_a, &sentinel_b, &sentinel_out, 0);
    c.ibv_shim_bf16_sum_inplace(&sentinel_b, &sentinel_a, 0);
    c.ibv_shim_bf16_sum2(&sentinel_a, &sentinel_b, &sentinel_out, 0);
    reduceAddSlice(.bf16, &.{}, &.{});
    reduceAddTwoSlice(.bf16, &.{}, &.{}, &.{});
    try t.expectEqual(@as(u16, 0xbeef), sentinel_a[0]);
    try t.expectEqual(@as(u16, 0x1234), sentinel_out[0]);

    // Sub-element unaligned slices (< dt.elemBytes()) must return early before @alignCast.
    var raw_a: [8]u8 align(4) = .{ 0xaa, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77 };
    var raw_b: [8]u8 align(4) = .{ 0xbb, 0x12, 0x23, 0x34, 0x45, 0x56, 0x67, 0x78 };
    var raw_dst: [8]u8 align(4) = .{ 0xcc, 0x99, 0xab, 0xcd, 0xef, 0x01, 0x02, 0x03 };
    const raw_dst_orig = raw_dst;
    reduceAddSlice(.bf16, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.bf16, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f16, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.f16, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f32, raw_a[1..2], raw_dst[1..2]);
    reduceAddTwoSlice(.f32, raw_a[1..2], raw_b[1..2], raw_dst[1..2]);
    reduceAddSlice(.f32, raw_a[1..4], raw_dst[1..4]);
    reduceAddTwoSlice(.f32, raw_a[1..4], raw_b[1..4], raw_dst[1..4]);
    reduceAddSlice(.u32, raw_a[1..4], raw_dst[1..4]);
    reduceAddTwoSlice(.u32, raw_a[1..4], raw_b[1..4], raw_dst[1..4]);
    reduceAddSlice(.u8, raw_a[1..1], raw_dst[1..1]);
    reduceAddTwoSlice(.u8, raw_a[1..1], raw_b[1..1], raw_dst[1..1]);
    try t.expectEqualSlices(u8, &raw_dst_orig, &raw_dst);

    // Odd length (n = 17) covering vector + scalar tails on both paths.
    var odd_a: [17]u16 = undefined;
    var odd_b: [17]u16 = undefined;
    var odd_sw_in: [17]u16 = undefined;
    var odd_sw_2: [17]u16 = undefined;
    var odd_pub_in: [17]u16 = undefined;
    var odd_pub_2: [17]u16 = undefined;
    for (0..17) |i| {
        odd_a[i] = cases[i].a;
        odd_b[i] = cases[i].b;
        odd_sw_in[i] = odd_a[i];
        odd_pub_in[i] = odd_a[i];
    }
    c.ibv_shim_bf16_sum_inplace_sw(&odd_b, &odd_sw_in, 17);
    c.ibv_shim_bf16_sum2_sw(&odd_a, &odd_b, &odd_sw_2, 17);
    reduceAddSlice(.bf16, std.mem.sliceAsBytes(&odd_b), std.mem.sliceAsBytes(&odd_pub_in));
    reduceAddTwoSlice(.bf16, std.mem.sliceAsBytes(&odd_a), std.mem.sliceAsBytes(&odd_b), std.mem.sliceAsBytes(&odd_pub_2));
    for (0..17) |i| {
        const ref = f32ToBf16(bf16ToF32(odd_a[i]) + bf16ToF32(odd_b[i]));
        try t.expectEqual(ref, odd_sw_in[i]);
        try t.expectEqual(ref, odd_sw_2[i]);
        try t.expectEqual(ref, odd_pub_in[i]);
        try t.expectEqual(ref, odd_pub_2[i]);
    }
}

test "jaccl: TcpSideChannel allGather and barrier over loopback" {
    const t = std.testing;
    const a = t.allocator;
    // Pick an ephemeral port by binding then closing, or fixed high port with retry.
    const probe = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try t.expect(probe >= 0);
    const one: c_int = 1;
    _ = c.setsockopt(probe, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa.sin_family = c.AF_INET;
    sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa.sin_port = 0;
    try t.expectEqual(@as(c_int, 0), c.bind(probe, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)));
    var slen: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe, @ptrCast(&sa), &slen));
    const port: u16 = std.mem.bigToNative(u16, sa.sin_port);
    _ = c.close(probe);

    const addr_str = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr_str);

    const PeerCtx = struct {
        addr: []const u8,
        out: [8]u8 = undefined,
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            const val: u32 = 0x2222_3333;
            sc.allGather(std.mem.asBytes(&val), &ctx.out) catch |e| {
                ctx.err = e;
                return;
            };
            sc.barrier() catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    var pctx: PeerCtx = .{ .addr = addr_str };
    const th = try std.Thread.spawn(.{}, PeerCtx.run, .{&pctx});
    var sc0 = try TcpSideChannel.init(a, 0, 2, addr_str, 10_000);
    defer sc0.deinit();
    const val0: u32 = 0x1111_4444;
    var out0: [8]u8 = undefined;
    try sc0.allGather(std.mem.asBytes(&val0), &out0);
    try sc0.barrier();
    th.join();
    try t.expect(pctx.err == null);
    try t.expectEqualSlices(u8, &out0, &pctx.out);
    const words0 = std.mem.bytesAsSlice(u32, &out0);
    try t.expectEqual(@as(u32, 0x1111_4444), words0[0]);
    try t.expectEqual(@as(u32, 0x2222_3333), words0[1]);

    // Per-call deadline: sleeping past timeout_ms after init must not expire the next allGather/barrier.
    const probe2 = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    try t.expect(probe2 >= 0);
    _ = c.setsockopt(probe2, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa2: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa2.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa2.sin_family = c.AF_INET;
    sa2.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa2.sin_port = 0;
    try t.expectEqual(@as(c_int, 0), c.bind(probe2, @ptrCast(&sa2), @sizeOf(c.struct_sockaddr_in)));
    var slen2: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe2, @ptrCast(&sa2), &slen2));
    const port2: u16 = std.mem.bigToNative(u16, sa2.sin_port);
    _ = c.close(probe2);
    const addr2 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port2});
    defer a.free(addr2);

    const DelayedCtx = struct {
        addr: []const u8,
        out: [8]u8 = undefined,
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 120) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            var slp = std.c.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            const v: u32 = 0x5555_6666;
            sc.allGather(std.mem.asBytes(&v), &ctx.out) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };
    var dctx: DelayedCtx = .{ .addr = addr2 };
    const th2 = try std.Thread.spawn(.{}, DelayedCtx.run, .{&dctx});
    var sc_d = try TcpSideChannel.init(a, 0, 2, addr2, 120);
    defer sc_d.deinit();
    var slp0 = std.c.timespec{ .sec = 0, .nsec = 150 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&slp0, null);
    const vd0: u32 = 0x7777_8888;
    var out_d: [8]u8 = undefined;
    try sc_d.allGather(std.mem.asBytes(&vd0), &out_d);
    th2.join();
    try t.expect(dctx.err == null);
    try t.expectEqualSlices(u8, &out_d, &dctx.out);
}

test "jaccl: Connection arrived FIFO wraps across RECV_POOL and ibv_shim_dest exposes sgid_index" {
    const t = std.testing;
    var d: c.ibv_shim_dest = std.mem.zeroes(c.ibv_shim_dest);
    d.sgid_index = 2;
    try t.expectEqual(@as(u8, 2), d.sgid_index);

    const half = RECV_POOL / 2;
    var cn: Connection = .{};
    for (0..RECV_POOL) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(64 + i) };
        cn.arrived_len += 1;
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(64 + i)), item.byte_len);
    }
    for (0..half) |i| {
        const tail = (cn.arrived_head + cn.arrived_len) % RECV_POOL;
        cn.arrived[tail] = .{ .slot = @intCast(i), .byte_len = @intCast(128 + i) };
        cn.arrived_len += 1;
    }
    for (half..RECV_POOL) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
    }
    for (0..half) |i| {
        const item = cn.popArrived().?;
        try t.expectEqual(@as(u8, @intCast(i)), item.slot);
        try t.expectEqual(@as(u32, @intCast(128 + i)), item.byte_len);
    }
    try t.expect(cn.popArrived() == null);
}

test "jaccl: Connection postReadyRecv and announceReady fail fast when peer failure is set" {
    var fail: FailureState = .{};
    fail.failed.store(true, .release);
    var cn: Connection = .{ .failure = &fail };
    try std.testing.expectError(error.JacclPeerFailed, cn.postReadyRecv());
    try std.testing.expectEqual(@as(usize, 0), cn.next_ready_offset);
    try std.testing.expectError(error.JacclPeerFailed, cn.announceReady());
    try std.testing.expectEqual(@as(usize, 0), cn.next_ready_offset);
}

test "jaccl: window sizing keeps total_chunks <= PIPELINE and send/recv wire lengths matched" {
    const t = std.testing;
    const boundary_bytes = [_]usize{
        1,
        4095,
        4096,
        4097,
        8191,
        8192,
        524287,
        524288,
        524289,
        1048576,
    };

    for (boundary_bytes) |n_bytes| {
        const byte_plan = windowChunkPlan(n_bytes, 1);
        try t.expect(byte_plan.total_chunks >= 1 and byte_plan.total_chunks <= PIPELINE);
        try t.expect(byte_plan.chunk_bytes >= FRAME_SIZE and byte_plan.chunk_bytes <= MAX_BUFFER_SIZE);
        try t.expect(byte_plan.total_chunks * byte_plan.chunk_bytes >= n_bytes);
        try t.expect((byte_plan.total_chunks - 1) * byte_plan.chunk_bytes < n_bytes);

        if (n_bytes <= MAX_BUFFER_SIZE) {
            const xfer = twoRankWireBytes(n_bytes);
            try t.expect(xfer >= n_bytes and xfer <= MAX_BUFFER_SIZE);
            try t.expectEqual(@as(usize, 0), xfer % 64);
        }

        for ([_]DType{ .u8, .bf16, .f16, .f32, .u32 }) |dt| {
            const elem_b = dt.elemBytes();
            const counts = [_]usize{
                @max(@as(usize, 1), n_bytes / elem_b),
                @min(PIPELINE * MAX_BUFFER_SIZE / elem_b, (n_bytes + elem_b - 1) / elem_b),
            };
            for (counts) |count| {
                const plan = windowChunkPlan(count, elem_b);
                try t.expect(plan.total_chunks >= 1 and plan.total_chunks <= PIPELINE);
                try t.expect(plan.chunk_bytes >= FRAME_SIZE and plan.chunk_bytes <= MAX_BUFFER_SIZE);
                try t.expectEqual(@as(usize, 0), plan.chunk_bytes % elem_b);
                try t.expectEqual(plan.chunk_bytes, plan.elems_per_chunk * elem_b);
                try t.expect(plan.total_chunks * plan.elems_per_chunk >= count);
                try t.expect((plan.total_chunks - 1) * plan.elems_per_chunk < count);

                // Both prepareReceives and postSendAllBytes post `plan.chunk_bytes` for every chunk in `0..plan.total_chunks`.
                var covered_elems: usize = 0;
                for (0..plan.total_chunks) |chunk_idx| {
                    const off = chunk_idx * plan.elems_per_chunk;
                    const elems = @min(plan.elems_per_chunk, count - off);
                    try t.expect(elems > 0);
                    try t.expect(elems * elem_b <= plan.chunk_bytes);
                    covered_elems += elems;
                }
                try t.expectEqual(count, covered_elems);
            }
        }
    }
}

test "jaccl: RingGroup transfer sizing matches s_xfer and r_xfer across uneven counts" {
    const t = std.testing;
    var saw_zero_tail = false;
    var saw_partial_chunk = false;

    for ([_]usize{ 2, 3, 4, 8 }) |size| {
        for ([_]DType{ .u8, .bf16, .f32 }) |dt| {
            const elem_b = dt.elemBytes();
            for ([_]usize{ 1, 3, 5, 7, 13, 2049, 4097, 524289 }) |count| {
                const chunk_elems = (count + size - 1) / size;
                const max_bytes = chunk_elems * elem_b;
                const step_bytes = (bufferSizeFromMessage(chunk_elems * elem_b).bytes / elem_b) * elem_b;

                var send_chunk: [MAX_PEERS]usize = undefined;
                var recv_chunk: [MAX_PEERS]usize = undefined;
                for (0..size) |r| {
                    send_chunk[r] = r;
                    recv_chunk[r] = (r + size - 1) % size;
                }

                // Both reduce-scatter (size - 1 steps) and all-gather (size - 1 steps).
                for (0..2 * (size - 1)) |_| {
                    var off_b: usize = 0;
                    while (off_b < max_bytes) : (off_b += step_bytes) {
                        for (0..size) |r| {
                            const right = (r + 1) % size;
                            const tx = ringStepTransfer(
                                send_chunk[r] * chunk_elems,
                                recv_chunk[r] * chunk_elems,
                                chunk_elems,
                                count,
                                elem_b,
                                off_b,
                                step_bytes,
                            );
                            const rx = ringStepTransfer(
                                send_chunk[right] * chunk_elems,
                                recv_chunk[right] * chunk_elems,
                                chunk_elems,
                                count,
                                elem_b,
                                off_b,
                                step_bytes,
                            );
                            try t.expectEqual(tx.s_len, rx.r_len);
                            try t.expectEqual(tx.s_xfer, rx.r_xfer);
                            try t.expect(tx.s_xfer <= MAX_BUFFER_SIZE);
                            if (tx.s_len == 0) {
                                try t.expectEqual(@as(usize, 0), tx.s_xfer);
                                saw_zero_tail = true;
                            } else {
                                try t.expect(tx.s_xfer >= FRAME_SIZE);
                                try t.expectEqual(@as(usize, 0), tx.s_xfer % FRAME_SIZE);
                                try t.expect(tx.s_xfer >= tx.s_len);
                                if (tx.s_len < step_bytes) saw_partial_chunk = true;
                            }
                        }
                    }
                    for (0..size) |r| {
                        send_chunk[r] = recv_chunk[r];
                        recv_chunk[r] = (recv_chunk[r] + size - 1) % size;
                    }
                }
            }
        }
    }
    try t.expect(saw_zero_tail);
    try t.expect(saw_partial_chunk);
}

test "jaccl: Connection ready credit offset alternation and CQE accounting" {
    const t = std.testing;

    // Credit buffer regions in recv_pool[RECV_POOL - 1] are disjoint and alternate 0 <-> 64.
    var off: usize = 0;
    try t.expectEqual(@as(usize, 0), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 64), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 0), off);
    off = Connection.nextReadyRecvOffset(off);
    try t.expectEqual(@as(usize, 64), off);
    try t.expectEqual(@as(usize, 64), Connection.ready_bytes);
    try t.expect(3 * Connection.ready_bytes <= MAX_BUFFER_SIZE);

    var cn: Connection = .{};
    var done: [PIPELINE]usize = @splat(0);

    // Ready receive completions accumulate credit; awaitReady consumes one at a time without polling CQ.
    const ready_recv_wc: c.ibv_shim_wc = .{
        .wr_id = Connection.ready_recv_wr << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = Connection.ready_bytes,
        .qp_num = 1,
    };
    try cn.applyWc(ready_recv_wc, &done);
    try cn.applyWc(ready_recv_wc, &done);
    try t.expectEqual(@as(usize, 2), cn.ready_received);
    try cn.awaitReady(&done);
    try t.expectEqual(@as(usize, 1), cn.ready_received);
    try cn.awaitReady(&done);
    try t.expectEqual(@as(usize, 0), cn.ready_received);

    // Ready send completion is explicitly handled without altering data send/recv accounting.
    cn.pending_sends = 1;
    const ready_send_wc: c.ibv_shim_wc = .{
        .wr_id = Connection.ready_send_wr << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = Connection.ready_bytes,
        .qp_num = 1,
    };
    try cn.applyWc(ready_send_wc, &done);
    try t.expectEqual(@as(usize, 0), cn.ready_received);
    try t.expectEqual(@as(usize, 1), cn.pending_sends);
    try t.expectEqual(@as(usize, 0), cn.arrived_len);
    try t.expectEqual(@as(usize, 0), done[0]);
    try t.expectEqual(@as(usize, 0), done[1]);

    // Data send completion decrements pending_sends and updates send_buf_done slot.
    const data_send_wc: c.ibv_shim_wc = .{
        .wr_id = (SEND_WR << 16) | (1 << 8) | 0,
        .status = 0,
        .opcode = 0,
        .byte_len = FRAME_SIZE,
        .qp_num = 1,
    };
    try cn.applyWc(data_send_wc, &done);
    try t.expectEqual(@as(usize, 0), cn.pending_sends);
    try t.expectEqual(@as(usize, 0), done[0]);
    try t.expectEqual(@as(usize, 1), done[1]);
    try t.expectError(error.JacclUnexpectedSendWc, cn.applyWc(data_send_wc, &done));

    // Data recv completions enqueue into arrived FIFO and guard against overflow.
    for (0..RECV_POOL) |slot| {
        try cn.applyWc(.{
            .wr_id = (RECV_WR << 16) | slot,
            .status = 0,
            .opcode = 0,
            .byte_len = @intCast(FRAME_SIZE + slot),
            .qp_num = 1,
        }, &done);
    }
    try t.expectEqual(RECV_POOL, cn.arrived_len);
    try t.expectError(error.JacclRecvQueueOverflow, cn.applyWc(.{
        .wr_id = RECV_WR << 16,
        .status = 0,
        .opcode = 0,
        .byte_len = FRAME_SIZE,
        .qp_num = 1,
    }, &done));
    const first = cn.popArrived().?;
    try t.expectEqual(@as(u8, 0), first.slot);
    try t.expectEqual(@as(u32, FRAME_SIZE), first.byte_len);
}

test "jaccl: TP4 single exchange fits the padded SGE in the registered buffer" {
    const expect = std.testing.expect;
    for (MAX_BUFFER_SIZE - 63..MAX_BUFFER_SIZE + 1) |len| {
        try expect(fitsFourExchange(len, MAX_BUFFER_SIZE));
        try expect(!fitsFourExchange(len, MAX_BUFFER_SIZE - 1));
    }
    try expect(fitsFourExchange(MAX_BUFFER_SIZE - 64, MAX_BUFFER_SIZE - 1));
    try expect(!fitsFourExchange(MAX_BUFFER_SIZE + 1, MAX_BUFFER_SIZE));
    try expect(!fitsFourExchange(std.math.maxInt(usize), MAX_BUFFER_SIZE));
}

test "jaccl: TP4 fused bf16 sum rounds in rank order through the vector tail" {
    const a: [17]u16 = @splat(f32ToBf16(256.0));
    const b: [17]u16 = @splat(f32ToBf16(1.0));
    const c0: [17]u16 = @splat(f32ToBf16(-256.0));
    var d: [17]u16 = undefined;
    for (&d, 0..) |*x, i| x.* = f32ToBf16(@floatFromInt(i + 1));
    var out: [17]u16 = undefined;
    c.ibv_shim_bf16_sum4(&a, &b, &c0, &d, &out, out.len);
    try std.testing.expectEqualSlices(u16, &d, &out);
    c.ibv_shim_bf16_sum4_sw(&a, &b, &c0, &d, &out, out.len);
    try std.testing.expectEqualSlices(u16, &d, &out);
}

test "jaccl: TP4 bf16 sum equals three rounded two-rank sums on both dispatch paths" {
    const edge = [_]u16{
        f32ToBf16(1.0), f32ToBf16(-1.25), 0x3f81, 0x3b80, 0xbf81,             0xbb80,           0x0000,         0x8000, 0x7f80, 0xff80,
        0x7fc1,         0xffc5,           0x7f81, 0xff81, 0x0001,             0x007f,           0x8001,         0x0040, 0x8040, 0x7f7f,
        0xff7f,         0x7b00,           0xfb00, 0x0080, f32ToBf16(65536.0), f32ToBf16(-3.75), f32ToBf16(1.5),
    };
    const n = edge.len * edge.len;
    var lanes: [4][n]u16 = undefined;
    for (0..n) |i| {
        lanes[0][i] = edge[i % edge.len];
        lanes[1][i] = edge[(i / edge.len) % edge.len];
        lanes[2][i] = edge[(i * 7 + 3) % edge.len];
        lanes[3][i] = edge[(i * 13 + 5) % edge.len];
    }
    var ab: [n]u16 = undefined;
    var abc: [n]u16 = undefined;
    var want: [n]u16 = undefined;
    c.ibv_shim_bf16_sum2_sw(&lanes[0], &lanes[1], &ab, n);
    c.ibv_shim_bf16_sum2_sw(&ab, &lanes[2], &abc, n);
    c.ibv_shim_bf16_sum2_sw(&abc, &lanes[3], &want, n);
    var got: [n]u16 = undefined;
    c.ibv_shim_bf16_sum4_sw(&lanes[0], &lanes[1], &lanes[2], &lanes[3], &got, n);
    try std.testing.expectEqualSlices(u16, &want, &got);
    // The vector path may keep either payload when two NaNs meet; every other result is bit-exact.
    c.ibv_shim_bf16_sum4(&lanes[0], &lanes[1], &lanes[2], &lanes[3], &got, n);
    for (want, got) |w, g| {
        if (w & 0x7fff > 0x7f80) try std.testing.expect(g & 0x7fff > 0x7f80) else try std.testing.expectEqual(w, g);
    }
}

test "jaccl: four TB5 ranks gather and reduce across fixed, direct and windowed mesh paths" {
    const world = std.c.getenv("MLX_WORLD_SIZE") orelse return error.SkipZigTest;
    if (!std.mem.eql(u8, std.mem.span(world), "4")) return error.SkipZigTest;
    const rank = try std.fmt.parseInt(u32, std.mem.span(std.c.getenv("MLX_RANK") orelse return error.MissingMeshRank), 10);
    const devices = std.mem.span(std.c.getenv("MLX_IBV_DEVICES") orelse return error.MissingMeshDevices);
    const coord = std.mem.span(std.c.getenv("MLX_JACCL_COORDINATOR") orelse return error.MissingMeshCoordinator);
    const a = std.testing.allocator;
    var group = try JacclGroup.init(a, rank, 4, devices, coord, true);
    defer group.deinit();
    try std.testing.expect(group.backend == .mesh);
    if (group.backend.mesh.fixed_sum_peers == null) return error.JacclFixedSumUnavailable;

    // Hidden-row sums (5,120) alternate with every other path; each rank in turn lags 2 ms behind the rest.
    for ([_]usize{ 5120, 2, 5120, MESH_RS_MIN_BYTES / 2 + 1, 5120, PIPELINE * MAX_BUFFER_SIZE / 2 + 3, 5120 }, 0..) |count, round| {
        const values = try a.alloc(u16, count);
        defer a.free(values);
        const gathered = try a.alloc(u16, count * 4);
        defer a.free(gathered);
        for (values, 0..) |*v, i| v.* = f32ToBf16(@floatFromInt(i % 17 + round + rank));
        try group.allGather(@ptrCast(values.ptr), @ptrCast(gathered.ptr), count * @sizeOf(u16));
        for (0..4) |peer| {
            for (gathered[peer * count ..][0..count], 0..) |v, i| {
                try std.testing.expectEqual(f32ToBf16(@floatFromInt(i % 17 + round + peer)), v);
            }
        }
        const repeats: usize = if (count == 5120) 3 else 1;
        for (0..repeats) |pass| {
            for (values, 0..) |*v, i| v.* = f32ToBf16(@floatFromInt(i % 17 + round + pass + rank));
            if (repeats > 1 and (round + pass) % 4 == rank) {
                var delay = std.c.timespec{ .sec = 0, .nsec = 2 * std.time.ns_per_ms };
                _ = std.c.nanosleep(&delay, null);
            }
            try group.allSumBF16(values.ptr, values.ptr, count);
            for (values, 0..) |v, i| try std.testing.expectEqual(f32ToBf16(@floatFromInt(4 * (i % 17 + round + pass) + 6)), v);
        }
    }
}

test "jaccl: TP4 peers announce posted receives before waiting or sending payloads" {
    const t = std.testing;
    const Buf = struct { data: [*]u8, num_bytes: usize };
    const Peer = struct {
        recv_pool: [1]Buf,
        announcements: *usize,
        announced: bool = false,
        ready: bool = false,
        posted: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            try t.expectEqual(@as(usize, 0), slot);
            try t.expectEqual(@as(usize, 0), self.posted);
            self.posted = bytes;
        }
        pub fn announceReady(self: *@This()) !void {
            try t.expect(self.posted > 0 and !self.announced);
            self.announcements.* += 1;
            self.announced = true;
        }
        pub fn awaitReady(self: *@This(), _: ?*[PIPELINE]usize) !void {
            try t.expectEqual(@as(usize, 3), self.announcements.*);
            try t.expect(self.announced and !self.ready);
            self.ready = true;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            const bytes = self.posted;
            self.posted = 0;
            self.announced = false;
            self.ready = false;
            self.announcements.* -= 1;
            return .{ .slot = 0, .byte_len = @intCast(bytes) };
        }
        pub fn pollEvents(_: *@This(), _: ?*[PIPELINE]usize) !usize {
            return error.UnexpectedPoll;
        }
    };
    const Mesh = struct {
        rank: usize,
        conns: [1][]Peer,
        tx: Buf,
        expected: usize = 0,
        drained: usize = 0,

        pub fn drainWireSends(self: *@This(), _: usize) !void {
            self.drained += 1;
        }
        pub fn sendBuf(self: *@This(), _: usize, _: usize) *Buf {
            return &self.tx;
        }
        pub fn postSendAllBytes(self: *@This(), _: usize, _: usize, bytes: usize) !void {
            try t.expectEqual(self.expected, bytes);
            for (self.conns[0], 0..) |*peer, rank| {
                if (rank == self.rank) {
                    try t.expectEqual(@as(usize, 0), peer.posted);
                    continue;
                }
                try t.expect(peer.ready);
                try t.expectEqual(bytes, peer.posted);
                @memset(std.mem.bytesAsSlice(u16, peer.recv_pool[0].data[0..bytes]), f32ToBf16(@floatFromInt(rank + 1)));
                peer.arrived_len = 1;
            }
        }
    };

    for (0..4) |rank| {
        var tx: [10240]u8 align(16) = undefined;
        var rx: [4][10240]u8 align(16) = undefined;
        var peers: [4]Peer = undefined;
        var announcements: usize = 0;
        for (&peers, &rx) |*peer, *buf| peer.* = .{ .announcements = &announcements, .recv_pool = .{.{ .data = buf, .num_bytes = buf.len }} };
        var mesh = Mesh{ .rank = rank, .conns = .{&peers}, .tx = .{ .data = &tx, .num_bytes = tx.len } };
        var mesh_peers: [4]MeshPeer = undefined;
        for (&peers, 0..) |*peer, i| mesh_peers[i] = MeshPeer.from(Peer, peer);
        const host = FourExchangeHost.from(Mesh, &mesh, &mesh_peers);
        const input: [5120]u16 = @splat(f32ToBf16(@floatFromInt(rank + 1)));
        for ([_]usize{ 2, 33, 5120 }, [_]usize{ 64, 128, 10240 }) |count, expected| {
            mesh.expected = expected;
            const bytes = std.mem.sliceAsBytes(input[0..count]);
            var gathered: [4 * input.len]u16 = undefined;
            try exchangeFour(.gather, host, 0, bytes, @ptrCast(&gathered));
            for (0..4) |p| {
                const value = f32ToBf16(@floatFromInt(p + 1));
                for (gathered[p * count ..][0..count]) |v| try t.expectEqual(value, v);
            }
            var sum: [input.len]u16 = undefined;
            try exchangeFour(.bf16_sum, host, 0, bytes, @ptrCast(&sum));
            for (sum[0..count]) |v| try t.expectEqual(f32ToBf16(10), v);
            for (peers) |peer| try t.expectEqual(@as(usize, 0), peer.posted);
        }
        try t.expectEqual(@as(usize, 6), mesh.drained);
    }
}

test "jaccl: fixed TP4 receives tolerate peers one sum ahead without credits" {
    const Peer = struct {
        recv_pool: [2]SharedBuffer,
        rq: [2]usize = undefined,
        rq_head: usize = 0,
        posted: usize = 0,
        cq: [2]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        sent: usize = 0,
        received: usize = 0,
        rank: usize,

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (self.posted == 2 or bytes != 10240) return error.InvalidReceive;
            self.rq[(self.rq_head + self.posted) % 2] = slot;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), tx: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != 10240 or self.pending_sends != 0) return error.InvalidSend;
            try std.testing.expectEqual(f32ToBf16(@floatFromInt(self.sent)), std.mem.bytesToValue(u16, tx.data[0..2]));
            self.pending_sends = 1;
            self.sent += 1;
            // A fast peer may send its next sum as soon as it sees the current local payload.
            while (self.received < self.sent + 1) {
                if (self.posted == 0 or self.arrived_len == 2) return error.DroppedPacket;
                const slot = self.rq[self.rq_head % 2];
                self.rq_head += 1;
                self.posted -= 1;
                @memset(std.mem.bytesAsSlice(u16, self.recv_pool[slot].data[0..bytes]), f32ToBf16(@floatFromInt(self.received + self.rank)));
                self.cq[(self.cq_head + self.arrived_len) % 2] = .{ .slot = @intCast(slot), .byte_len = @intCast(bytes) };
                self.received += 1;
                self.arrived_len += 1;
            }
        }
        pub fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends != 1) return error.UnexpectedPoll;
            self.pending_sends = 0;
            return 1;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            const item = self.cq[self.cq_head % 2];
            self.cq_head += 1;
            self.arrived_len -= 1;
            return item;
        }
    };
    var rx: [4][2][10240]u8 align(16) = undefined;
    var buf: [10240]u8 align(16) = undefined;
    var tx = SharedBuffer{ .data = &buf, .num_bytes = buf.len };
    var peers: [4]Peer = undefined;
    var fixed_peers: [4]FixedPeer = undefined;
    for (&peers, &rx, 0..) |*peer, *buffers, rank| {
        peer.* = .{ .rank = rank, .recv_pool = .{
            .{ .data = &buffers[0], .num_bytes = buf.len }, .{ .data = &buffers[1], .num_bytes = buf.len },
        } };
        fixed_peers[rank] = FixedPeer.from(Peer, peer);
        if (rank != 0) try primeFixedReceives(fixed_peers[rank]);
    }
    var row: [5120]u16 = undefined;
    for (0..8) |step| {
        @memset(&row, f32ToBf16(@floatFromInt(step)));
        try sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row));
        for (row) |value| try std.testing.expectEqual(f32ToBf16(@floatFromInt(4 * step + 6)), value);
    }
}

test "jaccl: fixed TP4 setup requires every rank to have a working queue" {
    const Votes = struct {
        remote: [3]u8,
        pub fn allGather(self: *@This(), own: []const u8, result: []u8) !void {
            result[0] = own[0];
            @memcpy(result[1..], &self.remote);
        }
    };
    for (0..4) |failed| {
        var peers = Votes{ .remote = @splat(1) };
        if (failed != 0) peers.remote[failed - 1] = 0;
        const local_error: ?anyerror = if (failed == 0) error.JacclCreateQpFailed else null;
        try std.testing.expect(!try allFixedQueuesReady(rpc.Channel.from(Votes, &peers), local_error));
    }
    var all_ok = Votes{ .remote = @splat(1) };
    try std.testing.expect(try allFixedQueuesReady(rpc.Channel.from(Votes, &all_ok), null));
}

test "jaccl: sumFourFixed latches failure and drains peer sends on unexpected fixed sum" {
    const t = std.testing;
    const BadPeer = struct {
        recv_pool: [2]SharedBuffer,
        failure: ?*FailureState = null,
        arrived: ArrivedRecv = .{ .slot = 0, .byte_len = fixed_sum_bytes },
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        posts: usize = 0,

        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, _: usize, _: u64) !void {
            if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
            self.pending_sends += 1;
            self.posts += 1;
            self.arrived_len = 1;
        }
        pub fn postRecvBytes(_: *@This(), _: usize, _: usize) !void {
            return error.UnexpectedRecvPost;
        }
        pub fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.failure) |f| if (f.failed.load(.acquire)) return error.JacclPeerFailed;
            if (self.pending_sends == 0) return error.UnexpectedPoll;
            self.pending_sends -= 1;
            return 1;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return self.arrived;
        }
    };

    const cases = [_]ArrivedRecv{
        .{ .slot = 0, .byte_len = fixed_sum_bytes - 64 },
        .{ .slot = 2, .byte_len = fixed_sum_bytes },
    };
    for (cases) |bad| {
        var rx: [4][2][fixed_sum_bytes]u8 align(16) = undefined;
        var tx_mem: [fixed_sum_bytes]u8 align(16) = @splat(0);
        var tx = SharedBuffer{ .data = &tx_mem, .num_bytes = tx_mem.len };
        var failure: FailureState = .{};
        var peers: [4]BadPeer = undefined;
        var fixed_peers: [4]FixedPeer = undefined;
        for (&peers, &rx, 0..) |*peer, *bufs, p| {
            peer.* = .{
                .failure = &failure,
                .arrived = if (p == 1) bad else .{ .slot = 0, .byte_len = fixed_sum_bytes },
                .recv_pool = .{
                    .{ .data = &bufs[0], .num_bytes = fixed_sum_bytes },
                    .{ .data = &bufs[1], .num_bytes = fixed_sum_bytes },
                },
            };
            fixed_peers[p] = FixedPeer.from(BadPeer, peer);
        }
        var row: [5120]u16 = @splat(f32ToBf16(1.0));
        try t.expectError(error.JacclUnexpectedFixedSum, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expect(failure.failed.load(.acquire));
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 0), peer.pending_sends);
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
        // Subsequent calls fail immediately without overwriting tx or posting sends.
        @memset(&tx_mem, 0xaa);
        @memset(&row, f32ToBf16(2.0));
        try t.expectError(error.JacclPeerFailed, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expectEqual(@as(u8, 0xaa), tx_mem[0]);
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
    }
}

test "jaccl: M-27 stalled awaitReady/pollEvents hits monotonic deadline and honors cancel and peer close" {
    const t = std.testing;

    // 1. Monotonic deadline on stalled awaitReady/pollEvents transitions cleanly to JacclCollectiveTimeout.
    var fail: FailureState = .{};
    var cn: Connection = .{ .failure = &fail, .timeout_ns = 5 * std.time.ns_per_ms };
    const t0 = Connection.nowNs();
    try t.expectError(error.JacclCollectiveTimeout, cn.awaitReady(null));
    const elapsed_ms = @divTrunc(Connection.nowNs() - t0, std.time.ns_per_ms);
    try t.expect(elapsed_ms >= 4 and elapsed_ms < 500);
    try t.expect(fail.isFailed());
    try t.expect(fail.timed_out.load(.acquire));
    // Subsequent waits fail immediately with JacclPeerFailed.
    try t.expectError(error.JacclPeerFailed, cn.pollEvents(null));

    // 2. External shutdown cancellation aborts a long-deadline awaitReady immediately.
    var cancel_fail: FailureState = .{};
    var cancel_cn: Connection = .{ .failure = &cancel_fail, .timeout_ns = DEFAULT_COLLECTIVE_TIMEOUT_NS };
    const Canceller = struct {
        f: *FailureState,
        pub fn run(ctx: @This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            ctx.f.cancel();
        }
    };
    const ct0 = Connection.nowNs();
    const thr = try std.Thread.spawn(.{}, Canceller.run, .{Canceller{ .f = &cancel_fail }});
    try t.expectError(error.JacclCancelled, cancel_cn.awaitReady(null));
    thr.join();
    try t.expect(@divTrunc(Connection.nowNs() - ct0, std.time.ns_per_ms) < 500);

    // 3. Idle-wait mode does not spuriously time out on timeout_ns, yet exits promptly on closed peer.
    var idle_fail: FailureState = .{};
    var closed_flag = std.atomic.Value(bool).init(false);
    const ClosedProbe = struct {
        pub fn check(ctx: *const anyopaque) bool {
            const flag: *const std.atomic.Value(bool) = @ptrCast(@alignCast(ctx));
            return flag.load(.acquire);
        }
        pub fn trip(flag: *std.atomic.Value(bool)) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 25 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            flag.store(true, .release);
        }
    };
    var idle_cn: Connection = .{
        .failure = &idle_fail,
        .timeout_ns = 5 * std.time.ns_per_ms,
        .allow_idle_wait = true,
        .peer_closed_fn = ClosedProbe.check,
        .peer_closed_ctx = &closed_flag,
    };
    const trip_thr = try std.Thread.spawn(.{}, ClosedProbe.trip, .{&closed_flag});
    try t.expectError(error.JacclTcpClosed, idle_cn.awaitReady(null));
    trip_thr.join();
    try t.expect(idle_fail.isFailed());

    // 4. resetStall() clears prior stall_start_ns so an idle gap longer than timeout_ns never causes a false timeout.
    var fresh_fail: FailureState = .{};
    var fresh_cn: Connection = .{ .failure = &fresh_fail, .timeout_ns = 10 * std.time.ns_per_ms };
    _ = try fresh_cn.pollEvents(null); // records stall_start_ns
    try t.expect(fresh_cn.stall_start_ns != 0);
    var gap = std.c.timespec{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
    _ = std.c.nanosleep(&gap, null);
    fresh_cn.resetStall();
    try t.expectEqual(@as(usize, 0), try fresh_cn.pollEvents(null));
    try t.expect(!fresh_fail.isFailed());
}

test "jaccl: M-29 follower connect retries across full coordinator deadline past 20 attempts" {
    const t = std.testing;
    const a = t.allocator;

    // 1. Delayed leader (80ms) with 1..2ms backoff forces >30 retries (> old 20-attempt cap) and must succeed.
    const port = try testFreePort();
    const addr = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr);

    const DelayedLeader = struct {
        addr: []const u8,
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 80 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            var sc = TcpSideChannel.init(std.heap.c_allocator, 0, 2, ctx.addr, 2_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            sc.barrier() catch |e| {
                ctx.err = e;
                return;
            };
        }
    };
    var lctx: DelayedLeader = .{ .addr = addr };
    const th = try std.Thread.spawn(.{}, DelayedLeader.run, .{&lctx});
    var sc1 = try TcpSideChannel.initWithOptions(a, 1, 2, addr, 1_500, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
    });
    defer sc1.deinit();
    try sc1.barrier();
    th.join();
    try t.expect(lctx.err == null);

    // 2. When leader never listens, follower retries until timeout_ms and returns JacclCoordinatorTimeout.
    const dead_port = try testFreePort();
    const dead_addr = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{dead_port});
    defer a.free(dead_addr);
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 60, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
    }));
    try t.expect(monotonicMs() - t0 >= 50);

    // 3. Cancellation aborts follower connect immediately without waiting for timeout_ms.
    var cancel = std.atomic.Value(bool).init(false);
    const CancelSoon = struct {
        flag: *std.atomic.Value(bool),
        pub fn run(ctx: @This()) void {
            var slp = std.c.timespec{ .sec = 0, .nsec = 15 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&slp, null);
            ctx.flag.store(true, .seq_cst);
        }
    };
    const cth = try std.Thread.spawn(.{}, CancelSoon.run, .{CancelSoon{ .flag = &cancel }});
    const ct0 = monotonicMs();
    try t.expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 5_000, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 5,
        .cancel = &cancel,
    }));
    cth.join();
    try t.expect(monotonicMs() - ct0 < 500);
}

test "jaccl: M-30 loopback TcpSideChannel startup Handshake passes on match and rejects config mismatch" {
    const t = std.testing;
    const a = t.allocator;

    const cfg_a: [16]u8 = @splat(0x11);
    const cfg_b: [16]u8 = @splat(0x22);

    const Peer = struct {
        addr: []const u8,
        digest: [16]u8,
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 2_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc), rpc.Handshake.init(1, 2, ctx.digest)) catch |e| {
                ctx.err = e;
                return;
            };
        }
    };

    // Matching configs succeed.
    const port1 = try testFreePort();
    const addr1 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port1});
    defer a.free(addr1);
    var p1: Peer = .{ .addr = addr1, .digest = cfg_a };
    const th1 = try std.Thread.spawn(.{}, Peer.run, .{&p1});
    var sc0_ok = try TcpSideChannel.init(a, 0, 2, addr1, 2_000);
    defer sc0_ok.deinit();
    try rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc0_ok), rpc.Handshake.init(0, 2, cfg_a));
    th1.join();
    try t.expect(p1.err == null);

    // Mismatched configs fail loudly on both ranks at connect time.
    const port2 = try testFreePort();
    const addr2 = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port2});
    defer a.free(addr2);
    var p2: Peer = .{ .addr = addr2, .digest = cfg_b };
    const th2 = try std.Thread.spawn(.{}, Peer.run, .{&p2});
    var sc0_bad = try TcpSideChannel.init(a, 0, 2, addr2, 2_000);
    defer sc0_bad.deinit();
    try t.expectError(error.SushiTpConfigMismatch, rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc0_bad), rpc.Handshake.init(0, 2, cfg_a)));
    th2.join();
    try t.expectEqual(@as(?anyerror, error.SushiTpConfigMismatch), p2.err);
}

test "jaccl: R3W-12 TcpSideChannel validates rank/size and u8 reduce slices accept larger dst" {
    const t = std.testing;
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 0, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 1, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, MAX_PEERS + 1, "127.0.0.1:0", 100, .{}));
    try t.expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 2, 2, "127.0.0.1:0", 100, .{}));

    const src = [_]u8{ 1, 2, 3, 4 };
    var dst = [_]u8{ 10, 20, 30, 40, 50, 60, 70, 80 };
    reduceAddSlice(.u8, &src, &dst);
    try t.expectEqualSlices(u8, &.{ 11, 22, 33, 44, 50, 60, 70, 80 }, &dst);

    const a = [_]u8{ 1, 2, 3, 4 };
    const b = [_]u8{ 5, 6, 7, 8 };
    var dst2 = [_]u8{ 0, 0, 0, 0, 99, 99, 99, 99 };
    reduceAddTwoSlice(.u8, &a, &b, &dst2);
    try t.expectEqualSlices(u8, &.{ 6, 8, 10, 12, 99, 99, 99, 99 }, &dst2);
}

fn testFreePort() !u16 {
    const probe = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
    if (probe < 0) return error.JacclTcpError;
    defer _ = c.close(probe);
    const one: c_int = 1;
    _ = c.setsockopt(probe, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
    sa.sin_len = @sizeOf(c.struct_sockaddr_in);
    sa.sin_family = c.AF_INET;
    sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
    sa.sin_port = 0;
    if (c.bind(probe, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)) != 0) return error.JacclTcpBindFailed;
    var slen: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    if (c.getsockname(probe, @ptrCast(&sa), &slen) != 0) return error.JacclTcpError;
    return std.mem.bigToNative(u16, sa.sin_port);
}

fn testLoopbackAddr(allocator: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(allocator, "127.0.0.1:{d}", .{try testFreePort()});
}

fn testOpenFds() usize {
    var open: usize = 0;
    var fd: c_int = 0;
    while (fd < 1024) : (fd += 1) {
        if (std.c.fcntl(fd, std.c.F.GETFD) != -1) open += 1;
    }
    return open;
}

fn testThreadCpuNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.THREAD_CPUTIME_ID, &ts);
    return @as(i64, @intCast(ts.sec)) * std.time.ns_per_s + @as(i64, @intCast(ts.nsec));
}

const TestCancelLater = struct {
    failure: *FailureState,
    after_ms: i64,
    cancelled_at_ns: i64 = 0,

    fn run(self: *TestCancelLater) void {
        sleepMs(self.after_ms);
        self.cancelled_at_ns = Connection.nowNs();
        self.failure.cancel();
    }
};

// The side channel comes up before any device opens, so a host with no RDMA reaches every formation wait.
const test_two_rank_mesh = "[[null, \"rdma_none\"], [\"rdma_none\", null]]";

test "jaccl: a formation ends at its deadline on either rank and leaves no socket open" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const fds = testOpenFds();
    // Rank 0 listens on the same port every round: a port a failed formation still held would refuse the bind.
    for ([_]u32{ 1, 0, 0, 1, 0 }) |rank| {
        const t0 = monotonicMs();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60 }));
        const took_ms = monotonicMs() - t0;
        try t.expect(took_ms >= 50 and took_ms < 1500);
    }
    // No budget, a negative one, an instant from before the clock started: each ends at once, none waits forever.
    for ([_]FormOptions{ .{ .deadline_ms = 0 }, .{ .deadline_ms = std.math.minInt(i64) }, .{ .deadline_at_ms = 0 }, .{ .deadline_at_ms = -1 } }) |spent| {
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, spent));
    }
    try t.expectEqual(fds, testOpenFds());

    // A follower that starts before its leader listens still gets many tries inside a switch budget.
    const live = try Formation.begin(a, .{});
    defer live.abandon(a);
    try t.expect(live.connect.max_wait_ms * 16 <= DEFAULT_FORMATION_DEADLINE_MS);
    const launch = try Formation.begin(a, .{ .deadline_ms = DEFAULT_COORD_DEADLINE_MS });
    defer launch.abandon(a);
    try t.expectEqual(DEFAULT_CONNECT_MAX_WAIT_MS, launch.connect.max_wait_ms);
}

test "jaccl: cancel ends a formation in flight and stays latched until the owner resets it" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const fds = testOpenFds();
    for ([_]u32{ 1, 0 }) |rank| {
        var failure: FailureState = .{};
        failure.markTimedOut(); // left by an earlier group
        var later: TestCancelLater = .{ .failure = &failure, .after_ms = 15 };
        const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
        const t0 = monotonicMs();
        const formed = JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 20_000, .failure = &failure });
        const took_ms = monotonicMs() - t0;
        thread.join();
        try t.expectError(error.JacclCancelled, formed);
        try t.expect(took_ms < 2_000);
        try t.expect(!failure.isFailed() and !failure.timed_out.load(.acquire));

        try t.expectError(error.JacclCancelled, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 20_000, .failure = &failure }));
        failure.reset();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 40, .failure = &failure }));
    }
    try t.expectEqual(fds, testOpenFds());
}

test "jaccl: side-channel exchanges share one formation deadline" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const SilentPeer = struct {
        addr: []const u8,
        release: std.atomic.Value(bool) = .init(false),
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            sc.barrier() catch |e| {
                ctx.err = e;
            };
            while (!ctx.release.load(.acquire)) sleepMs(1);
        }
    };
    var peer: SilentPeer = .{ .addr = addr };
    const thread = try std.Thread.spawn(.{}, SilentPeer.run, .{&peer});
    defer thread.join();
    defer peer.release.store(true, .release);

    var sc0 = try TcpSideChannel.init(a, 0, 2, addr, 10_000);
    defer sc0.deinit();
    sc0.form_deadline_ms = monotonicMs() + 300;
    try sc0.barrier();
    // The peer answers nothing more: this exchange ends at the formation deadline, far inside its own 10 s.
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc0.barrier());
    try t.expect(monotonicMs() - t0 < 3_000);
    // A formation with a long budget never stretches an exchange past the channel's own timeout.
    sc0.form_deadline_ms = monotonicMs() + 60_000;
    sc0.io_timeout_ms = 100;
    const t1 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc0.barrier());
    try t.expect(monotonicMs() - t1 < 3_000);
    try t.expect(peer.err == null);
}

test "jaccl: an idle wait settles into sleeps under 1% CPU and ends on cancel" {
    const t = std.testing;
    var failure: FailureState = .{};
    var cn: Connection = .{ .failure = &failure, .allow_idle_wait = true };

    // With a completion queue the wait reads the clock once per STALL_CHECK_POLLS until it starts to sleep.
    for ([_]bool{ true, false }) |has_cq| {
        const settle_by_ns = Connection.nowNs() + std.time.ns_per_s;
        while (cn.idle_sleep_ns < IDLE_SLEEP_MAX_NS) {
            try t.expect(Connection.nowNs() < settle_by_ns);
            try cn.stalled(has_cq);
        }
        const polls = 40;
        const cpu0 = testThreadCpuNs();
        const wall0 = Connection.nowNs();
        for (0..polls) |_| try cn.stalled(has_cq);
        const cpu_ns = testThreadCpuNs() - cpu0;
        const wall_ns = Connection.nowNs() - wall0;
        try t.expect(wall_ns >= polls * @as(i64, IDLE_SLEEP_MAX_NS));
        try t.expect(cpu_ns * 100 < wall_ns);
        try t.expect(!failure.isFailed());

        // Activity restarts the wait without sleeps, so a busy exchange never pays the idle cap.
        cn.resetStall();
        try cn.stalled(has_cq);
        try t.expectEqual(@as(u32, 0), cn.idle_sleep_ns);
    }

    var later: TestCancelLater = .{ .failure = &failure, .after_ms = 20 };
    const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
    const waited = cn.awaitReady(null);
    const woke_ns = Connection.nowNs();
    thread.join();
    try t.expectError(error.JacclCancelled, waited);
    try t.expect(woke_ns - later.cancelled_at_ns < 100 * std.time.ns_per_ms);
}

test "jaccl: only a refused release counts as a teardown failure" {
    const before = sut.release_failures.load(.monotonic);
    noteRelease(0);
    try std.testing.expectEqual(before, sut.release_failures.load(.monotonic));
    noteRelease(-1);
    try std.testing.expectEqual(before + 1, sut.release_failures.load(.monotonic));
}

test "jaccl: repeated connection setup and teardown releases every queue, region and descriptor" {
    var count: c_int = 0;
    const list = c.ibv_shim_get_device_list(&count) orelse return error.SkipZigTest;
    defer c.ibv_shim_free_device_list(list);
    if (count < 1) return error.SkipZigTest;
    const name = std.mem.span(c.ibv_shim_get_device_name(list[0] orelse return error.SkipZigTest) orelse return error.SkipZigTest);

    const refused = sut.release_failures.load(.monotonic);
    var first = try Connection.openReady(name);
    first.deinit();
    const fds = testOpenFds();
    for (0..3) |_| {
        var cn = try Connection.openReady(name);
        cn.deinit();
    }
    try std.testing.expectEqual(fds, testOpenFds());
    try std.testing.expectEqual(refused, sut.release_failures.load(.monotonic));
}

/// A loopback port another socket already listens on, so a leader's bind to it fails.
const TestTakenPort = struct {
    sock: c_int,
    addr: []u8,

    fn open(allocator: std.mem.Allocator) !TestTakenPort {
        const addr = try testLoopbackAddr(allocator);
        errdefer allocator.free(addr);
        const hp = try parseHostPort(allocator, addr);
        defer allocator.free(hp.ip_z);
        const sock = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
        if (sock < 0) return error.JacclTcpError;
        errdefer _ = c.close(sock);
        var sa: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
        sa.sin_len = @sizeOf(c.struct_sockaddr_in);
        sa.sin_family = c.AF_INET;
        sa.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
        sa.sin_port = std.mem.nativeToBig(u16, hp.port);
        if (c.bind(sock, @ptrCast(&sa), @sizeOf(c.struct_sockaddr_in)) != 0) return error.JacclTcpBindFailed;
        if (c.listen(sock, 1) != 0) return error.JacclTcpListenFailed;
        return .{ .sock = sock, .addr = addr };
    }

    fn close(self: TestTakenPort, allocator: std.mem.Allocator) void {
        _ = c.close(self.sock);
        allocator.free(self.addr);
    }
};

const TestListenCount = struct {
    n: std.atomic.Value(u32) = .init(0),

    fn ready(ctx: *anyopaque) void {
        const self: *TestListenCount = @ptrCast(@alignCast(ctx));
        _ = self.n.fetchAdd(1, .acq_rel);
    }

    fn hook(self: *TestListenCount) Listening {
        return .{ .ctx = self, .ready = ready };
    }
};

fn testIsNonBlocking(sock: c_int) bool {
    const nonblock: c_int = @bitCast(std.c.O{ .NONBLOCK = true });
    return std.c.fcntl(sock, std.c.F.GETFL) & nonblock != 0;
}

/// A rank that connects its side channel and then neither reads nor writes until released.
const TestSilentRank = struct {
    rank: usize,
    addr: []const u8,
    up: std.atomic.Value(bool) = .init(false),
    nonblocking: bool = false,
    release: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,

    fn run(self: *TestSilentRank) void {
        var sc = TcpSideChannel.init(std.heap.c_allocator, self.rank, 2, self.addr, 10_000) catch |e| {
            self.err = e;
            return;
        };
        defer sc.deinit();
        self.nonblocking = testIsNonBlocking(sc.sockets[0]);
        self.up.store(true, .release);
        while (!self.release.load(.acquire)) sleepMs(1);
    }
};

test "jaccl: side-channel sockets never block, and a peer that stopped reading ends an exchange at the deadline" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    var leader: TestSilentRank = .{ .rank = 0, .addr = addr };
    const thread = try std.Thread.spawn(.{}, TestSilentRank.run, .{&leader});
    defer thread.join();
    defer leader.release.store(true, .release);

    var sc1 = try TcpSideChannel.init(a, 1, 2, addr, 10_000);
    defer sc1.deinit();
    try t.expect(testIsNonBlocking(sc1.sockets[0]));
    for (0..5000) |_| {
        if (leader.up.load(.acquire)) break;
        sleepMs(1);
    }
    try t.expect(leader.up.load(.acquire));
    try t.expect(leader.nonblocking);

    // More than the socket buffers hold: a blocking send would wait on the silent peer forever.
    const big = try a.alloc(u8, 8 << 20);
    defer a.free(big);
    @memset(big, 0x5a);
    const all = try a.alloc(u8, 2 * big.len);
    defer a.free(all);
    sc1.form_deadline_ms = monotonicMs() + 200;
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, sc1.allGather(big, all));
    try t.expect(monotonicMs() - t0 < 3_000);
    try t.expect(leader.err == null);
}

test "jaccl: a connect still pending ends at the deadline or on cancel, and completes once the peer is there" {
    const t = std.testing;
    // A stream socket whose send buffer is full is not writable, which is how a pending connect looks to poll.
    var pair: [2]c_int = undefined;
    try t.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &pair));
    defer _ = c.close(pair[0]);
    defer _ = c.close(pair[1]);
    try setNonBlocking(pair[0]);
    var chunk: [4096]u8 = @splat(0);
    while (c.send(pair[0], &chunk, chunk.len, 0) > 0) {}

    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, finishConnect(pair[0], t0 + 60, null));
    const took_ms = monotonicMs() - t0;
    try t.expect(took_ms >= 50 and took_ms < 1500);

    var failure: FailureState = .{};
    var later: TestCancelLater = .{ .failure = &failure, .after_ms = 15 };
    const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
    const t1 = monotonicMs();
    const cancelled = finishConnect(pair[0], t1 + 20_000, &failure.cancelled);
    thread.join();
    try t.expectError(error.JacclCancelled, cancelled);
    try t.expect(monotonicMs() - t1 < 1500);

    try setNonBlocking(pair[1]);
    while (c.recv(pair[1], &chunk, chunk.len, 0) > 0) {}
    try finishConnect(pair[0], monotonicMs() + 5_000, null);
}

test "jaccl: rank 0 reports its listener before any follower connects, and a failed bind reports none" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);

    const Leader = struct {
        addr: []const u8,
        listening: std.atomic.Value(u32) = .init(0),
        err: ?anyerror = null,
        done: std.atomic.Value(bool) = .init(false),

        pub fn ready(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.listening.fetchAdd(1, .acq_rel);
        }

        pub fn form(self: *@This(), allocator: std.mem.Allocator, timeout_ms: i64) !void {
            var sc = try TcpSideChannel.initWithOptions(allocator, 0, 2, self.addr, timeout_ms, .{ .listening = .{ .ctx = self, .ready = ready } });
            sc.deinit();
        }

        pub fn run(self: *@This()) void {
            self.form(std.heap.c_allocator, 10_000) catch |e| {
                self.err = e;
            };
            self.done.store(true, .release);
        }
    };
    var leader: Leader = .{ .addr = addr };
    {
        const thread = try std.Thread.spawn(.{}, Leader.run, .{&leader});
        defer thread.join();
        for (0..5000) |_| {
            if (leader.listening.load(.acquire) != 0 or leader.done.load(.acquire)) break;
            sleepMs(1);
        }
        // The leader ended before it listened: its own error is the finding, not a follower's timeout.
        if (leader.done.load(.acquire)) return leader.err orelse error.TestUnexpectedResult;
        // A follower that starts only now connects on its first try: a refused try would cost the 5 s retry wait.
        const t0 = monotonicMs();
        var sc1 = try TcpSideChannel.initWithOptions(a, 1, 2, addr, 10_000, .{ .initial_wait_ms = 5_000, .max_wait_ms = 5_000 });
        sc1.deinit();
        try t.expect(monotonicMs() - t0 < 2_000);
    }
    try t.expect(leader.err == null);
    try t.expectEqual(@as(u32, 1), leader.listening.load(.acquire));

    // Another process holds the port: the bind fails and the leader never claims to listen.
    const taken = try TestTakenPort.open(a);
    defer taken.close(a);
    var blocked: Leader = .{ .addr = taken.addr };
    try t.expectError(error.JacclTcpBindFailed, blocked.form(a, 200));
    try t.expectEqual(@as(u32, 0), blocked.listening.load(.acquire));

    // A group formation hands the same report through, once, even when no follower ever arrives.
    var alone: Leader = .{ .addr = addr };
    const listening: Listening = .{ .ctx = &alone, .ready = Leader.ready };
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
    try t.expectEqual(@as(u32, 1), alone.listening.load(.acquire));
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 1, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
    try t.expectEqual(@as(u32, 1), alone.listening.load(.acquire));
}

test "jaccl: a leader cancelled or out of time before it listens opens no listener and reports none" {
    const t = std.testing;
    const a = t.allocator;
    const taken = try TestTakenPort.open(a);
    defer taken.close(a);
    var count: TestListenCount = .{};

    // This port refuses a bind, so an attempt that got as far as its listener would answer with the bind error.
    var cancelled: std.atomic.Value(bool) = .init(true);
    try t.expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .cancel = &cancelled, .listening = count.hook() }));
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .deadline_at_ms = monotonicMs(), .listening = count.hook() }));
    try t.expectError(error.JacclTcpBindFailed, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 200, .{ .listening = count.hook() }));
    try t.expectEqual(@as(u32, 0), count.n.load(.acquire));

    // The listener is open and the cancel or the deadline lands before the report: still no report.
    try t.expectError(error.JacclCancelled, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs() + 10_000));
    cancelled.store(false, .release);
    try t.expectError(error.JacclCoordinatorTimeout, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs()));
    try t.expectEqual(@as(u32, 0), count.n.load(.acquire));
    try reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs() + 10_000);
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));
}

test "jaccl: a formation given its end instant gets no new window after earlier work spent the budget" {
    const t = std.testing;
    const a = t.allocator;
    const addr = try testLoopbackAddr(a);
    defer a.free(addr);
    const fds = testOpenFds();

    // 400 of 600 ms went before the formation began: it gets the 200 ms left, not its default window.
    var count: TestListenCount = .{};
    const end_ms = monotonicMs() + 600;
    sleepMs(400);
    const t0 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = end_ms, .listening = count.hook() }));
    try t.expect(monotonicMs() - t0 < 900);
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));

    // Nothing left at entry: either rank ends at once, and the leader never claims to listen.
    for ([_]u32{ 0, 1 }) |rank| {
        const t1 = monotonicMs();
        try t.expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = t1, .listening = count.hook() }));
        try t.expect(monotonicMs() - t1 < 900);
    }
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));
    try t.expectEqual(fds, testOpenFds());

    // The side channel takes the instant as given: its longer per-call timeout does not extend it.
    const t2 = monotonicMs();
    try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, addr, 60_000, .{
        .initial_wait_ms = 1,
        .max_wait_ms = 2,
        .deadline_at_ms = t2 + 60,
    }));
    try t.expect(monotonicMs() - t2 < 1500);

    // A short budget still gets many connect tries.
    const brief = try Formation.begin(a, .{ .deadline_at_ms = monotonicMs() + 320 });
    defer brief.abandon(a);
    try t.expect(brief.connect.max_wait_ms <= 10);
}

test "jaccl: a formation that was cancelled or ran out is refused at its end" {
    const t = std.testing;
    var cancelled: std.atomic.Value(bool) = .init(false);
    var sc: TcpSideChannel = .{ .allocator = t.allocator, .rank = 0, .size = 2, .sockets = &.{}, .timeout_ms = 0, .cancel = &cancelled };

    sc.form_deadline_ms = monotonicMs() + 10_000;
    try sc.endFormation();
    try t.expectEqual(@as(i64, 0), sc.form_deadline_ms);
    // No window open: nothing to refuse.
    try sc.endFormation();

    sc.form_deadline_ms = monotonicMs();
    sleepMs(2);
    try t.expectError(error.JacclCoordinatorTimeout, sc.endFormation());

    sc.form_deadline_ms = monotonicMs() + 10_000;
    cancelled.store(true, .release);
    try t.expectError(error.JacclCancelled, sc.endFormation());
    try t.expect(sc.form_deadline_ms != 0);
}

test "jaccl: a buffer whose region the device will not release keeps its memory" {
    const t = std.testing;
    const pinned = sut.pinned_bytes.load(.monotonic);
    const refused = sut.release_failures.load(.monotonic);

    var clean = try SharedBuffer.init(4096);
    clean.deinit();
    try t.expectEqual(pinned, sut.pinned_bytes.load(.monotonic));

    var held = try SharedBuffer.init(8192);
    const pages = held.data;
    // The shim refuses a region it does not know, as the kernel does for one still in use.
    held.mrs[0] = .{ .pd = undefined, .mr = null, .lkey = 0 };
    held.mr_count = 1;
    held.deinit();
    try t.expectEqual(pinned + 8192, sut.pinned_bytes.load(.monotonic));
    try t.expectEqual(refused + 1, sut.release_failures.load(.monotonic));
    std.c.free(pages);
}

test "jaccl: wide multi-threaded bf16 and f32 reductions match scalar reference across odd and 41MB sizes" {
    try @import("jaccl_wide_test.zig").runWidePoolReductionParity();
}

test "jaccl: wide sliding-window TP2 and TP4 allSum enforce TB5 invariants and rank-ordered parity" {
    try @import("jaccl_wide_test.zig").runWideSlidingWindowTp2AndTp4();
}

test "jaccl: wide sumScatter and allGather match allSum bit for bit on TP2 and TP4" {
    try @import("jaccl_wide_test.zig").runWideSumScatterAllGatherParity();
}

test "jaccl: wide allGatherVar transfers asymmetric 0-byte and multi-MB ranks without padding waste" {
    try @import("jaccl_wide_test.zig").runWideAllGatherVarAsymmetric();
}

test "jaccl: wide buffer sizing, lazy init OOM rollback, and MR teardown leave zero leaks or release failures" {
    try @import("jaccl_wide_test.zig").runWideTeardownAndSizingInvariants();
}

test "jaccl: wide adversarial TB5 wire alignment, zero-chunk, and in-place aliasing" {
    try @import("jaccl_wide_test.zig").runWideAdversarialEdgeCases();
}

test "jaccl: vectorized f16, f32, u32, and u8 reductions are bit-exact across sizes, edge values, and exact aliasing" {
    const t = std.testing;
    const counts = [_]usize{ 0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 131 };
    const max_n: usize = 131;

    const Ref = struct {
        pub fn addF16(a: f16, b: f16) f16 {
            return @floatCast(@as(f32, a) + @as(f32, b));
        }

        pub fn sum4F16(a: f16, b: f16, c0: f16, d0: f16) f16 {
            const ab = addF16(a, b);
            const abc = addF16(ab, c0);
            return addF16(abc, d0);
        }

        pub fn f16FromBits(bits: u16) f16 {
            return @bitCast(bits);
        }

        pub fn f32FromBits(bits: u32) f32 {
            return @bitCast(bits);
        }
    };

    // 1. .f16: signed zero, subnormals, halfway ties, overflow to +-Inf, qNaN/sNaN, and rank-ordered intermediate rounding.
    {
        const edge_f16 = [_]u16{
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // min positive subnormal
            0x03ff, // max positive subnormal
            0x8001, // min negative subnormal
            0x83ff, // max negative subnormal
            0x3c00, // 1.0 (even LSB)
            0x3c01, // 1.0 + ulp (odd LSB)
            0x1400, // 2^-11 (half-ulp at 1.0)
            0xbc00, // -1.0
            0x7bff, // max finite f16 (65504.0)
            0xfbff, // min finite f16 (-65504.0)
            0x5640, // 100.0
            0x6800, // 2048.0 (ulp = 2.0)
            0x3800, // 0.5
            0x7c00, // +Inf
            0xfc00, // -Inf
            0x7e01, // +qNaN
            0xfe05, // -qNaN
            0x7c01, // +sNaN
            0xfc01, // -sNaN
        };
        // Off-by-1 base buffer exercises element-aligned (2-byte, non-16-byte) vector loads/stores.
        var p0_buf: [max_n + 2]f16 = undefined;
        var p1_buf: [max_n + 2]f16 = undefined;
        var p2_buf: [max_n + 2]f16 = undefined;
        var p3_buf: [max_n + 2]f16 = undefined;
        var dst_buf: [max_n + 2]f16 = undefined;
        var ref_buf: [max_n + 2]f16 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = Ref.f16FromBits(edge_f16[(i * 3 + 0) % edge_f16.len]);
                    p1[i] = Ref.f16FromBits(edge_f16[(i * 5 + 7) % edge_f16.len]);
                    p2[i] = Ref.f16FromBits(edge_f16[(i * 7 + 11) % edge_f16.len]);
                    p3[i] = Ref.f16FromBits(edge_f16[(i * 11 + 13) % edge_f16.len]);
                }

                // reduceAddSlice: disjoint + exact alias (dst == src)
                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p1[i]);
                reduceAddSlice(.f16, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p0[i]);
                reduceAddSlice(.f16, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceAddTwoSlice: disjoint + dst == a + dst == b
                for (0..n) |i| ref[i] = Ref.addF16(p0[i], p1[i]);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceSum4Slice: disjoint + dst == p0, p1, p2, p3
                for (0..n) |i| ref[i] = Ref.sum4F16(p0[i], p1[i], p2[i], p3[i]);
                reduceSum4Slice(.f16, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .f16,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }

        // Explicit intermediate f16 rounding & overflow parity on reduceSum4Slice (vector lanes 0..7 AND scalar tail 8..10):
        // Case A: 2048.0 + 0.5 + 0.5 + 0.5 -> sequential f16 stays 2048.0, whereas single-step f32 yields 2050.0.
        // Case B: 65504.0 + 100.0 + (-65504.0) + 0.0 -> sequential f16 overflows to +Inf, whereas single-step f32 yields 100.0.
        var r0: [11]f16 = undefined;
        var r1: [11]f16 = undefined;
        var r2: [11]f16 = undefined;
        var r3: [11]f16 = undefined;
        var out_r: [11]f16 = undefined;
        for (0..11) |i| {
            if (i % 2 == 0) {
                r0[i] = 2048.0;
                r1[i] = 0.5;
                r2[i] = 0.5;
                r3[i] = 0.5;
            } else {
                r0[i] = 65504.0;
                r1[i] = 100.0;
                r2[i] = -65504.0;
                r3[i] = 0.0;
            }
        }
        reduceSum4Slice(.f16, std.mem.sliceAsBytes(&r0), std.mem.sliceAsBytes(&r1), std.mem.sliceAsBytes(&r2), std.mem.sliceAsBytes(&r3), std.mem.sliceAsBytes(&out_r));
        for (0..11) |i| {
            const want_bits: u16 = if (i % 2 == 0) @bitCast(@as(f16, 2048.0)) else 0x7c00;
            try t.expectEqual(want_bits, @as(u16, @bitCast(out_r[i])));
        }
    }

    // 2. .f32: signed zero, subnormals, overflow to +-Inf, qNaN/sNaN, and rank-order associativity.
    {
        const edge_f32 = [_]u32{
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x0000_0001, // min positive subnormal
            0x007f_ffff, // max positive subnormal
            0x8000_0001, // min negative subnormal
            0x3f80_0000, // 1.0
            0xbf80_0000, // -1.0
            0x4b80_0000, // 16777216.0 (2^24, ulp = 2.0)
            0x7f7f_ffff, // max finite f32
            0xff7f_ffff, // min finite f32
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x7fc0_0001, // +qNaN
            0xffc0_0005, // -qNaN
            0x7f80_0001, // +sNaN
            0xff80_0001, // -sNaN
        };
        var p0_buf: [max_n + 2]f32 = undefined;
        var p1_buf: [max_n + 2]f32 = undefined;
        var p2_buf: [max_n + 2]f32 = undefined;
        var p3_buf: [max_n + 2]f32 = undefined;
        var dst_buf: [max_n + 2]f32 = undefined;
        var ref_buf: [max_n + 2]f32 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = Ref.f32FromBits(edge_f32[(i * 3 + 0) % edge_f32.len]);
                    p1[i] = Ref.f32FromBits(edge_f32[(i * 5 + 3) % edge_f32.len]);
                    p2[i] = Ref.f32FromBits(edge_f32[(i * 7 + 5) % edge_f32.len]);
                    p3[i] = Ref.f32FromBits(edge_f32[(i * 11 + 9) % edge_f32.len]);
                }

                // reduceAddSlice: disjoint + exact alias
                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] + p1[i];
                reduceAddSlice(.f32, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] + p0[i];
                reduceAddSlice(.f32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceAddTwoSlice: disjoint + dst == a + dst == b
                for (0..n) |i| ref[i] = p0[i] + p1[i];
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                // reduceSum4Slice: disjoint + dst == p0, p1, p2, p3
                for (0..n) |i| ref[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
                reduceSum4Slice(.f32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .f32,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }

        // Verify left-to-right rank-ordered associativity: (((2^24 + 1) + 1) + 1) == 2^24 (not 2^24 + 2).
        var r0: [11]f32 = @splat(16_777_216.0);
        var r1: [11]f32 = @splat(1.0);
        var r2: [11]f32 = @splat(1.0);
        var r3: [11]f32 = @splat(1.0);
        var out_r: [11]f32 = undefined;
        reduceSum4Slice(.f32, std.mem.sliceAsBytes(&r0), std.mem.sliceAsBytes(&r1), std.mem.sliceAsBytes(&r2), std.mem.sliceAsBytes(&r3), std.mem.sliceAsBytes(&out_r));
        for (out_r) |v| try t.expectEqual(@as(u32, @bitCast(@as(f32, 16_777_216.0))), @as(u32, @bitCast(v)));
    }

    // 3. .u32: wrapping overflow across sizes, alignments, and exact aliasing.
    {
        const edge_u32 = [_]u32{
            0, 1, 7, 0x7fff_ffff, 0x8000_0000, 0xdead_beef, 0xffff_fffe, 0xffff_ffff,
        };
        var p0_buf: [max_n + 2]u32 = undefined;
        var p1_buf: [max_n + 2]u32 = undefined;
        var p2_buf: [max_n + 2]u32 = undefined;
        var p3_buf: [max_n + 2]u32 = undefined;
        var dst_buf: [max_n + 2]u32 = undefined;
        var ref_buf: [max_n + 2]u32 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];

                for (0..n) |i| {
                    p0[i] = edge_u32[(i * 3 + 0) % edge_u32.len] +% @as(u32, @intCast(i));
                    p1[i] = edge_u32[(i * 5 + 1) % edge_u32.len] +% @as(u32, @intCast(i * 17));
                    p2[i] = edge_u32[(i * 7 + 2) % edge_u32.len] +% @as(u32, @intCast(i * 31));
                    p3[i] = edge_u32[(i * 11 + 3) % edge_u32.len] +% @as(u32, @intCast(i * 61));
                }

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddSlice(.u32, std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p0[i];
                reduceAddSlice(.u32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p0);
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(dst), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..n) |i| ref[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
                reduceSum4Slice(.u32, std.mem.sliceAsBytes(p0), std.mem.sliceAsBytes(p1), std.mem.sliceAsBytes(p2), std.mem.sliceAsBytes(p3), std.mem.sliceAsBytes(dst));
                try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .u32,
                        std.mem.sliceAsBytes(if (alias_idx == 0) dst else p0),
                        std.mem.sliceAsBytes(if (alias_idx == 1) dst else p1),
                        std.mem.sliceAsBytes(if (alias_idx == 2) dst else p2),
                        std.mem.sliceAsBytes(if (alias_idx == 3) dst else p3),
                        std.mem.sliceAsBytes(dst),
                    );
                    try t.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ref), std.mem.sliceAsBytes(dst)));
                }
            }
        }
    }

    // 4. .u8: wrapping overflow across sizes, odd byte offsets, trailing canary, and exact aliasing.
    {
        const edge_u8 = [_]u8{ 0, 1, 63, 127, 128, 200, 254, 255 };
        var p0_buf: [max_n + 3]u8 = undefined;
        var p1_buf: [max_n + 3]u8 = undefined;
        var p2_buf: [max_n + 3]u8 = undefined;
        var p3_buf: [max_n + 3]u8 = undefined;
        var dst_buf: [max_n + 3]u8 = undefined;
        var ref_buf: [max_n + 3]u8 = undefined;

        for (counts) |n| {
            for ([_]usize{ 0, 1 }) |off| {
                const p0 = p0_buf[off .. off + n];
                const p1 = p1_buf[off .. off + n];
                const p2 = p2_buf[off .. off + n];
                const p3 = p3_buf[off .. off + n];
                const dst = dst_buf[off .. off + n];
                const ref = ref_buf[off .. off + n];
                dst_buf[off + n] = 0x5a; // trailing canary must remain untouched

                for (0..n) |i| {
                    p0[i] = edge_u8[(i * 3 + 0) % edge_u8.len] +% @as(u8, @truncate(i));
                    p1[i] = edge_u8[(i * 5 + 1) % edge_u8.len] +% @as(u8, @truncate(i * 7));
                    p2[i] = edge_u8[(i * 7 + 2) % edge_u8.len] +% @as(u8, @truncate(i * 13));
                    p3[i] = edge_u8[(i * 11 + 3) % edge_u8.len] +% @as(u8, @truncate(i * 29));
                }

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddSlice(.u8, p1, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                @memcpy(dst, p0);
                for (0..n) |i| ref[i] = p0[i] +% p0[i];
                reduceAddSlice(.u8, dst, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                for (0..n) |i| ref[i] = p0[i] +% p1[i];
                reduceAddTwoSlice(.u8, p0, p1, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                @memcpy(dst, p0);
                reduceAddTwoSlice(.u8, dst, p1, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                @memcpy(dst, p1);
                reduceAddTwoSlice(.u8, p0, dst, dst);
                try t.expect(std.mem.eql(u8, ref, dst));

                for (0..n) |i| ref[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
                reduceSum4Slice(.u8, p0, p1, p2, p3, dst_buf[off .. off + n + 1]);
                try t.expect(std.mem.eql(u8, ref, dst));
                try t.expectEqual(@as(u8, 0x5a), dst_buf[off + n]);

                for (0..4) |alias_idx| {
                    const src_alias = switch (alias_idx) {
                        0 => p0,
                        1 => p1,
                        2 => p2,
                        else => p3,
                    };
                    @memcpy(dst, src_alias);
                    reduceSum4Slice(
                        .u8,
                        if (alias_idx == 0) dst else p0,
                        if (alias_idx == 1) dst else p1,
                        if (alias_idx == 2) dst else p2,
                        if (alias_idx == 3) dst else p3,
                        dst,
                    );
                    try t.expect(std.mem.eql(u8, ref, dst));
                }
            }
        }
    }
}

test "jaccl: WidePool isolates done_count on its own cache line" {
    const t = std.testing;
    const cl = std.atomic.cache_line;

    try t.expect(@alignOf(WidePool) >= cl);
    const done_line = @offsetOf(WidePool, "done_count") / cl;
    inline for (.{
        "mu",
        "cv_work",
        "gen",
        "stop",
        "task_fn",
        "task_ctx",
        "active_workers",
        "max_threads",
        "threads",
        "num_helpers",
        "started",
    }) |field_name| {
        try t.expect(done_line != @offsetOf(WidePool, field_name) / cl);
    }

    const pool = try WidePool.create(t.allocator, 4);
    defer pool.destroy(t.allocator);
    try t.expectEqual(@as(usize, 0), @intFromPtr(pool) % cl);
}

test "jaccl: Connection.applyWc rejects out-of-range SEND_WR buffer index and TcpSideChannel.initWithOptions honors non-positive deadline_at_ms" {
    const t = std.testing;
    var conn: Connection = .{ .pending_sends = 2 };
    var done: [PIPELINE]usize = @splat(0);
    // Out-of-bounds buffer index (>= PIPELINE) must return JacclUnexpectedSendWc instead of panicking or corrupting stack.
    for ([_]u64{ PIPELINE, 255 }) |bad_b| {
        const wc: c.ibv_shim_wc = .{
            .wr_id = (SEND_WR << 16) | (bad_b << 8),
            .status = 0,
            .opcode = 0,
            .byte_len = 64,
            .qp_num = 1,
        };
        try t.expectError(error.JacclUnexpectedSendWc, conn.applyWc(wc, &done));
    }
    try t.expectEqual(@as(usize, 2), conn.pending_sends);
    for (done) |d| try t.expectEqual(@as(usize, 0), d);

    // Explicit non-positive deadline_at_ms must expire immediately rather than disabling deadlines.
    const taken = try TestTakenPort.open(t.allocator);
    defer taken.close(t.allocator);
    for ([_]i64{ 0, -1, std.math.minInt(i64) }) |expired| {
        try t.expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(
            t.allocator,
            0,
            2,
            taken.addr,
            10_000,
            .{ .deadline_at_ms = expired },
        ));
    }
}

test "jaccl: RingGroup teardown drains sends and destroys QPs/CQs before deregistering send MRs" {
    const t = std.testing;
    const State = struct {
        queues_alive: usize = 0,
        drained: usize = 0,
        dereg_while_queue_alive: usize = 0,
        dereg_after_pd_freed: usize = 0,
        pds_freed: usize = 0,
        dereg_count: usize = 0,
    };
    const MockConn = struct {
        st: *State,
        queue_alive: bool = true,
        pd_alive: bool = true,
        pub fn drainPendingSends(self: *@This()) !void {
            if (!self.queue_alive) return error.QueueDestroyedEarly;
            self.st.drained += 1;
        }
        pub fn releaseQueue(self: *@This()) void {
            if (self.queue_alive) {
                self.queue_alive = false;
                self.st.queues_alive -= 1;
            }
        }
        pub fn deinit(self: *@This()) void {
            self.releaseQueue();
            if (self.pd_alive) {
                self.pd_alive = false;
                self.st.pds_freed += 1;
            }
        }
    };
    const MockBuf = struct {
        st: *State,
        pub fn deinit(self: *@This()) void {
            if (self.st.queues_alive > 0) self.st.dereg_while_queue_alive += 1;
            if (self.st.pds_freed > 0) self.st.dereg_after_pd_freed += 1;
            self.st.dereg_count += 1;
        }
    };

    // Normal teardown: drain -> releaseQueue -> send MR deinit -> conn PD deinit.
    {
        var st: State = .{ .queues_alive = 2 };
        var right = [_]MockConn{.{ .st = &st }};
        var left = [_]MockConn{.{ .st = &st }};
        var bufs = [_]MockBuf{ .{ .st = &st }, .{ .st = &st } };
        RingGroup.teardownRingResources(MockConn, MockBuf, &right, &left, &bufs, false);
        try t.expectEqual(@as(usize, 2), st.drained);
        try t.expectEqual(@as(usize, 0), st.queues_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_while_queue_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_after_pd_freed);
        try t.expectEqual(@as(usize, 2), st.dereg_count);
        try t.expectEqual(@as(usize, 2), st.pds_freed);
    }

    // Cancelled/failed teardown: skips drain, still destroys QPs/CQs before send MR deinit.
    {
        var st: State = .{ .queues_alive = 2 };
        var right = [_]MockConn{.{ .st = &st }};
        var left = [_]MockConn{.{ .st = &st }};
        var bufs = [_]MockBuf{ .{ .st = &st }, .{ .st = &st } };
        RingGroup.teardownRingResources(MockConn, MockBuf, &right, &left, &bufs, true);
        try t.expectEqual(@as(usize, 0), st.drained);
        try t.expectEqual(@as(usize, 0), st.queues_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_while_queue_alive);
        try t.expectEqual(@as(usize, 0), st.dereg_after_pd_freed);
        try t.expectEqual(@as(usize, 2), st.dereg_count);
        try t.expectEqual(@as(usize, 2), st.pds_freed);
    }
}
