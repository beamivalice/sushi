// Unit tests extracted from src/tp/jaccl.zig.
const std = @import("std");
const rpc = @import("rpc.zig");
const c = @import("ibv_shim");
const sut = @import("jaccl.zig");
const mesh_fixed = @import("jaccl/mesh_fixed.zig");
const expectError = @import("../test_expect.zig").expectError;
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
const FixedSendTracker = sut.FixedSendTracker;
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
const ReadySignal = sut.ReadySignal;
const RingGroup = sut.RingGroup;
const SEND_WR = sut.SEND_WR;
const SharedBuffer = sut.SharedBuffer;
const TcpSideChannel = sut.TcpSideChannel;
const WidePool = sut.WidePool;
const allFixedQueuesReady = sut.allFixedQueuesReady;
const bufferSizeFromMessage = sut.bufferSizeFromMessage;
const drainAllFixedSendsWith = sut.drainAllFixedSendsWith;
const drainFixedSlotWith = sut.drainFixedSlotWith;
const exchangeFour = sut.exchangeFour;
const finishConnect = sut.finishConnect;
const fitsFourExchange = sut.fitsFourExchange;
const fixedBucketIndex = sut.fixedBucketIndex;
const fixed_sum_bytes = sut.fixed_sum_bytes;
const gatherFixed = sut.gatherFixed;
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
const sumFixed = sut.sumFixed;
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
    try expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[\"rdma_en4\", \"rdma_en4\"], [\"rdma_en4\", null]]"));
    // Non-square
    try expectError(error.JacclInvalidDevicesJson, parseDevicesJson(a, "[[null, \"rdma_en4\"]]"));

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
    try expectError(error.JacclPeerFailed, cn.postReadyRecv());
    try std.testing.expectEqual(@as(usize, 0), cn.next_ready_offset);
    try expectError(error.JacclPeerFailed, cn.announceReady());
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
    try expectError(error.JacclUnexpectedSendWc, cn.applyWc(data_send_wc, &done));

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
    try expectError(error.JacclRecvQueueOverflow, cn.applyWc(.{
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
    // Verify in-place aliasing (`out == a`) across the 16-element NEON body + tail.
    var aliased: [n]u16 = lanes[0];
    c.ibv_shim_bf16_sum4(&aliased, &lanes[1], &lanes[2], &lanes[3], &aliased, n);
    for (want, aliased) |w, g| {
        if (w & 0x7fff > 0x7f80) try std.testing.expect(g & 0x7fff > 0x7f80) else try std.testing.expectEqual(w, g);
    }
    // Verify short-tail lengths (< 16 and boundary sizes) and unaligned +1 u16 offset across NEON + tail.
    for ([_]usize{ 0, 1, 3, 4, 7, 8, 15, 16, 17 }) |len| {
        for ([_]usize{ 0, 1 }) |off| {
            var sub_got: [32]u16 = @splat(0xbeef);
            var sub_want: [32]u16 = @splat(0xbeef);
            c.ibv_shim_bf16_sum4_sw(lanes[0][off..].ptr, lanes[1][off..].ptr, lanes[2][off..].ptr, lanes[3][off..].ptr, sub_want[off..].ptr, len);
            c.ibv_shim_bf16_sum4(lanes[0][off..].ptr, lanes[1][off..].ptr, lanes[2][off..].ptr, lanes[3][off..].ptr, sub_got[off..].ptr, len);
            for (0..off) |i| try std.testing.expectEqual(@as(u16, 0xbeef), sub_got[i]);
            for (sub_want[off .. off + len], sub_got[off .. off + len]) |w, g| {
                if (w & 0x7fff > 0x7f80) try std.testing.expect(g & 0x7fff > 0x7f80) else try std.testing.expectEqual(w, g);
            }
            try std.testing.expectEqual(@as(u16, 0xbeef), sub_got[off + len]);
        }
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
    if (group.backend.mesh.fixed_sum_buckets[0] == null) return error.JacclFixedSumUnavailable;

    // Hidden-row sums (5,120 / bucket 0) alternate with sub-bucket-0 (2), bucket 1 (15,360 / 30 KiB),
    // 2-RTT exchangeFour (40,960 / 80 KiB), reduce-scatter, and windowed paths; each rank in turn lags 2 ms.
    for ([_]usize{ 5120, 2, 15360, 5120, 40960, 5120, MESH_RS_MIN_BYTES / 2 + 1, 5120, PIPELINE * MAX_BUFFER_SIZE / 2 + 3, 5120 }, 0..) |count, round| {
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
            if (self.posted == 2 or bytes != fixed_sum_bytes) return error.InvalidReceive;
            self.rq[(self.rq_head + self.posted) % 2] = slot;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), tx: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != fixed_sum_bytes or self.pending_sends != 0) return error.InvalidSend;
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
    var rx: [4][2][fixed_sum_bytes]u8 align(16) = undefined;
    var buf: [fixed_sum_bytes]u8 align(16) = undefined;
    var tx = SharedBuffer{ .data = &buf, .num_bytes = buf.len };
    var peers: [4]Peer = undefined;
    var fixed_peers: [4]FixedPeer = undefined;
    for (&peers, &rx, 0..) |*peer, *buffers, rank| {
        peer.* = .{ .rank = rank, .recv_pool = .{
            .{ .data = &buffers[0], .num_bytes = buf.len }, .{ .data = &buffers[1], .num_bytes = buf.len },
        } };
        fixed_peers[rank] = FixedPeer.from(Peer, peer);
        if (rank != 0) try primeFixedReceives(fixed_peers[rank], fixed_sum_bytes);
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
        try std.testing.expect(!try allFixedQueuesReady(rpc.Channel.from(Votes, &peers), local_error, 4));
    }
    var all_ok = Votes{ .remote = @splat(1) };
    try std.testing.expect(try allFixedQueuesReady(rpc.Channel.from(Votes, &all_ok), null, 4));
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
        try expectError(error.JacclUnexpectedFixedSum, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expect(failure.failed.load(.acquire));
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 0), peer.pending_sends);
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
        // Subsequent calls fail immediately without overwriting tx or posting sends.
        @memset(&tx_mem, 0xaa);
        @memset(&row, f32ToBf16(2.0));
        try expectError(error.JacclPeerFailed, sumFourFixed(&fixed_peers, 0, &tx, std.mem.sliceAsBytes(&row), @ptrCast(&row)));
        try t.expectEqual(@as(u8, 0xaa), tx_mem[0]);
        for (peers, 0..) |peer, p| {
            if (p == 0) continue;
            try t.expectEqual(@as(usize, 1), peer.posts);
        }
    }
}

test "jaccl: fixedBucketIndex maps T=1 (<=16 KiB) and multi-row (<=60 KiB) BF16 payloads and rejects invalid sizes" {
    const t = std.testing;
    try t.expectEqual(@as(?usize, null), fixedBucketIndex(0));
    try t.expectEqual(@as(?usize, null), fixedBucketIndex(3));
    try t.expectEqual(@as(?usize, null), fixedBucketIndex(16385));
    try t.expectEqual(@as(?usize, 0), fixedBucketIndex(2));
    try t.expectEqual(@as(?usize, 0), fixedBucketIndex(7680)); // Mistral-5 Nano T=1 fused
    try t.expectEqual(@as(?usize, 0), fixedBucketIndex(10240)); // DS4.1 T=1
    try t.expectEqual(@as(?usize, 0), fixedBucketIndex(14336)); // Mistral-5 Flash T=1 fused
    try t.expectEqual(@as(?usize, 0), fixedBucketIndex(16384)); // Bucket 0 exact ceiling
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(16386));
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(20480));
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(30720));
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(40960));
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(51200));
    try t.expectEqual(@as(?usize, 1), fixedBucketIndex(61440));
    try t.expectEqual(@as(?usize, null), fixedBucketIndex(61442));
}

test "jaccl: sumFixed rotates 2 send slots without stalling on pending sends and handles sub-bucket padding" {
    const t = std.testing;
    const wire_bytes: usize = 128;
    const payload_elems: usize = 40; // 80 B < 128 B wire bucket
    const payload_bytes: usize = payload_elems * 2;

    const AsyncPeer = struct {
        rank: usize,
        recv_pool: [2]SharedBuffer,
        rq: [2]usize = .{ 0, 0 },
        rq_head: usize = 0,
        rq_tail: usize = 0,
        posted: usize = 0,
        cq: [2]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        deferred_send_slots: [4]usize = undefined,
        deferred_send_len: usize = 0,
        last_send_bytes: usize = 0,
        step: usize = 0,

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (bytes != wire_bytes or slot >= 2 or self.posted == 2) return error.BadRecvPost;
            self.rq[self.rq_tail % 2] = slot;
            self.rq_tail += 1;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, wr_id: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            self.last_send_bytes = bytes;
            const slot: usize = @intCast((wr_id >> 8) & 0xff);
            self.deferred_send_slots[self.deferred_send_len] = slot;
            self.deferred_send_len += 1;
            self.pending_sends += 1;
            // Peer's receive arrives immediately while local TX completion stays pending.
            if (self.posted == 0 or self.arrived_len == 2) return error.DroppedPacket;
            const rslot = self.rq[self.rq_head % 2];
            self.rq_head += 1;
            self.posted -= 1;
            @memset(std.mem.bytesAsSlice(u16, self.recv_pool[rslot].data[0..payload_bytes]), f32ToBf16(@floatFromInt(self.step + self.rank)));
            @memset(self.recv_pool[rslot].data[payload_bytes..wire_bytes], 0xff);
            self.cq[(self.cq_head + self.arrived_len) % 2] = .{ .slot = @intCast(rslot), .byte_len = @intCast(wire_bytes) };
            self.arrived_len += 1;
            self.step += 1;
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.deferred_send_len == 0) return 0;
            const n = self.deferred_send_len;
            for (self.deferred_send_slots[0..n]) |s| {
                if (send_buf_done) |done| done[s] += 1;
            }
            self.pending_sends -|= n;
            self.deferred_send_len = 0;
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            const item = self.cq[self.cq_head % 2];
            self.cq_head += 1;
            self.arrived_len -= 1;
            return item;
        }
    };

    var rx: [4][2][wire_bytes]u8 align(16) = undefined;
    var tx_mem: [PIPELINE][wire_bytes]u8 align(16) = @splat(@splat(0xcc));
    var txs: [PIPELINE]SharedBuffer = .{
        .{ .data = &tx_mem[0], .num_bytes = wire_bytes },
        .{ .data = &tx_mem[1], .num_bytes = wire_bytes },
    };
    var peers: [4]AsyncPeer = undefined;
    var fixed_peers: [4]FixedPeer = undefined;
    for (&peers, &rx, 0..) |*peer, *bufs, r| {
        peer.* = .{ .rank = r, .recv_pool = .{
            .{ .data = &bufs[0], .num_bytes = wire_bytes },
            .{ .data = &bufs[1], .num_bytes = wire_bytes },
        } };
        fixed_peers[r] = FixedPeer.from(AsyncPeer, peer);
        if (r != 0) try primeFixedReceives(fixed_peers[r], wire_bytes);
    }

    var tracker: FixedSendTracker = .{};
    var row: [payload_elems]u16 = undefined;
    var out: [payload_elems]u16 = undefined;

    // Step 0 uses slot 0 and returns with local sends still pending (overlapping next GPU op).
    @memset(&row, f32ToBf16(1.0));
    try sumFixed(&fixed_peers, 0, wire_bytes, &txs[0], 0, 1, &tracker, null, std.mem.sliceAsBytes(&row), @ptrCast(&out));
    try t.expectEqual(@as(usize, 3), tracker.pending[0]);
    try t.expectEqual(@as(?usize, 1), tracker.bucket[0]);
    for (peers, 0..) |peer, r| {
        if (r == 0) continue;
        try t.expectEqual(wire_bytes, peer.last_send_bytes);
        try t.expectEqual(@as(usize, 1), peer.pending_sends);
    }
    for (out) |v| try t.expectEqual(f32ToBf16(1.0 + 1.0 + 2.0 + 3.0), v);

    // Step 1 uses slot 1 while slot 0 is still in flight; reaping on bucket 2 must NOT touch bucket 1's slot 0.
    const done_wrong_bucket: [PIPELINE]usize = .{ 3, 0 };
    tracker.reap(2, done_wrong_bucket);
    try t.expectEqual(@as(usize, 3), tracker.pending[0]);
    try t.expectEqual(@as(?usize, 1), tracker.bucket[0]);

    @memset(&row, f32ToBf16(2.0));
    try sumFixed(&fixed_peers, 0, wire_bytes, &txs[1], 1, 1, &tracker, null, std.mem.sliceAsBytes(&row), @ptrCast(&out));
    try t.expectEqual(@as(usize, 3), tracker.pending[0]);
    try t.expectEqual(@as(usize, 3), tracker.pending[1]);
    for (out) |v| try t.expectEqual(f32ToBf16(2.0 + 2.0 + 3.0 + 4.0), v);

    // Drain completes both slots on bucket 1 cleanly.
    for (&peers, 0..) |*peer, r| {
        if (r == 0) continue;
        var done: [PIPELINE]usize = @splat(0);
        _ = try peer.pollEvents(&done);
        tracker.reap(1, done);
    }
    try t.expectEqual(@as(usize, 0), tracker.pending[0]);
    try t.expectEqual(@as(usize, 0), tracker.pending[1]);
    try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
    try t.expectEqual(@as(?usize, null), tracker.bucket[1]);
}

test "jaccl: sumFixed and gatherFixed fire ReadySignal before postRecvBytes and gather rank-ordered bytes" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const PeerSig = struct {
        peer_rank: u8,
        recv_pool: [2]SharedBuffer,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        posted: usize = 0,
        ready_ptr: *const std.atomic.Value(u32),
        saw_ready_before_repost: bool = false,
        pub fn postRecvBytes(self: *@This(), _: usize, bytes: usize) !void {
            if (bytes != wire_bytes) return error.BadRecvPost;
            if (self.ready_ptr.load(.acquire) != 0) self.saw_ready_before_repost = true;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            for (self.recv_pool[0].data[0..17], 0..) |*b, i| b.* = @truncate(self.peer_rank * 32 + i);
            self.arrived_len = 1;
            self.pending_sends = 1;
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends == 0) return 0;
            self.pending_sends = 0;
            if (send_buf_done) |d| d[0] += 1;
            return 1;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return .{ .slot = 0, .byte_len = wire_bytes };
        }
    };

    var rdma_val: std.atomic.Value(u32) = .init(0);
    var peers: [4]PeerSig = undefined;
    var rbufs: [4][2][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
    var fixed_peers: [4]FixedPeer = undefined;
    for (0..4) |r| {
        peers[r] = .{
            .peer_rank = @intCast(r),
            .recv_pool = .{
                .{ .data = &rbufs[r][0], .num_bytes = wire_bytes },
                .{ .data = &rbufs[r][1], .num_bytes = wire_bytes },
            },
            .ready_ptr = &rdma_val,
        };
        fixed_peers[r] = FixedPeer.from(PeerSig, &peers[r]);
    }
    var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
    var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = wire_bytes };

    // Odd 17-byte payload gathered across 4 ranks; ReadySignal fires BEFORE postRecvBytes.
    var input: [17]u8 = undefined;
    for (&input, 0..) |*b, i| b.* = @truncate(1 * 32 + i);
    var out: [4 * 17]u8 = @splat(0);
    var sig: ReadySignal = .{ .ptr = &rdma_val, .value = 7 };
    try gatherFixed(&fixed_peers, 1, wire_bytes, &tx, 0, 0, null, &sig, &input, &out);
    try t.expect(sig.signalled);
    try t.expectEqual(@as(u32, 7), rdma_val.load(.acquire));
    for (0..4) |r| {
        if (r != 1) {
            try t.expectEqual(@as(usize, 1), peers[r].posted);
            try t.expect(peers[r].saw_ready_before_repost);
        }
        for (0..17) |i| try t.expectEqual(@as(u8, @truncate(r * 32 + i)), out[r * 17 + i]);
    }

    // sumFixed also fires ReadySignal before postRecvBytes.
    rdma_val.store(0, .release);
    for (0..4) |r| peers[r].saw_ready_before_repost = false;
    var bf_in: [8]u16 = @splat(f32ToBf16(1.0));
    var bf_out: [8]u16 = @splat(0);
    var sig2: ReadySignal = .{ .ptr = &rdma_val, .value = 9 };
    try sumFixed(&fixed_peers, 1, wire_bytes, &tx, 0, 0, null, &sig2, std.mem.sliceAsBytes(&bf_in), @ptrCast(&bf_out));
    try t.expect(sig2.signalled);
    try t.expectEqual(@as(u32, 9), rdma_val.load(.acquire));
    for (0..4) |r| if (r != 1) try t.expect(peers[r].saw_ready_before_repost);
}

test "jaccl: sumFixed supports 2-rank TP2 reduction in exact rank order" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const payload_elems: usize = 16;
    const payload_bytes: usize = payload_elems * 2;
    const Peer2 = struct {
        peer_val: u16,
        recv_pool: [2]SharedBuffer,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        posted: usize = 0,
        pub fn postRecvBytes(self: *@This(), _: usize, bytes: usize) !void {
            if (bytes != wire_bytes) return error.BadRecvPost;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            @memset(std.mem.bytesAsSlice(u16, self.recv_pool[0].data[0..payload_bytes]), self.peer_val);
            self.arrived_len = 1;
            self.pending_sends = 1;
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends == 0) return 0;
            self.pending_sends = 0;
            if (send_buf_done) |d| d[0] += 1;
            return 1;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return .{ .slot = 0, .byte_len = wire_bytes };
        }
    };

    // Verify rank 0 and rank 1 produce bit-identical results for asymmetric BF16 values.
    const val0 = f32ToBf16(1.5);
    const val1 = f32ToBf16(-0.25);
    var out0: [payload_elems]u16 = undefined;
    var out1: [payload_elems]u16 = undefined;
    for ([_]usize{ 0, 1 }) |my_rank| {
        var rx: [2][2][wire_bytes]u8 align(16) = undefined;
        var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
        var tx = SharedBuffer{ .data = &tx_mem, .num_bytes = wire_bytes };
        var p: [2]Peer2 = .{
            .{ .peer_val = val0, .recv_pool = .{ .{ .data = &rx[0][0], .num_bytes = wire_bytes }, .{ .data = &rx[0][1], .num_bytes = wire_bytes } } },
            .{ .peer_val = val1, .recv_pool = .{ .{ .data = &rx[1][0], .num_bytes = wire_bytes }, .{ .data = &rx[1][1], .num_bytes = wire_bytes } } },
        };
        var fp: [2]FixedPeer = .{ FixedPeer.from(Peer2, &p[0]), FixedPeer.from(Peer2, &p[1]) };
        var input: [payload_elems]u16 = @splat(if (my_rank == 0) val0 else val1);
        const dst = if (my_rank == 0) &out0 else &out1;
        try sumFixed(&fp, my_rank, wire_bytes, &tx, 0, 0, null, null, std.mem.sliceAsBytes(&input), @ptrCast(dst));
    }
    try t.expectEqualSlices(u16, &out0, &out1);
    for (out0) |v| try t.expectEqual(f32ToBf16(1.25), v);
}

test "jaccl: gatherFixed supports TP2 and in-place input/output aliasing" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const payload_bytes: usize = 19;
    const PeerG = struct {
        peer_rank: u8,
        recv_pool: [2]SharedBuffer,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        posted: usize = 0,
        pub fn postRecvBytes(self: *@This(), _: usize, bytes: usize) !void {
            if (bytes != wire_bytes) return error.BadRecvPost;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            for (self.recv_pool[0].data[0..payload_bytes], 0..) |*b, i| b.* = @truncate(self.peer_rank * 40 + i + 1);
            self.arrived_len = 1;
            self.pending_sends = 1;
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends == 0) return 0;
            self.pending_sends = 0;
            if (send_buf_done) |d| d[0] += 1;
            return 1;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return .{ .slot = 0, .byte_len = wire_bytes };
        }
    };

    // TP2 gather for both ranks, including in-place aliasing (`in_ptr == out_ptr` and `in_ptr == out_ptr + rank * len`).
    for ([_]usize{ 0, 1 }) |my_rank| {
        for ([_]usize{ 0, my_rank * payload_bytes }) |alias_off| {
            var rx: [2][2][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
            var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
            var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = wire_bytes };
            var peers: [2]PeerG = .{
                .{ .peer_rank = 0, .recv_pool = .{ .{ .data = &rx[0][0], .num_bytes = wire_bytes }, .{ .data = &rx[0][1], .num_bytes = wire_bytes } } },
                .{ .peer_rank = 1, .recv_pool = .{ .{ .data = &rx[1][0], .num_bytes = wire_bytes }, .{ .data = &rx[1][1], .num_bytes = wire_bytes } } },
            };
            var fp: [2]FixedPeer = .{ FixedPeer.from(PeerG, &peers[0]), FixedPeer.from(PeerG, &peers[1]) };
            var buf: [2 * payload_bytes]u8 = @splat(0xaa);
            for (buf[alias_off..][0..payload_bytes], 0..) |*b, i| b.* = @truncate(my_rank * 40 + i + 1);
            try gatherFixed(&fp, my_rank, wire_bytes, &tx, 0, 0, null, null, buf[alias_off..][0..payload_bytes], &buf);
            for (0..2) |r| {
                for (0..payload_bytes) |i| {
                    try t.expectEqual(@as(u8, @truncate(r * 40 + i + 1)), buf[r * payload_bytes + i]);
                }
            }
            try t.expectEqual(@as(usize, 1), peers[1 - my_rank].posted);
        }
    }
}

test "jaccl: sumFixed and gatherFixed errdefer drains prior slot, clears bucket, and latches failure" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const payload_bytes: usize = 16;

    const FaultPeer = struct {
        recv_pool: [2]SharedBuffer,
        failure: *FailureState,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        send_posts: usize = 0,
        poll_calls: usize = 0,
        fail_send: bool = false,
        fail_recv: bool = false,
        bad_arrived: ?ArrivedRecv = null,
        saw_unlatched_during_drain: bool = false,

        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, _: usize, _: u64) !void {
            if (self.fail_send) return error.JacclSendTooLarge;
            self.send_posts += 1;
            self.pending_sends += 1;
            self.arrived_len = 1;
        }
        pub fn postRecvBytes(self: *@This(), _: usize, _: usize) !void {
            if (self.fail_recv) return error.JacclPostRecvFailed;
        }
        pub fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.failure.isFailed()) return error.JacclPeerFailed;
            if (self.pending_sends == 0) return 0;
            self.saw_unlatched_during_drain = true;
            self.poll_calls += 1;
            const n = self.pending_sends;
            self.pending_sends = 0;
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return self.bad_arrived orelse .{ .slot = 0, .byte_len = wire_bytes };
        }
    };

    inline for (.{ false, true }) |is_gather| {
        // Case 1: First peer's postSendBytes fails (`posted_count == 0`) while the other TX slot
        // still has pending sends on the same bucket. errdefer must drain those sends BEFORE
        // latching failure, clear the bucket, and latch failure so the bucket cannot be reused.
        {
            var rx: [4][2][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
            var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
            var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = wire_bytes };
            var failure: FailureState = .{};
            var peers: [4]FaultPeer = undefined;
            var fp: [4]FixedPeer = undefined;
            for (&peers, &rx, 0..) |*peer, *bufs, p| {
                peer.* = .{
                    .failure = &failure,
                    .pending_sends = if (p != 0) 1 else 0, // slot 0 still in flight on bucket 1
                    .fail_send = (p == 1),
                    .recv_pool = .{
                        .{ .data = &bufs[0], .num_bytes = wire_bytes },
                        .{ .data = &bufs[1], .num_bytes = wire_bytes },
                    },
                };
                fp[p] = FixedPeer.from(FaultPeer, peer);
            }
            var tracker: FixedSendTracker = .{
                .slot = 1,
                .pending = .{ 3, 0 },
                .bucket = .{ 1, null },
            };
            var input: [payload_bytes]u8 align(16) = @splat(0);
            var out: [4 * payload_bytes]u8 align(16) = @splat(0);
            const res = if (is_gather)
                gatherFixed(&fp, 0, wire_bytes, &tx, 1, 1, &tracker, null, &input, &out)
            else
                sumFixed(&fp, 0, wire_bytes, &tx, 1, 1, &tracker, null, &input, &out);
            try expectError(error.JacclSendTooLarge, res);
            try t.expect(failure.isFailed());
            try t.expectEqual(@as(usize, 0), tracker.pending[0]);
            try t.expectEqual(@as(usize, 0), tracker.pending[1]);
            try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
            try t.expectEqual(@as(?usize, null), tracker.bucket[1]);
            for (peers, 0..) |peer, p| {
                if (p == 0) continue;
                try t.expectEqual(@as(usize, 0), peer.pending_sends);
                try t.expectEqual(@as(usize, 1), peer.poll_calls);
                try t.expect(peer.saw_unlatched_during_drain);
                try t.expectEqual(@as(usize, 0), peer.send_posts);
            }
            // Subsequent call fails fast with JacclPeerFailed.
            const res2 = if (is_gather)
                gatherFixed(&fp, 0, wire_bytes, &tx, 0, 1, &tracker, null, &input, &out)
            else
                sumFixed(&fp, 0, wire_bytes, &tx, 0, 1, &tracker, null, &input, &out);
            try expectError(error.JacclPeerFailed, res2);
        }

        // Case 2: JacclUnexpectedFixedSum with tracker != null drains once (not twice), clears bucket, latches failure.
        {
            var rx: [4][2][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
            var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
            var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = wire_bytes };
            var failure: FailureState = .{};
            var peers: [4]FaultPeer = undefined;
            var fp: [4]FixedPeer = undefined;
            for (&peers, &rx, 0..) |*peer, *bufs, p| {
                peer.* = .{
                    .failure = &failure,
                    .bad_arrived = if (p == 1) .{ .slot = 0, .byte_len = wire_bytes - 4 } else null,
                    .recv_pool = .{
                        .{ .data = &bufs[0], .num_bytes = wire_bytes },
                        .{ .data = &bufs[1], .num_bytes = wire_bytes },
                    },
                };
                fp[p] = FixedPeer.from(FaultPeer, peer);
            }
            var tracker: FixedSendTracker = .{};
            var input: [payload_bytes]u8 align(16) = @splat(0);
            var out: [4 * payload_bytes]u8 align(16) = @splat(0);
            const res = if (is_gather)
                gatherFixed(&fp, 0, wire_bytes, &tx, 0, 0, &tracker, null, &input, &out)
            else
                sumFixed(&fp, 0, wire_bytes, &tx, 0, 0, &tracker, null, &input, &out);
            try expectError(error.JacclUnexpectedFixedSum, res);
            try t.expect(failure.isFailed());
            try t.expectEqual(@as(usize, 0), tracker.pending[0]);
            try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
            for (peers, 0..) |peer, p| {
                if (p == 0) continue;
                try t.expectEqual(@as(usize, 0), peer.pending_sends);
                try t.expectEqual(@as(usize, 1), peer.poll_calls);
                try t.expect(peer.saw_unlatched_during_drain);
            }
        }

        // Case 3: postRecvBytes fails AFTER ready.fire() with tracker != null:
        // early signal stays fired, in-flight sends drain, bucket clears, and failure latches.
        {
            var rx: [4][2][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
            var tx_mem: [wire_bytes]u8 align(16) = @splat(0);
            var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = wire_bytes };
            var failure: FailureState = .{};
            var peers: [4]FaultPeer = undefined;
            var fp: [4]FixedPeer = undefined;
            for (&peers, &rx, 0..) |*peer, *bufs, p| {
                peer.* = .{
                    .failure = &failure,
                    .fail_recv = (p == 2),
                    .recv_pool = .{
                        .{ .data = &bufs[0], .num_bytes = wire_bytes },
                        .{ .data = &bufs[1], .num_bytes = wire_bytes },
                    },
                };
                fp[p] = FixedPeer.from(FaultPeer, peer);
            }
            var tracker: FixedSendTracker = .{};
            var rdma_val: std.atomic.Value(u32) = .init(0);
            var sig: ReadySignal = .{ .ptr = &rdma_val, .value = 42 };
            var input: [payload_bytes]u8 align(16) = @splat(0);
            var out: [4 * payload_bytes]u8 align(16) = @splat(0);
            const res = if (is_gather)
                gatherFixed(&fp, 0, wire_bytes, &tx, 0, 0, &tracker, &sig, &input, &out)
            else
                sumFixed(&fp, 0, wire_bytes, &tx, 0, 0, &tracker, &sig, &input, &out);
            try expectError(error.JacclPostRecvFailed, res);
            try t.expect(sig.signalled);
            try t.expectEqual(@as(u32, 42), rdma_val.load(.acquire));
            try t.expect(failure.isFailed());
            try t.expectEqual(@as(usize, 0), tracker.pending[0]);
            try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
            for (peers, 0..) |peer, p| {
                if (p == 0) continue;
                try t.expectEqual(@as(usize, 0), peer.pending_sends);
                try t.expect(peer.saw_unlatched_during_drain);
            }
        }
    }
}

test "jaccl: cross-bucket TX rotation with drainFixedSlotWith and drainAllFixedSendsWith" {
    const t = std.testing;
    const BucketPeer = struct {
        wire_bytes: usize,
        recv_pool: [2]SharedBuffer,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        deferred_slots: [4]usize = undefined,
        deferred_len: usize = 0,
        resets: usize = 0,

        pub fn resetStall(self: *@This()) void {
            self.resets += 1;
        }
        pub fn postRecvBytes(_: *@This(), _: usize, _: usize) !void {}
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, wr_id: u64) !void {
            if (bytes != self.wire_bytes) return error.BadSendSize;
            const slot: usize = @intCast((wr_id >> 8) & 0xff);
            self.deferred_slots[self.deferred_len] = slot;
            self.deferred_len += 1;
            self.pending_sends += 1;
            self.arrived_len = 1;
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.deferred_len == 0) return 0;
            const n = self.deferred_len;
            for (self.deferred_slots[0..n]) |s| {
                if (send_buf_done) |d| d[s] += 1;
            }
            self.pending_sends -|= n;
            self.deferred_len = 0;
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.arrived_len = 0;
            return .{ .slot = 0, .byte_len = @intCast(self.wire_bytes) };
        }
    };

    const w0: usize = 64;
    const w1: usize = 128;
    var rx0: [4][2][w0]u8 align(16) = @splat(@splat(@splat(0)));
    var rx1: [4][2][w1]u8 align(16) = @splat(@splat(@splat(0)));
    var tx_mem: [PIPELINE][w1]u8 align(16) = @splat(@splat(0));
    var txs: [PIPELINE]SharedBuffer = .{
        .{ .data = &tx_mem[0], .num_bytes = w1 },
        .{ .data = &tx_mem[1], .num_bytes = w1 },
    };
    var peers0: [4]BucketPeer = undefined;
    var peers1: [4]BucketPeer = undefined;
    var fp0: [4]FixedPeer = undefined;
    var fp1: [4]FixedPeer = undefined;
    for (0..4) |r| {
        peers0[r] = .{ .wire_bytes = w0, .recv_pool = .{ .{ .data = &rx0[r][0], .num_bytes = w0 }, .{ .data = &rx0[r][1], .num_bytes = w0 } } };
        peers1[r] = .{ .wire_bytes = w1, .recv_pool = .{ .{ .data = &rx1[r][0], .num_bytes = w1 }, .{ .data = &rx1[r][1], .num_bytes = w1 } } };
        fp0[r] = FixedPeer.from(BucketPeer, &peers0[r]);
        fp1[r] = FixedPeer.from(BucketPeer, &peers1[r]);
    }
    const buckets: [2]?[]const FixedPeer = .{ &fp0, &fp1 };

    var tracker: FixedSendTracker = .{};
    var in_b0: [16]u16 = @splat(f32ToBf16(1.0));
    var in_b1: [40]u16 = @splat(f32ToBf16(2.0));
    var out_buf: [40]u16 = @splat(0);

    // Slot 0 on bucket 0, slot 1 on bucket 1 — both stay pending concurrently.
    try sumFixed(&fp0, 0, w0, &txs[0], 0, 0, &tracker, null, std.mem.sliceAsBytes(&in_b0), @ptrCast(&out_buf));
    try sumFixed(&fp1, 0, w1, &txs[1], 1, 1, &tracker, null, std.mem.sliceAsBytes(&in_b1), @ptrCast(&out_buf));
    try t.expectEqual(@as(usize, 3), tracker.pending[0]);
    try t.expectEqual(@as(?usize, 0), tracker.bucket[0]);
    try t.expectEqual(@as(usize, 3), tracker.pending[1]);
    try t.expectEqual(@as(?usize, 1), tracker.bucket[1]);

    // Draining slot 0 drains ONLY bucket 0 and leaves slot 1 on bucket 1 pending.
    try drainFixedSlotWith(&tracker, &buckets, 0, 0);
    try t.expectEqual(@as(usize, 0), tracker.pending[0]);
    try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
    try t.expectEqual(@as(usize, 3), tracker.pending[1]);
    try t.expectEqual(@as(?usize, 1), tracker.bucket[1]);
    for (1..4) |p| {
        try t.expectEqual(@as(usize, 0), peers0[p].pending_sends);
        try t.expectEqual(@as(usize, 1), peers0[p].resets);
        try t.expectEqual(@as(usize, 1), peers1[p].pending_sends);
        try t.expectEqual(@as(usize, 0), peers1[p].resets);
    }

    // Re-post slot 0 on bucket 0, then drainAllFixedSendsWith drains both buckets cleanly.
    try sumFixed(&fp0, 0, w0, &txs[0], 0, 0, &tracker, null, std.mem.sliceAsBytes(&in_b0), @ptrCast(&out_buf));
    try t.expectEqual(@as(usize, 3), tracker.pending[0]);
    try t.expectEqual(@as(usize, 3), tracker.pending[1]);
    try drainAllFixedSendsWith(&tracker, &buckets, 0);
    try t.expectEqual(@as(usize, 0), tracker.pending[0]);
    try t.expectEqual(@as(usize, 0), tracker.pending[1]);
    try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
    try t.expectEqual(@as(?usize, null), tracker.bucket[1]);
    for (1..4) |p| {
        try t.expectEqual(@as(usize, 0), peers0[p].pending_sends);
        try t.expectEqual(@as(usize, 0), peers1[p].pending_sends);
        try t.expectEqual(@as(usize, 2), peers0[p].resets);
        try t.expectEqual(@as(usize, 1), peers1[p].resets);
    }
}

test "jaccl: M-27 stalled awaitReady/pollEvents hits monotonic deadline and honors cancel and peer close" {
    const t = std.testing;

    // 1. Monotonic deadline on stalled awaitReady/pollEvents transitions cleanly to JacclCollectiveTimeout.
    var fail: FailureState = .{};
    var cn: Connection = .{ .failure = &fail, .timeout_ns = 5 * std.time.ns_per_ms };
    const t0 = Connection.nowNs();
    try expectError(error.JacclCollectiveTimeout, cn.awaitReady(null));
    const elapsed_ms = @divTrunc(Connection.nowNs() - t0, std.time.ns_per_ms);
    try t.expect(elapsed_ms >= 4 and elapsed_ms < 500);
    try t.expect(fail.isFailed());
    try t.expect(fail.timed_out.load(.acquire));
    // Subsequent waits fail immediately with JacclPeerFailed.
    try expectError(error.JacclPeerFailed, cn.pollEvents(null));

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
    try expectError(error.JacclCancelled, cancel_cn.awaitReady(null));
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
    try expectError(error.JacclTcpClosed, idle_cn.awaitReady(null));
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
    try expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 60, .{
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
    try expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 1, 2, dead_addr, 5_000, .{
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
    try expectError(error.SushiTpConfigMismatch, rpc.exchangeHandshake(rpc.Channel.from(TcpSideChannel, &sc0_bad), rpc.Handshake.init(0, 2, cfg_a)));
    th2.join();
    try t.expectEqual(@as(?anyerror, error.SushiTpConfigMismatch), p2.err);
}

test "jaccl: R3W-12 TcpSideChannel validates rank/size and u8 reduce slices accept larger dst" {
    const t = std.testing;
    try expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 0, "127.0.0.1:0", 100, .{}));
    try expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, 1, "127.0.0.1:0", 100, .{}));
    try expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 0, MAX_PEERS + 1, "127.0.0.1:0", 100, .{}));
    try expectError(error.JacclInvalidRank, TcpSideChannel.initWithOptions(t.allocator, 2, 2, "127.0.0.1:0", 100, .{}));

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
        try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60 }));
        const took_ms = monotonicMs() - t0;
        try t.expect(took_ms >= 50 and took_ms < 1500);
    }
    // No budget, a negative one, an instant from before the clock started: each ends at once, none waits forever.
    for ([_]FormOptions{ .{ .deadline_ms = 0 }, .{ .deadline_ms = std.math.minInt(i64) }, .{ .deadline_at_ms = 0 }, .{ .deadline_at_ms = -1 } }) |spent| {
        try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, spent));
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
        try expectError(error.JacclCancelled, formed);
        try t.expect(took_ms < 2_000);
        try t.expect(!failure.isFailed() and !failure.timed_out.load(.acquire));

        try expectError(error.JacclCancelled, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 20_000, .failure = &failure }));
        failure.reset();
        try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 40, .failure = &failure }));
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
    try expectError(error.JacclCoordinatorTimeout, sc0.barrier());
    try t.expect(monotonicMs() - t0 < 3_000);
    // A formation with a long budget never stretches an exchange past the channel's own timeout.
    sc0.form_deadline_ms = monotonicMs() + 60_000;
    sc0.io_timeout_ms = 100;
    const t1 = monotonicMs();
    try expectError(error.JacclCoordinatorTimeout, sc0.barrier());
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
    try expectError(error.JacclCancelled, waited);
    try t.expect(woke_ns - later.cancelled_at_ns < 100 * std.time.ns_per_ms);
}

test "jaccl: only a refused release counts as a teardown failure" {
    const before = sut.shared().release_failures.load(.monotonic);
    noteRelease(0);
    try std.testing.expectEqual(before, sut.shared().release_failures.load(.monotonic));
    noteRelease(-1);
    try std.testing.expectEqual(before + 1, sut.shared().release_failures.load(.monotonic));
}

test "jaccl: repeated connection setup and teardown releases every queue, region and descriptor" {
    var count: c_int = 0;
    const list = c.ibv_shim_get_device_list(&count) orelse return error.SkipZigTest;
    defer c.ibv_shim_free_device_list(list);
    if (count < 1) return error.SkipZigTest;
    var ready_name: ?[]const u8 = null;
    for (0..@as(usize, @intCast(count))) |i| {
        const dev = list[i] orelse continue;
        const cand = std.mem.span(c.ibv_shim_get_device_name(dev) orelse continue);
        var probe = Connection.openReady(cand) catch |err| switch (err) {
            error.JacclDeviceOpenFailed, error.JacclAllocPdFailed, error.JacclCreateQpFailed, error.JacclQpInitFailed => continue,
            else => return err,
        };
        probe.deinit();
        ready_name = cand;
        break;
    }
    const name = ready_name orelse return error.SkipZigTest;

    const refused = sut.shared().release_failures.load(.monotonic);
    const fds = testOpenFds();
    for (0..3) |_| {
        var cn = try Connection.openReady(name);
        cn.deinit();
    }
    try std.testing.expectEqual(fds, testOpenFds());
    try std.testing.expectEqual(refused, sut.shared().release_failures.load(.monotonic));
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

    fn ready(ctx: *anyopaque) callconv(.c) void {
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
    try expectError(error.JacclCoordinatorTimeout, sc1.allGather(big, all));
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
    try expectError(error.JacclCoordinatorTimeout, finishConnect(pair[0], t0 + 60, null));
    const took_ms = monotonicMs() - t0;
    try t.expect(took_ms >= 50 and took_ms < 1500);

    var failure: FailureState = .{};
    var later: TestCancelLater = .{ .failure = &failure, .after_ms = 15 };
    const thread = try std.Thread.spawn(.{}, TestCancelLater.run, .{&later});
    const t1 = monotonicMs();
    const cancelled = finishConnect(pair[0], t1 + 20_000, &failure.cancelled);
    thread.join();
    try expectError(error.JacclCancelled, cancelled);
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

        pub fn ready(ctx: *anyopaque) callconv(.c) void {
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
    try expectError(error.JacclTcpBindFailed, blocked.form(a, 200));
    try t.expectEqual(@as(u32, 0), blocked.listening.load(.acquire));

    // A group formation hands the same report through, once, even when no follower ever arrives.
    var alone: Leader = .{ .addr = addr };
    const listening: Listening = .{ .ctx = &alone, .ready = Leader.ready };
    try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
    try t.expectEqual(@as(u32, 1), alone.listening.load(.acquire));
    try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 1, 2, test_two_rank_mesh, addr, true, .{ .deadline_ms = 60, .listening = listening }));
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
    try expectError(error.JacclCancelled, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .cancel = &cancelled, .listening = count.hook() }));
    try expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 10_000, .{ .deadline_at_ms = monotonicMs(), .listening = count.hook() }));
    try expectError(error.JacclTcpBindFailed, TcpSideChannel.initWithOptions(a, 0, 2, taken.addr, 200, .{ .listening = count.hook() }));
    try t.expectEqual(@as(u32, 0), count.n.load(.acquire));

    // The listener is open and the cancel or the deadline lands before the report: still no report.
    try expectError(error.JacclCancelled, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs() + 10_000));
    cancelled.store(false, .release);
    try expectError(error.JacclCoordinatorTimeout, reportListening(.{ .cancel = &cancelled, .listening = count.hook() }, monotonicMs()));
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
    try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, 0, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = end_ms, .listening = count.hook() }));
    try t.expect(monotonicMs() - t0 < 900);
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));

    // Nothing left at entry: either rank ends at once, and the leader never claims to listen.
    for ([_]u32{ 0, 1 }) |rank| {
        const t1 = monotonicMs();
        try expectError(error.JacclCoordinatorTimeout, JacclGroup.initWithOptions(a, rank, 2, test_two_rank_mesh, addr, true, .{ .deadline_at_ms = t1, .listening = count.hook() }));
        try t.expect(monotonicMs() - t1 < 900);
    }
    try t.expectEqual(@as(u32, 1), count.n.load(.acquire));
    try t.expectEqual(fds, testOpenFds());

    // The side channel takes the instant as given: its longer per-call timeout does not extend it.
    const t2 = monotonicMs();
    try expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(a, 1, 2, addr, 60_000, .{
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
    try expectError(error.JacclCoordinatorTimeout, sc.endFormation());

    sc.form_deadline_ms = monotonicMs() + 10_000;
    cancelled.store(true, .release);
    try expectError(error.JacclCancelled, sc.endFormation());
    try t.expect(sc.form_deadline_ms != 0);
}

test "jaccl: a buffer whose region the device will not release keeps its memory" {
    const t = std.testing;
    const pinned = sut.shared().pinned_bytes.load(.monotonic);
    const refused = sut.shared().release_failures.load(.monotonic);

    var clean = try SharedBuffer.init(4096);
    clean.deinit();
    try t.expectEqual(pinned, sut.shared().pinned_bytes.load(.monotonic));

    var held = try SharedBuffer.init(8192);
    const pages = held.data;
    // The shim refuses a region it does not know, as the kernel does for one still in use.
    held.mrs[0] = .{ .pd = undefined, .mr = null, .lkey = 0 };
    held.mr_count = 1;
    held.deinit();
    try t.expectEqual(pinned + 8192, sut.shared().pinned_bytes.load(.monotonic));
    try t.expectEqual(refused + 1, sut.shared().release_failures.load(.monotonic));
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

test "jaccl: zero-spawn multi-wire TP2 single-chunk and wide sliding-window enforce TB5 invariants and bit-exact parity" {
    try @import("jaccl_wide_test.zig").runTwoRankMultiWireZeroSpawn();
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
        try expectError(error.JacclUnexpectedSendWc, conn.applyWc(wc, &done));
    }
    try t.expectEqual(@as(usize, 2), conn.pending_sends);
    for (done) |d| try t.expectEqual(@as(usize, 0), d);

    // Explicit non-positive deadline_at_ms must expire immediately rather than disabling deadlines.
    const taken = try TestTakenPort.open(t.allocator);
    defer taken.close(t.allocator);
    for ([_]i64{ 0, -1, std.math.minInt(i64) }) |expired| {
        try expectError(error.JacclCoordinatorTimeout, TcpSideChannel.initWithOptions(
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

test "jaccl: TcpSideChannel sets SO_NOSIGPIPE and returns JacclTcpError on peer RST instead of SIGPIPE" {
    const t = std.testing;
    const a = t.allocator;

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
    var sa_len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
    try t.expectEqual(@as(c_int, 0), c.getsockname(probe, @ptrCast(&sa), &sa_len));
    const port = std.mem.bigToNative(u16, sa.sin_port);
    _ = c.close(probe);

    const addr_str = try std.fmt.allocPrint(a, "127.0.0.1:{d}", .{port});
    defer a.free(addr_str);

    const PeerCtx = struct {
        addr: []const u8,
        nosigpipe_val: c_int = 0,
        allgather_err: ?anyerror = null,
        err: ?anyerror = null,
        pub fn run(ctx: *@This()) void {
            var sc = TcpSideChannel.init(std.heap.c_allocator, 1, 2, ctx.addr, 10_000) catch |e| {
                ctx.err = e;
                return;
            };
            defer sc.deinit();
            if (comptime @import("builtin").os.tag.isDarwin()) {
                var opt_len: std.posix.socklen_t = @sizeOf(c_int);
                _ = std.posix.system.getsockopt(sc.sockets[0], std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, @ptrCast(&ctx.nosigpipe_val), &opt_len);
            }
            // Wait until rank 0's RST has been delivered to this socket so `tcpSendAll`
            // inside `allGather` is guaranteed to write into a reset peer (EPIPE / ECONNRESET).
            var pfd = [_]c.struct_pollfd{.{ .fd = sc.sockets[0], .events = c.POLLIN, .revents = 0 }};
            _ = c.poll(&pfd, 1, 2000);
            // Rank 1's allGather calls `tcpSendAll` first; without SO_NOSIGPIPE, writing
            // to a peer-reset socket raises SIGPIPE (exit 141) instead of returning JacclTcpError.
            const val: u32 = 0xCAFE_BABE;
            var out: [8]u8 = undefined;
            for (0..4) |_| {
                if (sc.allGather(std.mem.asBytes(&val), &out)) |_| {
                    continue;
                } else |e| {
                    ctx.allgather_err = e;
                    break;
                }
            }
        }
    };

    var pctx: PeerCtx = .{ .addr = addr_str };
    const th = try std.Thread.spawn(.{}, PeerCtx.run, .{&pctx});
    var sc0 = try TcpSideChannel.init(a, 0, 2, addr_str, 10_000);
    if (comptime @import("builtin").os.tag.isDarwin()) {
        var opt_val: c_int = 0;
        var opt_len: std.posix.socklen_t = @sizeOf(c_int);
        _ = std.posix.system.getsockopt(sc0.sockets[0], std.posix.SOL.SOCKET, std.posix.SO.NOSIGPIPE, @ptrCast(&opt_val), &opt_len);
        try t.expect(opt_val != 0);
    }
    // Abort rank 0's peer socket with TCP RST (SO_LINGER 0) so rank 1's send hits EPIPE/ECONNRESET.
    const linger = c.struct_linger{ .l_onoff = 1, .l_linger = 0 };
    _ = c.setsockopt(sc0.sockets[0], c.SOL_SOCKET, c.SO_LINGER, &linger, @sizeOf(c.struct_linger));
    sc0.deinit();

    th.join();
    try t.expect(pctx.err == null);
    if (comptime @import("builtin").os.tag.isDarwin()) {
        try t.expect(pctx.nosigpipe_val != 0);
    }
    try t.expectEqual(@as(?anyerror, error.JacclTcpError), pctx.allgather_err);
}

test "jaccl: broadcastVia uses identical collective wire schedule regardless of rank-local buffer alignment" {
    const t = std.testing;
    const MockCollective = struct {
        const Hub = @This();
        peer_bufs: [2][]u8,
        calls: [2]usize = .{ 0, 0 },
        last_bytes: [2]usize = .{ 0, 0 },
        last_dt: [2]?DType = .{ null, null },

        const RankView = struct {
            hub: *Hub,
            rank: usize,
            pub fn allSum(self: *@This(), dt: DType, in_ptr: [*]const u8, out_ptr: [*]u8, count: usize) !void {
                self.hub.calls[self.rank] += 1;
                self.hub.last_bytes[self.rank] = count * dt.elemBytes();
                self.hub.last_dt[self.rank] = dt;
                @memcpy(self.hub.peer_bufs[self.rank][0 .. count * dt.elemBytes()], in_ptr[0 .. count * dt.elemBytes()]);
                // Simulate symmetric byte-wise sum across rank 0 + rank 1 once both ranks have entered.
                if (self.hub.calls[0] == self.hub.calls[1]) {
                    try t.expectEqual(self.hub.last_bytes[0], self.hub.last_bytes[1]);
                    try t.expectEqual(self.hub.last_dt[0], self.hub.last_dt[1]);
                    for (0..count * dt.elemBytes()) |i| {
                        const sum = self.hub.peer_bufs[0][i] +% self.hub.peer_bufs[1][i];
                        self.hub.peer_bufs[0][i] = sum;
                        self.hub.peer_bufs[1][i] = sum;
                    }
                    @memcpy(out_ptr[0 .. count * dt.elemBytes()], self.hub.peer_bufs[self.rank][0 .. count * dt.elemBytes()]);
                }
            }
        };
    };

    for ([_]u32{ 0, 1 }) |root| {
        for ([_]usize{ 0, 1, 3, 4096, 4097, 8192, 8195 }) |payload_len| {
            var aligned_storage: [8200]u8 align(8) = undefined;
            var unaligned_storage: [8204]u8 align(8) = undefined;
            var scratch0: [8200]u8 = undefined;
            var scratch1: [8200]u8 = undefined;

            const buf0 = aligned_storage[0..payload_len]; // 8-byte aligned
            const buf1 = unaligned_storage[1..][0..payload_len]; // 1-byte misaligned
            if (root == 0) {
                for (buf0, 0..) |*b, i| b.* = @truncate((i *% 37) +% 11);
                @memset(buf1, 0xEE);
            } else {
                @memset(buf0, 0xDD);
                for (buf1, 0..) |*b, i| b.* = @truncate((i *% 53) +% 7);
            }

            var hub = MockCollective{ .peer_bufs = .{ scratch0[0..payload_len], scratch1[0..payload_len] } };
            var r0 = MockCollective.RankView{ .hub = &hub, .rank = 0 };
            var r1 = MockCollective.RankView{ .hub = &hub, .rank = 1 };

            if (root == 0) {
                try JacclGroup.broadcastVia(MockCollective.RankView, &r0, 0, buf0.ptr, payload_len, root);
                try JacclGroup.broadcastVia(MockCollective.RankView, &r1, 1, buf1.ptr, payload_len, root);
            } else {
                try JacclGroup.broadcastVia(MockCollective.RankView, &r1, 1, buf1.ptr, payload_len, root);
                try JacclGroup.broadcastVia(MockCollective.RankView, &r0, 0, buf0.ptr, payload_len, root);
            }

            const expected_calls: usize = if (payload_len == 0) 0 else 1;
            // Both ranks issued the exact same collective wire byte length (no alignment-dependent 4 KiB chunk split).
            try t.expectEqual(expected_calls, hub.calls[0]);
            try t.expectEqual(expected_calls, hub.calls[1]);
            try t.expectEqual(payload_len, hub.last_bytes[0]);
            try t.expectEqual(payload_len, hub.last_bytes[1]);
            try t.expectEqualSlices(u8, buf0, buf1);
        }
    }
}

test "jaccl: FailureState.claimFirstLog fires once per failure epoch and resets on clearFailure/reset" {
    const t = std.testing;
    var f: FailureState = .{};
    try t.expect(f.claimFirstLog());
    try t.expect(!f.claimFirstLog());
    try t.expect(!f.claimFirstLog());

    f.clearFailure();
    try t.expect(f.claimFirstLog());
    try t.expect(!f.claimFirstLog());

    f.reset();
    try t.expect(f.claimFirstLog());
    try t.expect(!f.claimFirstLog());

    // Timeout on Connection latches FailureState.logged once (no repeat log on subsequent checks).
    var fail: FailureState = .{};
    var cn: Connection = .{
        .failure = &fail,
        .timeout_ns = 1 * std.time.ns_per_ms,
        .peer_rank = 1,
        .wire_idx = 0,
    };
    try expectError(error.JacclCollectiveTimeout, cn.awaitReady(null));
    try t.expect(fail.isFailed());
    try t.expect(!fail.claimFirstLog());
}

test "jaccl: pre-post QP guard skips active hot path and blocks post after idle QP error" {
    const t = std.testing;
    const Probe = struct {
        in_error: bool = false,
        calls: *u32,
        fn check(ctx: *const anyopaque) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            self.calls.* += 1;
            return self.in_error;
        }
    };

    var call_count: u32 = 0;
    var probe = Probe{ .in_error = true, .calls = &call_count };
    var fail: FailureState = .{};
    var dummy_storage: [128]u8 = @splat(0);
    const dummy_buf = SharedBuffer{ .data = &dummy_storage, .num_bytes = dummy_storage.len };

    // 1. Active hot path (`last_ok_ns` fresh within PRE_POST_QP_CHECK_IDLE_NS): zero probe calls.
    var active: Connection = .{
        .failure = &fail,
        .qp_in_error_fn = Probe.check,
        .qp_in_error_ctx = &probe,
        .last_ok_ns = Connection.nowNs(),
    };
    try active.ensureQpHealthyForPost("post_send");
    try t.expectEqual(@as(u32, 0), call_count);
    try t.expect(!fail.isFailed());

    // 2. Idle gap >= PRE_POST_QP_CHECK_IDLE_NS: every post entrypoint fails with JacclQpErrorState
    // BEFORE touching `pd`/`qp`/`ibv_shim_post_send` (preventing tbt_post_send SIGSEGV).
    const stale_ns = Connection.nowNs() - sut.PRE_POST_QP_CHECK_IDLE_NS - 10 * std.time.ns_per_ms;
    {
        fail.reset();
        call_count = 0;
        var cn: Connection = .{
            .failure = &fail,
            .qp_in_error_fn = Probe.check,
            .qp_in_error_ctx = &probe,
            .last_ok_ns = stale_ns,
        };
        try expectError(error.JacclQpErrorState, cn.postSendBytes(&dummy_buf, 64, 1));
        try t.expectEqual(@as(u32, 1), call_count);
        try t.expect(fail.isFailed());
    }
    {
        fail.reset();
        call_count = 0;
        var cn: Connection = .{
            .failure = &fail,
            .qp_in_error_fn = Probe.check,
            .qp_in_error_ctx = &probe,
            .last_ok_ns = stale_ns,
        };
        try expectError(error.JacclQpErrorState, cn.postRecvBytes(0, 64));
        try t.expectEqual(@as(u32, 1), call_count);
        try t.expect(fail.isFailed());
    }
    {
        fail.reset();
        call_count = 0;
        var cn: Connection = .{
            .failure = &fail,
            .qp_in_error_fn = Probe.check,
            .qp_in_error_ctx = &probe,
            .last_ok_ns = stale_ns,
        };
        try expectError(error.JacclQpErrorState, cn.postWideRecvBytes(0, 64));
        try t.expectEqual(@as(u32, 1), call_count);
        try t.expect(fail.isFailed());
    }
    {
        fail.reset();
        call_count = 0;
        var cn: Connection = .{
            .failure = &fail,
            .qp_in_error_fn = Probe.check,
            .qp_in_error_ctx = &probe,
            .last_ok_ns = stale_ns,
        };
        try expectError(error.JacclQpErrorState, cn.postReadyRecv());
        try t.expectEqual(@as(u32, 1), call_count);
        try t.expect(fail.isFailed());
    }
    {
        fail.reset();
        call_count = 0;
        var cn: Connection = .{
            .failure = &fail,
            .qp_in_error_fn = Probe.check,
            .qp_in_error_ctx = &probe,
            .last_ok_ns = stale_ns,
        };
        try expectError(error.JacclQpErrorState, cn.announceReady());
        try t.expectEqual(@as(u32, 1), call_count);
        try t.expect(fail.isFailed());
    }

    // 3. Healthy idle check via `checkQpHealth` does NOT refresh `last_ok_ns`, so the next
    // pre-post check still verifies the QP right before posting; `ensureQpHealthyForPost` DOES
    // refresh `last_ok_ns` on success so immediate back-to-back posts stay zero-overhead.
    fail.reset();
    probe.in_error = false;
    call_count = 0;
    var cn: Connection = .{
        .failure = &fail,
        .qp_in_error_fn = Probe.check,
        .qp_in_error_ctx = &probe,
        .last_ok_ns = stale_ns,
    };
    try cn.checkQpHealth("idle_health");
    try t.expectEqual(@as(u32, 1), call_count);
    try t.expectEqual(stale_ns, cn.last_ok_ns);

    try cn.ensureQpHealthyForPost("post_send");
    try t.expectEqual(@as(u32, 2), call_count);
    try t.expect(cn.last_ok_ns > stale_ns);

    try cn.ensureQpHealthyForPost("post_send");
    try t.expectEqual(@as(u32, 2), call_count);
}

test "jaccl: fixedChunkPlan splits 2..8 element-aligned frames, enforces bucket/WR/CQ/TB5 invariants, and routes 250..480 KiB on single-wire TP2" {
    const t = std.testing;
    const wire = mesh_fixed.fixed_sum_bucket_bytes[mesh_fixed.fixed_chunked_bucket_idx];
    const depth = mesh_fixed.fixed_sum_bucket_recv_depth[mesh_fixed.fixed_chunked_bucket_idx];
    const max_frames = mesh_fixed.fixed_chunked_max_frames;

    // Zero extra QPs (still 2 fixed buckets -> 3 QPs/PD total), 240 KiB << 4 MiB TB5 cap, WR/CQ & credit depth bounds.
    try t.expectEqual(@as(usize, 2), mesh_fixed.fixed_sum_bucket_bytes.len);
    try t.expectEqual(@as(usize, 16384), mesh_fixed.fixed_sum_bucket_bytes[0]);
    try t.expectEqual(@as(usize, 61440), wire);
    try t.expectEqual(@as(usize, 2), mesh_fixed.fixed_sum_bucket_recv_depth[0]);
    try t.expectEqual(@as(usize, 4), depth);
    try t.expectEqual(@as(usize, 8), max_frames);
    try t.expectEqual(@as(usize, 491520), mesh_fixed.fixed_sum_chunked_max_bytes);
    try t.expect(depth <= RECV_POOL);
    try t.expect(depth >= 2 * mesh_fixed.fixed_chunked_window);
    try t.expectEqual(@as(usize, 245760), wire * depth);
    try t.expect(wire * depth < sut.TB5_MAX_POSTED_RECV_BYTES);
    try t.expectEqual(@as(usize, 16), PIPELINE * max_frames);
    try t.expect(PIPELINE * max_frames <= sut.MAX_SEND_WR);
    try t.expect(depth <= sut.MAX_RECV_WR);
    try t.expect(PIPELINE * max_frames + depth <= sut.MAX_SEND_WR + sut.MAX_RECV_WR);
    try t.expect(mesh_fixed.fixed_sum_chunked_max_bytes <= MAX_BUFFER_SIZE);

    // Rejects 0, <= 1 frame, > 8 frames, and non-element-aligned byte counts.
    for ([_]DType{ .bf16, .f16, .f32, .u32, .u8 }) |dt| {
        try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(dt, 0, wire, max_frames));
        try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(dt, wire, wire, max_frames));
        try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(dt, max_frames * wire + dt.elemBytes(), wire, max_frames));
    }
    try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(.bf16, wire + 1, wire, max_frames));
    try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(.f16, wire + 3, wire, max_frames));
    try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(.f32, wire + 2, wire, max_frames));
    try t.expectEqual(@as(?mesh_fixed.FixedChunkPlan, null), mesh_fixed.fixedChunkPlan(.u32, wire + 6, wire, max_frames));

    // Exact verify row sizes (70..480 KiB, rows 7..48) and non-multiples of 61,440.
    const Case = struct { dt: DType, total: usize, n_frames: usize, last: usize };
    const cases = [_]Case{
        .{ .dt = .bf16, .total = 61442, .n_frames = 2, .last = 2 },
        .{ .dt = .bf16, .total = 71680, .n_frames = 2, .last = 10240 }, // 7 rows (70 KiB)
        .{ .dt = .bf16, .total = 122880, .n_frames = 2, .last = 61440 }, // 12 rows (120 KiB)
        .{ .dt = .bf16, .total = 122882, .n_frames = 3, .last = 2 },
        .{ .dt = .bf16, .total = 153600, .n_frames = 3, .last = 30720 }, // 15 rows (150 KiB)
        .{ .dt = .bf16, .total = 184320, .n_frames = 3, .last = 61440 }, // 18 rows (180 KiB)
        .{ .dt = .bf16, .total = 184322, .n_frames = 4, .last = 2 },
        .{ .dt = .bf16, .total = 200000, .n_frames = 4, .last = 15680 }, // non-multiple of 61440
        .{ .dt = .bf16, .total = 245760, .n_frames = 4, .last = 61440 }, // 24 rows (240 KiB)
        .{ .dt = .bf16, .total = 245762, .n_frames = 5, .last = 2 },
        .{ .dt = .bf16, .total = 256000, .n_frames = 5, .last = 10240 }, // 25 rows (250 KiB)
        .{ .dt = .bf16, .total = 307200, .n_frames = 5, .last = 61440 }, // 30 rows (300 KiB)
        .{ .dt = .bf16, .total = 307202, .n_frames = 6, .last = 2 },
        .{ .dt = .bf16, .total = 368640, .n_frames = 6, .last = 61440 }, // 36 rows (360 KiB)
        .{ .dt = .bf16, .total = 368642, .n_frames = 7, .last = 2 },
        .{ .dt = .bf16, .total = 409600, .n_frames = 7, .last = 40960 }, // 40 rows (400 KiB)
        .{ .dt = .bf16, .total = 430080, .n_frames = 7, .last = 61440 }, // 42 rows (420 KiB)
        .{ .dt = .bf16, .total = 430082, .n_frames = 8, .last = 2 },
        .{ .dt = .bf16, .total = 460000, .n_frames = 8, .last = 29920 }, // non-multiple of 61440
        .{ .dt = .bf16, .total = 491520, .n_frames = 8, .last = 61440 }, // 48 rows (480 KiB)
        .{ .dt = .f32, .total = 61444, .n_frames = 2, .last = 4 },
        .{ .dt = .f32, .total = 71680, .n_frames = 2, .last = 10240 },
        .{ .dt = .f32, .total = 122880, .n_frames = 2, .last = 61440 },
        .{ .dt = .f32, .total = 184320, .n_frames = 3, .last = 61440 },
        .{ .dt = .f32, .total = 245760, .n_frames = 4, .last = 61440 },
        .{ .dt = .f32, .total = 307200, .n_frames = 5, .last = 61440 },
        .{ .dt = .f32, .total = 368640, .n_frames = 6, .last = 61440 },
        .{ .dt = .f32, .total = 430080, .n_frames = 7, .last = 61440 },
        .{ .dt = .f32, .total = 491520, .n_frames = 8, .last = 61440 },
        .{ .dt = .f16, .total = 133120, .n_frames = 3, .last = 10240 },
        .{ .dt = .f16, .total = 327680, .n_frames = 6, .last = 20480 }, // 32 rows (320 KiB)
        .{ .dt = .f16, .total = 491520, .n_frames = 8, .last = 61440 }, // 48 rows (480 KiB)
    };
    for (cases) |cs| {
        const plan = mesh_fixed.fixedChunkPlan(cs.dt, cs.total, wire, max_frames).?;
        try t.expectEqual(wire, plan.frame_bytes);
        try t.expectEqual(cs.n_frames, plan.n_frames);
        try t.expectEqual(cs.last, plan.last_frame_bytes);
        try t.expectEqual(@as(usize, 0), plan.frame_bytes % cs.dt.elemBytes());
        try t.expectEqual(@as(usize, 0), plan.last_frame_bytes % cs.dt.elemBytes());
        try t.expectEqual(cs.total, (plan.n_frames - 1) * plan.frame_bytes + plan.last_frame_bytes);
    }

    // MeshGroup routing: single-wire TP2 routes 7..48 rows (70..480 KiB) to sumFixedChunked;
    // <= 60 KiB uses sumFixed, >= 49 rows (> 480 KiB) falls back to single-chunk/direct,
    // multi-wire TP2 prefers multi-wire striping at >= TWO_RANK_MULTI_WIRE_MIN_BYTES (64 KiB), and TP4 never uses it.
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 61440));
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 71680));
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 256000)); // 25 rows (250 KiB)
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 368640)); // 36 rows (360 KiB)
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 491520)); // 48 rows (480 KiB)
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .f16, 491520));
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 1, .f32, 491520));
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 491522));
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(2, 1, .bf16, 501760)); // 49 rows (490 KiB)
    try t.expect(sut.MeshGroup.shouldUseFixedChunked(2, 2, .bf16, 63488)); // 60..64 KiB on 2-wire
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(2, 2, .bf16, sut.TWO_RANK_MULTI_WIRE_MIN_BYTES));
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(2, 2, .bf16, 256000));
    try t.expect(!sut.MeshGroup.shouldUseFixedChunked(4, 1, .bf16, 256000));

    // Even when wire_bytes is not a multiple of elemBytes (e.g. 66 B for f32), frame_bytes rounds down to element alignment.
    const odd_wire_plan = mesh_fixed.fixedChunkPlan(.f32, 132, 66, max_frames).?;
    try t.expectEqual(@as(usize, 64), odd_wire_plan.frame_bytes);
    try t.expectEqual(@as(usize, 3), odd_wire_plan.n_frames);
    try t.expectEqual(@as(usize, 4), odd_wire_plan.last_frame_bytes);
}

test "jaccl: sumFixedChunked matches rank-ordered BF16/F16/F32 single-chunk reduction across 70..480 KiB and in-place aliasing" {
    const t = std.testing;
    const a = t.allocator;
    const wire = mesh_fixed.fixed_sum_bucket_bytes[mesh_fixed.fixed_chunked_bucket_idx];
    const depth = mesh_fixed.fixed_sum_bucket_recv_depth[mesh_fixed.fixed_chunked_bucket_idx];

    const SimPeer = struct {
        wire_bytes: usize,
        recv_pool: [RECV_POOL]SharedBuffer,
        rq: [RECV_POOL]usize = .{ 0, 0, 0, 0 },
        rq_head: usize = 0,
        posted: usize = 0,
        cq: [RECV_POOL]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        remote_payload: []const u8,
        frame_bytes: usize,
        frames_sent: usize = 0,
        frames_delivered: usize = 0,

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (bytes != self.wire_bytes or slot >= RECV_POOL or self.posted >= RECV_POOL) return error.InvalidReceive;
            self.rq[(self.rq_head + self.posted) % RECV_POOL] = slot;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != self.wire_bytes) return error.BadSendSize;
            self.pending_sends += 1;
            self.frames_sent += 1;
            // Deliver the matching peer frame into the next posted RX slot.
            if (self.posted == 0 or self.arrived_len >= RECV_POOL) return error.UcPacketDropped;
            const slot = self.rq[self.rq_head % RECV_POOL];
            self.rq_head += 1;
            self.posted -= 1;
            const off = self.frames_delivered * self.frame_bytes;
            const len = @min(self.frame_bytes, self.remote_payload.len - off);
            @memcpy(self.recv_pool[slot].data[0..len], self.remote_payload[off..][0..len]);
            if (len < self.wire_bytes) @memset(self.recv_pool[slot].data[len..self.wire_bytes], 0xee);
            self.cq[(self.cq_head + self.arrived_len) % RECV_POOL] = .{ .slot = @intCast(slot), .byte_len = @intCast(self.wire_bytes) };
            self.arrived_len += 1;
            self.frames_delivered += 1;
        }
        pub fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            if (self.pending_sends == 0) return 0;
            const n = self.pending_sends;
            self.pending_sends = 0;
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            const item = self.cq[self.cq_head % RECV_POOL];
            self.cq_head += 1;
            self.arrived_len -= 1;
            return item;
        }
    };

    const tx_storage = try a.alignedAlloc(u8, .@"16", mesh_fixed.fixed_sum_chunked_max_bytes);
    defer a.free(tx_storage);
    var rx_storage: [RECV_POOL][]align(16) u8 = undefined;
    for (&rx_storage) |*buf| buf.* = try a.alignedAlloc(u8, .@"16", wire);
    defer for (rx_storage) |buf| a.free(buf);

    const bf16_edges = [_]u16{
        f32ToBf16(1.0), f32ToBf16(-1.25), 0x3f81, 0x3b80, 0xbf81, 0xbb80, 0x0000, 0x8000,
        0x7f80,         0xff80,           0x7fc1, 0x7fc2, 0x7f81, 0x0001, 0x007f, 0x7f7f,
    };
    const f32_edges = [_]u32{
        0x3f80_0000, 0xbf80_0000, 0x4b80_0000, 0x0000_0000, 0x8000_0000, 0x0000_0001,
        0x7f7f_ffff, 0x7f80_0000, 0xff80_0000, 0x7fc0_0001, 0x7fc0_0002, 0x3e20_0000,
    };

    const bf16_sizes = [_]usize{ 61442, 71680, 122880, 153600, 184320, 200000, 245760, 256000, 307200, 368640, 430080, 460000, 491520 };
    for (bf16_sizes) |total_bytes| {
        const r0 = try a.alignedAlloc(u8, .@"16", total_bytes);
        defer a.free(r0);
        const r1 = try a.alignedAlloc(u8, .@"16", total_bytes);
        defer a.free(r1);
        const ref = try a.alignedAlloc(u8, .@"16", total_bytes);
        defer a.free(ref);
        const out0 = try a.alignedAlloc(u8, .@"16", total_bytes);
        defer a.free(out0);
        const out1 = try a.alignedAlloc(u8, .@"16", total_bytes);
        defer a.free(out1);

        const r0_u16 = std.mem.bytesAsSlice(u16, r0);
        const r1_u16 = std.mem.bytesAsSlice(u16, r1);
        for (0..r0_u16.len) |i| {
            r0_u16[i] = bf16_edges[(i * 7 + 1) % bf16_edges.len];
            r1_u16[i] = bf16_edges[(i * 11 + 3) % bf16_edges.len];
        }
        reduceAddTwoSlice(.bf16, r0, r1, ref);

        for ([_]usize{ 0, 1 }) |my_rank| {
            var tx: SharedBuffer = .{ .data = tx_storage.ptr, .num_bytes = tx_storage.len };
            var peers: [2]SimPeer = undefined;
            var fp: [2]FixedPeer = undefined;
            for (0..2) |p| {
                peers[p] = .{
                    .wire_bytes = wire,
                    .recv_pool = .{
                        .{ .data = rx_storage[0].ptr, .num_bytes = wire },
                        .{ .data = rx_storage[1].ptr, .num_bytes = wire },
                        .{ .data = rx_storage[2].ptr, .num_bytes = wire },
                        .{ .data = rx_storage[3].ptr, .num_bytes = wire },
                    },
                    .remote_payload = if (my_rank == 0) r1 else r0,
                    .frame_bytes = wire,
                };
                fp[p] = FixedPeer.from(SimPeer, &peers[p]);
                if (p != my_rank) try mesh_fixed.primeFixedReceivesDepth(fp[p], wire, depth);
            }
            const dst = if (my_rank == 0) out0 else out1;
            // Test in-place aliasing (`input.ptr == out`) on rank 1 and disjoint on rank 0.
            if (my_rank == 1) {
                @memcpy(dst, r1);
                try mesh_fixed.sumFixedChunked(.bf16, &fp, my_rank, wire, depth, &tx, 0, 1, null, null, dst, dst.ptr);
            } else {
                try mesh_fixed.sumFixedChunked(.bf16, &fp, my_rank, wire, depth, &tx, 0, 1, null, null, r0, dst.ptr);
            }
            try t.expectEqual(depth, peers[1 - my_rank].posted);
            try t.expectEqual(@as(usize, 0), peers[1 - my_rank].pending_sends);
            try t.expectEqualSlices(u8, ref, dst);
        }
        try t.expectEqualSlices(u8, out0, out1);
    }

    // F32 and F16 parity across 70..480 KiB (K = 2..8 frames) and non-multiples of 61,440.
    inline for (.{ DType.f32, DType.f16 }) |dt| {
        const sizes = [_]usize{ 61444, 71680, 122880, 184320, 200000, 245760, 256000, 307200, 368640, 430080, 460000, 491520 };
        for (sizes) |total_bytes| {
            const r0 = try a.alignedAlloc(u8, .@"16", total_bytes);
            defer a.free(r0);
            const r1 = try a.alignedAlloc(u8, .@"16", total_bytes);
            defer a.free(r1);
            const ref = try a.alignedAlloc(u8, .@"16", total_bytes);
            defer a.free(ref);
            const out0 = try a.alignedAlloc(u8, .@"16", total_bytes);
            defer a.free(out0);
            const out1 = try a.alignedAlloc(u8, .@"16", total_bytes);
            defer a.free(out1);

            if (dt == .f32) {
                const s0 = std.mem.bytesAsSlice(u32, r0);
                const s1 = std.mem.bytesAsSlice(u32, r1);
                for (0..s0.len) |i| {
                    s0[i] = f32_edges[(i * 5 + 2) % f32_edges.len];
                    s1[i] = f32_edges[(i * 13 + 7) % f32_edges.len];
                }
            } else {
                const s0 = std.mem.bytesAsSlice(f16, r0);
                const s1 = std.mem.bytesAsSlice(f16, r1);
                for (0..s0.len) |i| {
                    s0[i] = @floatFromInt(@as(i32, @intCast(i % 29)) - 14);
                    s1[i] = @floatFromInt(@as(i32, @intCast((i * 3) % 23)) - 11);
                }
            }
            reduceAddTwoSlice(dt, r0, r1, ref);

            for ([_]usize{ 0, 1 }) |my_rank| {
                var tx: SharedBuffer = .{ .data = tx_storage.ptr, .num_bytes = tx_storage.len };
                var peers: [2]SimPeer = undefined;
                var fp: [2]FixedPeer = undefined;
                for (0..2) |p| {
                    peers[p] = .{
                        .wire_bytes = wire,
                        .recv_pool = .{
                            .{ .data = rx_storage[0].ptr, .num_bytes = wire },
                            .{ .data = rx_storage[1].ptr, .num_bytes = wire },
                            .{ .data = rx_storage[2].ptr, .num_bytes = wire },
                            .{ .data = rx_storage[3].ptr, .num_bytes = wire },
                        },
                        .remote_payload = if (my_rank == 0) r1 else r0,
                        .frame_bytes = wire,
                    };
                    fp[p] = FixedPeer.from(SimPeer, &peers[p]);
                    if (p != my_rank) try mesh_fixed.primeFixedReceivesDepth(fp[p], wire, depth);
                }
                const dst = if (my_rank == 0) out0 else out1;
                const src = if (my_rank == 0) r0 else r1;
                try mesh_fixed.sumFixedChunked(dt, &fp, my_rank, wire, depth, &tx, 0, 1, null, null, src, dst.ptr);
                try t.expectEqual(depth, peers[1 - my_rank].posted);
                try t.expectEqualSlices(u8, ref, dst);
            }
            try t.expectEqualSlices(u8, out0, out1);
        }
    }
}

test "jaccl: bucket 1 depth=4 window=2 prevents UC RX underrun across back-to-back mixed K=1..8 collectives with fast-peer lookahead" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const depth: usize = mesh_fixed.fixed_sum_bucket_recv_depth[1];
    const window: usize = mesh_fixed.fixed_chunked_window;
    const max_frames: usize = mesh_fixed.fixed_chunked_max_frames;
    try t.expectEqual(@as(usize, 4), depth);
    try t.expectEqual(@as(usize, 2), window);
    try t.expectEqual(@as(usize, 8), max_frames);

    // Sequence exercises transitions across K in {1, 2, 3, 4, 5, 6, 7, 8} (sumFixed + sumFixedChunked on bucket 1),
    // including repeated K=8 bursts and every mixed transition among {1, 2, 4, 6, 8}.
    const schedule = [_]usize{
        8, 8, 1, 8, 2, 8, 4, 8, 6, 8,
        1, 6, 2, 6, 4, 6, 6, 1, 4, 2,
        4, 4, 1, 2, 2, 1, 1, 8, 7, 5,
        3, 7, 8, 5, 6, 3, 4, 7, 1, 5,
        2, 7, 6, 5, 8, 3, 1, 8,
    };
    var total_frames: usize = 0;
    for (schedule) |k| total_frames += k;

    // Maximally adversarial fast-peer model:
    // Peer B runs arbitrarily fast ahead of Rank A (strictly bounded only by causality `S_B <= S_A + W`
    // and collective boundaries: within collective k of K_k frames, once B receives all K_k frames of k,
    // B immediately enters k+1 and blasts min(W, K_{k+1}) frames BEFORE Rank A even finishes k!).
    const AdversarialUcPeer = struct {
        recv_pool: [RECV_POOL]SharedBuffer,
        rq: [RECV_POOL]usize = .{ 0, 0, 0, 0 },
        rq_head: usize = 0,
        posted: usize = 0,
        cq: [RECV_POOL]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        s_a: usize = 0, // frames Rank A has sent
        s_b: usize = 0, // frames fast Peer B has sent into Rank A's RX queue
        min_posted_seen: usize = RECV_POOL,
        max_arrived_seen: usize = 0,
        sched: []const usize,

        fn peerMaxSendable(self: *const @This()) usize {
            // Compute the maximum global frame index Peer B could causally have sent given `self.s_a` frames sent by A.
            var base: usize = 0;
            for (self.sched) |k| {
                const end = base + k;
                if (self.s_a < end) {
                    // Peer B has received at most `self.s_a` frames, so it is in this collective `k`
                    // and can send up to `min(end, self.s_a + W)`.
                    return @min(end, self.s_a + window);
                }
                base = end;
            }
            return base;
        }

        fn advanceFastPeer(self: *@This()) !void {
            const target = self.peerMaxSendable();
            while (self.s_b < target) {
                if (self.posted == 0) return error.UcRxUnderrun;
                if (self.arrived_len >= RECV_POOL) return error.JacclRecvQueueOverflow;
                const slot = self.rq[self.rq_head % RECV_POOL];
                self.rq_head += 1;
                self.posted -= 1;
                if (self.posted < self.min_posted_seen) self.min_posted_seen = self.posted;
                const tag: u16 = f32ToBf16(@floatFromInt((self.s_b % 64) + 1));
                @memset(std.mem.bytesAsSlice(u16, self.recv_pool[slot].data[0..wire_bytes]), tag);
                self.cq[(self.cq_head + self.arrived_len) % RECV_POOL] = .{ .slot = @intCast(slot), .byte_len = @intCast(wire_bytes) };
                self.arrived_len += 1;
                if (self.arrived_len > self.max_arrived_seen) self.max_arrived_seen = self.arrived_len;
                self.s_b += 1;
            }
        }

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (bytes != wire_bytes or slot >= depth or self.posted >= depth) return error.InvalidReceive;
            self.rq[(self.rq_head + self.posted) % RECV_POOL] = slot;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), tx: *const SharedBuffer, bytes: usize, _: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            const want_local: u16 = f32ToBf16(@floatFromInt((self.s_a % 64) + 10));
            try t.expectEqual(want_local, std.mem.bytesToValue(u16, tx.data[0..2]));
            self.pending_sends += 1;
            self.s_a += 1;
            try self.advanceFastPeer();
        }
        pub fn pollEvents(self: *@This(), _: ?*[PIPELINE]usize) !usize {
            try self.advanceFastPeer();
            if (self.pending_sends == 0) return 0;
            const n = self.pending_sends;
            self.pending_sends = 0;
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            const item = self.cq[self.cq_head % RECV_POOL];
            self.cq_head += 1;
            self.arrived_len -= 1;
            return item;
        }
    };

    var rx: [2][RECV_POOL][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
    var tx_mem: [max_frames * wire_bytes]u8 align(16) = @splat(0);
    var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = tx_mem.len };
    var peers: [2]AdversarialUcPeer = undefined;
    var fp: [2]FixedPeer = undefined;
    for (0..2) |p| {
        peers[p] = .{
            .recv_pool = .{
                .{ .data = &rx[p][0], .num_bytes = wire_bytes },
                .{ .data = &rx[p][1], .num_bytes = wire_bytes },
                .{ .data = &rx[p][2], .num_bytes = wire_bytes },
                .{ .data = &rx[p][3], .num_bytes = wire_bytes },
            },
            .sched = &schedule,
        };
        fp[p] = FixedPeer.from(AdversarialUcPeer, &peers[p]);
        if (p != 0) try mesh_fixed.primeFixedReceivesDepth(fp[p], wire_bytes, depth);
    }

    // Even before Rank 0 enters collective 0, fast Peer B already blasts its initial window!
    try peers[1].advanceFastPeer();
    try t.expectEqual(@as(usize, 2), peers[1].s_b);
    try t.expectEqual(@as(usize, 2), peers[1].posted);

    var frame_base: usize = 0;
    var in_buf: [max_frames * (wire_bytes / 2)]u16 align(16) = undefined;
    var out_buf: [max_frames * (wire_bytes / 2)]u16 align(16) = undefined;
    for (schedule) |k| {
        const elems_per_frame = wire_bytes / 2;
        const total_elems = k * elems_per_frame;
        for (0..k) |f| {
            const local_val = f32ToBf16(@floatFromInt(((frame_base + f) % 64) + 10));
            @memset(in_buf[f * elems_per_frame ..][0..elems_per_frame], local_val);
        }
        const in_bytes = std.mem.sliceAsBytes(in_buf[0..total_elems]);
        const out_bytes = std.mem.sliceAsBytes(out_buf[0..total_elems]);
        if (k == 1) {
            // Single-frame sumFixed on bucket 1 must accept all 4 RX slots (0..3) cleanly.
            try sumFixed(&fp, 0, wire_bytes, &tx, 0, 1, null, null, in_bytes, out_bytes.ptr);
        } else {
            try mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx, 0, 1, null, null, in_bytes, out_bytes.ptr);
        }
        for (0..k) |f| {
            const a_v = f32ToBf16(@floatFromInt(((frame_base + f) % 64) + 10));
            const b_v = f32ToBf16(@floatFromInt(((frame_base + f) % 64) + 1));
            const want = f32ToBf16(bf16ToF32(a_v) + bf16ToF32(b_v));
            for (out_buf[f * elems_per_frame ..][0..elems_per_frame]) |got| try t.expectEqual(want, got);
        }
        frame_base += k;
    }

    try t.expectEqual(total_frames, peers[1].s_a);
    try t.expectEqual(total_frames, peers[1].s_b);
    try t.expectEqual(depth, peers[1].posted);
    try t.expectEqual(@as(usize, 0), peers[1].arrived_len);
    // Confirm the adversarial test actually hit the tight boundary (0 spare RX / 4 arrived) without dropping!
    try t.expectEqual(@as(usize, 0), peers[1].min_posted_seen);
    try t.expectEqual(@as(usize, 4), peers[1].max_arrived_seen);
}

test "jaccl: sumFixedChunked tracker mid-collective reap, 2-slot K=8 WR bound, ReadySignal ordering, and errdefer cleanup" {
    const t = std.testing;
    const wire_bytes: usize = 64;
    const depth: usize = 4;
    const max_frames: usize = mesh_fixed.fixed_chunked_max_frames;

    const TrackPeer = struct {
        recv_pool: [RECV_POOL]SharedBuffer,
        failure: *FailureState,
        rq: [RECV_POOL]usize = .{ 0, 1, 2, 3 },
        rq_head: usize = 0,
        posted: usize = 4,
        cq: [RECV_POOL]ArrivedRecv = undefined,
        cq_head: usize = 0,
        arrived_len: usize = 0,
        pending_sends: usize = 0,
        max_pending_sends_seen: usize = 0,
        deferred_slots: [32]usize = undefined,
        deferred_len: usize = 0,
        send_posts: usize = 0,
        recv_reposts: usize = 0,
        reposts_before_ready: usize = 0,
        reposts_after_ready: usize = 0,
        ready_ptr: ?*const std.atomic.Value(u32) = null,
        reap_after_first_poll: bool = false,
        defer_send_completions: bool = false,
        fail_send_on_post: ?usize = null,
        fail_recv_on_repost: ?usize = null,
        bad_arrived_on_pop: ?usize = null,
        bad_arrived: ArrivedRecv = .{ .slot = 4, .byte_len = wire_bytes },
        pop_count: usize = 0,

        pub fn postRecvBytes(self: *@This(), slot: usize, bytes: usize) !void {
            if (bytes != wire_bytes or slot >= depth) return error.InvalidReceive;
            self.recv_reposts += 1;
            if (self.fail_recv_on_repost) |n| if (self.recv_reposts == n) return error.JacclPostRecvFailed;
            if (self.ready_ptr) |rp| {
                if (rp.load(.acquire) != 0) self.reposts_after_ready += 1 else self.reposts_before_ready += 1;
            }
            self.rq[(self.rq_head + self.posted) % RECV_POOL] = slot;
            self.posted += 1;
        }
        pub fn postSendBytes(self: *@This(), _: *const SharedBuffer, bytes: usize, wr_id: u64) !void {
            if (bytes != wire_bytes) return error.BadSendSize;
            if (self.fail_send_on_post) |n| if (self.send_posts == n) return error.JacclPostSendFailed;
            self.send_posts += 1;
            const slot: usize = @intCast((wr_id >> 8) & 0xff);
            self.deferred_slots[self.deferred_len] = slot;
            self.deferred_len += 1;
            self.pending_sends += 1;
            if (self.pending_sends > self.max_pending_sends_seen) self.max_pending_sends_seen = self.pending_sends;
            if (!self.reap_after_first_poll) {
                // Deliver immediately into RX queue.
                const rslot = self.rq[self.rq_head % RECV_POOL];
                self.rq_head += 1;
                self.posted -= 1;
                @memset(std.mem.bytesAsSlice(u16, self.recv_pool[rslot].data[0..wire_bytes]), f32ToBf16(2.0));
                self.cq[(self.cq_head + self.arrived_len) % RECV_POOL] = .{ .slot = @intCast(rslot), .byte_len = @intCast(wire_bytes) };
                self.arrived_len += 1;
            }
        }
        pub fn pollEvents(self: *@This(), send_buf_done: ?*[PIPELINE]usize) !usize {
            if (self.failure.isFailed()) return error.JacclPeerFailed;
            var n: usize = 0;
            if (!self.defer_send_completions and self.deferred_len > 0) {
                for (self.deferred_slots[0..self.deferred_len]) |s| {
                    if (send_buf_done) |d| d[s] += 1;
                }
                n = self.deferred_len;
                self.pending_sends -|= n;
                self.deferred_len = 0;
            }
            if (self.reap_after_first_poll and self.arrived_len == 0 and self.posted > 0) {
                const rslot = self.rq[self.rq_head % RECV_POOL];
                self.rq_head += 1;
                self.posted -= 1;
                @memset(std.mem.bytesAsSlice(u16, self.recv_pool[rslot].data[0..wire_bytes]), f32ToBf16(2.0));
                self.cq[(self.cq_head + self.arrived_len) % RECV_POOL] = .{ .slot = @intCast(rslot), .byte_len = @intCast(wire_bytes) };
                self.arrived_len += 1;
                n += 1;
            }
            return n;
        }
        pub fn popArrived(self: *@This()) ?ArrivedRecv {
            if (self.arrived_len == 0) return null;
            self.pop_count += 1;
            const item = self.cq[self.cq_head % RECV_POOL];
            self.cq_head += 1;
            self.arrived_len -= 1;
            if (self.bad_arrived_on_pop) |n| if (self.pop_count == n) return self.bad_arrived;
            return item;
        }
    };

    // Case 1: Mid-collective reap zeroes pending[0] after initial frames; posting frames 2..7 (K = 8) must
    // re-stamp bucket[0] = 1 so drainFixedSlotWith drains remaining frames! Also verifies ReadySignal fires
    // after 7 reposts and before the 8th (final) repost.
    {
        var rx: [2][RECV_POOL][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
        var tx_mem: [max_frames * wire_bytes]u8 align(16) = @splat(0);
        var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = tx_mem.len };
        var failure: FailureState = .{};
        var rdma_val: std.atomic.Value(u32) = .init(0);
        var peers: [2]TrackPeer = undefined;
        var fp: [2]FixedPeer = undefined;
        for (0..2) |p| {
            peers[p] = .{
                .failure = &failure,
                .ready_ptr = &rdma_val,
                .reap_after_first_poll = true,
                .recv_pool = .{
                    .{ .data = &rx[p][0], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][1], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][2], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][3], .num_bytes = wire_bytes },
                },
            };
            fp[p] = FixedPeer.from(TrackPeer, &peers[p]);
        }
        var tracker: FixedSendTracker = .{};
        var sig: ReadySignal = .{ .ptr = &rdma_val, .value = 19 };
        var input: [max_frames * (wire_bytes / 2)]u16 = @splat(f32ToBf16(1.5));
        var out: [max_frames * (wire_bytes / 2)]u16 = @splat(0);
        try mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx, 0, 1, &tracker, &sig, std.mem.sliceAsBytes(&input), @ptrCast(&out));
        try t.expect(sig.signalled);
        try t.expectEqual(@as(u32, 19), rdma_val.load(.acquire));
        try t.expectEqual(@as(usize, max_frames - 1), peers[1].reposts_before_ready);
        try t.expectEqual(@as(usize, 1), peers[1].reposts_after_ready);
        try t.expectEqual(@as(usize, 4), peers[1].posted);
        for (out) |v| try t.expectEqual(f32ToBf16(3.5), v);

        // Drain any remaining sends via drainFixedSlotWith; tracker must stay synchronized with peer.pending_sends.
        const buckets: [2]?[]const FixedPeer = .{ null, &fp };
        try drainFixedSlotWith(&tracker, &buckets, 0, 0);
        try t.expectEqual(@as(usize, 0), tracker.pending[0]);
        try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
        try t.expectEqual(@as(usize, 0), peers[1].pending_sends);
    }

    // Case 1b: Back-to-back K = 8 collectives rotating across both PIPELINE slots (0 -> 1) with all TX
    // completions deferred peaks at exactly 2 * 8 = 16 pending sends <= MAX_SEND_WR (32) and drains cleanly.
    {
        var rx: [2][RECV_POOL][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
        var tx_mem: [PIPELINE][max_frames * wire_bytes]u8 align(16) = @splat(@splat(0));
        var tx_bufs = [PIPELINE]SharedBuffer{
            .{ .data = &tx_mem[0], .num_bytes = tx_mem[0].len },
            .{ .data = &tx_mem[1], .num_bytes = tx_mem[1].len },
        };
        var failure: FailureState = .{};
        var peers: [2]TrackPeer = undefined;
        var fp: [2]FixedPeer = undefined;
        for (0..2) |p| {
            peers[p] = .{
                .failure = &failure,
                .defer_send_completions = true,
                .recv_pool = .{
                    .{ .data = &rx[p][0], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][1], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][2], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][3], .num_bytes = wire_bytes },
                },
            };
            fp[p] = FixedPeer.from(TrackPeer, &peers[p]);
        }
        var tracker: FixedSendTracker = .{};
        var input: [max_frames * (wire_bytes / 2)]u16 = @splat(f32ToBf16(1.5));
        var out: [max_frames * (wire_bytes / 2)]u16 = @splat(0);
        try mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx_bufs[0], 0, 1, &tracker, null, std.mem.sliceAsBytes(&input), @ptrCast(&out));
        try mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx_bufs[1], 1, 1, &tracker, null, std.mem.sliceAsBytes(&input), @ptrCast(&out));
        try t.expectEqual(@as(usize, 8), tracker.pending[0]);
        try t.expectEqual(@as(usize, 8), tracker.pending[1]);
        try t.expectEqual(@as(usize, 16), peers[1].pending_sends);
        try t.expectEqual(@as(usize, 16), peers[1].max_pending_sends_seen);
        try t.expect(peers[1].max_pending_sends_seen <= sut.MAX_SEND_WR);

        peers[1].defer_send_completions = false;
        const buckets: [2]?[]const FixedPeer = .{ null, &fp };
        try drainAllFixedSendsWith(&tracker, &buckets, 0);
        try t.expectEqual(@as(usize, 0), tracker.pending[0]);
        try t.expectEqual(@as(usize, 0), tracker.pending[1]);
        try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
        try t.expectEqual(@as(?usize, null), tracker.bucket[1]);
        try t.expectEqual(@as(usize, 0), peers[1].pending_sends);
    }

    // Case 2: Mid-chunk send failure (frame 5 in K = 8), invalid arrived slot (>= 4 on pop 6), and
    // post-ready recv failure (8th repost) all drain pending sends, clear bucket tracker, and latch failure.
    const FaultCase = struct {
        fail_send: ?usize = null,
        fail_recv: ?usize = null,
        bad_pop: ?usize = null,
        want_err: anyerror,
        expect_sig: bool = false,
    };
    const faults = [_]FaultCase{
        .{ .fail_send = 5, .want_err = error.JacclPostSendFailed },
        .{ .bad_pop = 6, .want_err = error.JacclUnexpectedFixedSum },
        .{ .fail_recv = max_frames, .want_err = error.JacclPostRecvFailed, .expect_sig = true },
    };
    for (faults) |fc| {
        var rx: [2][RECV_POOL][wire_bytes]u8 align(16) = @splat(@splat(@splat(0)));
        var tx_mem: [max_frames * wire_bytes]u8 align(16) = @splat(0);
        var tx: SharedBuffer = .{ .data = &tx_mem, .num_bytes = tx_mem.len };
        var failure: FailureState = .{};
        var rdma_val: std.atomic.Value(u32) = .init(0);
        var peers: [2]TrackPeer = undefined;
        var fp: [2]FixedPeer = undefined;
        for (0..2) |p| {
            peers[p] = .{
                .failure = &failure,
                .ready_ptr = &rdma_val,
                .fail_send_on_post = fc.fail_send,
                .fail_recv_on_repost = fc.fail_recv,
                .bad_arrived_on_pop = fc.bad_pop,
                .recv_pool = .{
                    .{ .data = &rx[p][0], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][1], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][2], .num_bytes = wire_bytes },
                    .{ .data = &rx[p][3], .num_bytes = wire_bytes },
                },
            };
            fp[p] = FixedPeer.from(TrackPeer, &peers[p]);
        }
        var tracker: FixedSendTracker = .{};
        var sig: ReadySignal = .{ .ptr = &rdma_val, .value = 77 };
        var input: [max_frames * (wire_bytes / 2)]u16 = @splat(f32ToBf16(1.0));
        var out: [max_frames * (wire_bytes / 2)]u16 = @splat(0);
        try expectError(fc.want_err, mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx, 0, 1, &tracker, &sig, std.mem.sliceAsBytes(&input), @ptrCast(&out)));
        try t.expect(failure.isFailed());
        try t.expectEqual(fc.expect_sig, sig.signalled);
        try t.expectEqual(@as(usize, 0), tracker.pending[0]);
        try t.expectEqual(@as(?usize, null), tracker.bucket[0]);
        try t.expectEqual(@as(usize, 0), peers[1].pending_sends);
        // Subsequent call fails fast with JacclPeerFailed.
        try expectError(error.JacclPeerFailed, mesh_fixed.sumFixedChunked(.bf16, &fp, 0, wire_bytes, depth, &tx, 0, 1, &tracker, null, std.mem.sliceAsBytes(&input), @ptrCast(&out)));
    }
}

test "side_channel: isValidRing rejects off-ring chords and diagonal self-loops" {
    const t = std.testing;
    const valid_ring4 =
        \\[[null, "rdma_en2", null, "rdma_en5"],
        \\ ["rdma_en2", null, "rdma_en3", null],
        \\ [null, "rdma_en3", null, "rdma_en4"],
        \\ ["rdma_en5", null, "rdma_en4", null]]
    ;
    var ok = try parseDevicesJson(t.allocator, valid_ring4);
    defer ok.deinit();
    for (0..4) |r| try t.expect(ok.isValidRing(r));

    const chord_ring4 =
        \\[[null, "rdma_en2", "rdma_en4", "rdma_en5"],
        \\ ["rdma_en2", null, "rdma_en3", null],
        \\ ["rdma_en4", "rdma_en3", null, "rdma_en4"],
        \\ ["rdma_en5", null, "rdma_en4", null]]
    ;
    var chord = try parseDevicesJson(t.allocator, chord_ring4);
    defer chord.deinit();
    try t.expect(!chord.isValidRing(0));

    // Inject a direct diagonal self-loop bypassing JSON validation.
    const self_name = try ok.allocator.dupe(u8, "loop");
    const self_cell = try ok.allocator.alloc([]const u8, 1);
    self_cell[0] = self_name;
    ok.allocator.free(ok.cells[0]);
    ok.cells[0] = self_cell;
    try t.expect(!ok.isValidRing(0));
}

test "side_channel: coordinator drops silent, invalid, and duplicate peers and honors cancel" {
    const t = std.testing;
    const pickPort = struct {
        fn run() !u16 {
            const s = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            if (s < 0) return error.SocketFailed;
            defer _ = c.close(s);
            var a: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            a.sin_len = @sizeOf(c.struct_sockaddr_in);
            a.sin_family = c.AF_INET;
            a.sin_port = 0;
            a.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
            if (c.bind(s, @ptrCast(&a), @sizeOf(c.struct_sockaddr_in)) != 0) return error.BindFailed;
            var len: c.socklen_t = @sizeOf(c.struct_sockaddr_in);
            if (c.getsockname(s, @ptrCast(&a), &len) != 0) return error.GetsocknameFailed;
            return std.mem.bigToNative(u16, a.sin_port);
        }
    };
    const connectLocal = struct {
        fn run(port: u16) !c_int {
            const s = c.socket(c.AF_INET, c.SOCK_STREAM, 0);
            if (s < 0) return error.SocketFailed;
            errdefer _ = c.close(s);
            var a: c.struct_sockaddr_in = std.mem.zeroes(c.struct_sockaddr_in);
            a.sin_len = @sizeOf(c.struct_sockaddr_in);
            a.sin_family = c.AF_INET;
            a.sin_port = std.mem.nativeToBig(u16, port);
            a.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7f000001);
            if (c.connect(s, @ptrCast(&a), @sizeOf(c.struct_sockaddr_in)) != 0) return error.ConnectFailed;
            return s;
        }
    };
    const Ready = struct {
        ready: std.atomic.Value(bool) = .init(false),
        fn onReady(ctx: *anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.ready.store(true, .release);
        }
    };
    const Coord = struct {
        addr: []const u8,
        timeout_ms: i64,
        cancel: ?*const std.atomic.Value(bool),
        ready: *Ready,
        result: ?anyerror = null,
        sc: ?TcpSideChannel = null,
        fn run(self: *@This()) void {
            self.sc = TcpSideChannel.initWithOptions(t.allocator, 0, 3, self.addr, self.timeout_ms, .{
                .cancel = self.cancel,
                .listening = .{ .ctx = self.ready, .ready = Ready.onReady },
            }) catch |err| {
                self.result = err;
                return;
            };
        }
    };

    // Stray silent, invalid-rank, and duplicate-rank clients must not abort formation.
    const port = try pickPort.run();
    var addr_buf: [32]u8 = undefined;
    const addr = try std.fmt.bufPrint(&addr_buf, "127.0.0.1:{d}", .{port});
    var ready: Ready = .{};
    var coord: Coord = .{ .addr = addr, .timeout_ms = 6000, .cancel = null, .ready = &ready };
    const th = try std.Thread.spawn(.{}, Coord.run, .{&coord});
    while (!ready.ready.load(.acquire)) sut.sleepMs(5);

    const silent = try connectLocal.run(port);
    defer _ = c.close(silent);
    const bad = try connectLocal.run(port);
    defer _ = c.close(bad);
    var bad_rank: i32 = 99;
    _ = c.send(bad, std.mem.asBytes(&bad_rank).ptr, @sizeOf(i32), 0);

    const p1 = try connectLocal.run(port);
    defer _ = c.close(p1);
    var r1: i32 = 1;
    _ = c.send(p1, std.mem.asBytes(&r1).ptr, @sizeOf(i32), 0);

    const dup = try connectLocal.run(port);
    defer _ = c.close(dup);
    _ = c.send(dup, std.mem.asBytes(&r1).ptr, @sizeOf(i32), 0);

    const p2 = try connectLocal.run(port);
    defer _ = c.close(p2);
    var r2: i32 = 2;
    _ = c.send(p2, std.mem.asBytes(&r2).ptr, @sizeOf(i32), 0);

    th.join();
    try t.expectEqual(@as(?anyerror, null), coord.result);
    var sc = coord.sc.?;
    defer sc.deinit();

    // Cancel aborts waiting on a silent peer well before timeout.
    const port2 = try pickPort.run();
    const addr2 = try std.fmt.bufPrint(&addr_buf, "127.0.0.1:{d}", .{port2});
    var cancel: std.atomic.Value(bool) = .init(false);
    var ready2: Ready = .{};
    var coord2: Coord = .{ .addr = addr2, .timeout_ms = 10_000, .cancel = &cancel, .ready = &ready2 };
    const th2 = try std.Thread.spawn(.{}, Coord.run, .{&coord2});
    while (!ready2.ready.load(.acquire)) sut.sleepMs(5);
    const silent2 = try connectLocal.run(port2);
    defer _ = c.close(silent2);
    sut.sleepMs(30);
    cancel.store(true, .release);
    th2.join();
    try t.expectEqual(@as(?anyerror, error.JacclCancelled), coord2.result);
}
