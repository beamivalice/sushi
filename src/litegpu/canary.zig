//! Canary OOB guard and hard GPU buffer budget enforcement for `litegpu-test`.
//!
//! Every output `MTLBuffer` wraps its payload with a 64-byte leading canary zone
//! (`0xDEADBEEF` words) and a 64-byte trailing canary zone (`0xA5A55A5A` words)
//! placed immediately at `64 + payload_bytes` (no tail rounding), so even a
//! 1-byte write before offset 0 or past `payload_bytes` trips verification.
const std = @import("std");
const metal = @import("../metal.zig");
const expectError = @import("../test_expect.zig").expectError;

/// 64 bytes keeps the payload offset 64-byte aligned for all Metal vectorized
/// loads/stores (`float4`/`uint4`/`half4`) on both Metal 3 and Metal 4.
pub const guard_bytes: usize = 64;
pub const leading_word: u32 = 0xDEADBEEF;
pub const trailing_word: u32 = 0xA5A55A5A;
pub const poison_byte: u8 = 0xCD;

/// Hard default total GPU buffer cap across all live allocations (32 MiB).
pub const default_gpu_cap_bytes: usize = 32 * 1024 * 1024;

pub const CanarySide = enum { leading, trailing };

pub const CanaryViolation = struct {
    side: CanarySide,
    /// Byte distance outside the payload: for `leading`, distance before offset 0 (1..64);
    /// for `trailing`, 0-based byte offset past `payload_bytes` (0..63).
    oob_offset: usize,
    raw_offset: usize,
    expected: u8,
    actual: u8,
};

pub const GuardError = error{
    CanaryCorrupted,
    GpuBufferBudgetExceeded,
};

/// Pure byte-slice canary logic usable both on host unit tests and Metal shared buffers.
pub const CanaryRegion = struct {
    raw: []u8,
    payload_bytes: usize,

    pub fn totalBytes(payload_bytes: usize) usize {
        return guard_bytes + payload_bytes + guard_bytes;
    }

    pub fn init(raw: []u8, payload_bytes: usize, poison_payload: bool) CanaryRegion {
        std.debug.assert(raw.len >= totalBytes(payload_bytes));
        fillPattern(raw[0..guard_bytes], leading_word);
        if (poison_payload) {
            @memset(raw[guard_bytes .. guard_bytes + payload_bytes], poison_byte);
        }
        fillPattern(raw[guard_bytes + payload_bytes .. guard_bytes + payload_bytes + guard_bytes], trailing_word);
        return .{ .raw = raw, .payload_bytes = payload_bytes };
    }

    pub fn payload(self: CanaryRegion) []u8 {
        return self.raw[guard_bytes .. guard_bytes + self.payload_bytes];
    }

    pub fn verify(self: CanaryRegion) ?CanaryViolation {
        const lead_bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, leading_word));
        for (0..guard_bytes) |i| {
            const want = lead_bytes[i & 3];
            const got = self.raw[i];
            if (got != want) {
                return .{
                    .side = .leading,
                    .oob_offset = guard_bytes - i,
                    .raw_offset = i,
                    .expected = want,
                    .actual = got,
                };
            }
        }
        const trail_start = guard_bytes + self.payload_bytes;
        const trail_bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, trailing_word));
        for (0..guard_bytes) |i| {
            const want = trail_bytes[i & 3];
            const got = self.raw[trail_start + i];
            if (got != want) {
                return .{
                    .side = .trailing,
                    .oob_offset = i,
                    .raw_offset = trail_start + i,
                    .expected = want,
                    .actual = got,
                };
            }
        }
        return null;
    }
};

fn fillPattern(dst: []u8, word: u32) void {
    const pat = std.mem.toBytes(std.mem.nativeToLittle(u32, word));
    for (dst, 0..) |*b, i| b.* = pat[i & 3];
}

/// Budget ledger accounting for all live GPU buffer bytes without touching Metal in host tests.
pub const BudgetTracker = struct {
    cap_bytes: usize = default_gpu_cap_bytes,
    live_bytes: usize = 0,
    peak_bytes: usize = 0,
    alloc_count: usize = 0,

    pub fn reserve(self: *BudgetTracker, bytes: usize) GuardError!void {
        const next = std.math.add(usize, self.live_bytes, bytes) catch return error.GpuBufferBudgetExceeded;
        if (next > self.cap_bytes) return error.GpuBufferBudgetExceeded;
        self.live_bytes = next;
        if (next > self.peak_bytes) self.peak_bytes = next;
        self.alloc_count += 1;
    }

    pub fn release(self: *BudgetTracker, bytes: usize) void {
        std.debug.assert(self.live_bytes >= bytes);
        self.live_bytes -= bytes;
    }
};

/// A Metal shared buffer whose payload sits between leading and trailing canary guards.
pub const GuardedBuffer = struct {
    buf: metal.Buffer,
    payload_bytes: usize,
    alloc_bytes: usize,
    guarded: bool,
    tracker: *BudgetTracker,

    pub fn offset(self: GuardedBuffer) usize {
        return if (self.guarded) guard_bytes else 0;
    }

    pub fn rawSlice(self: GuardedBuffer) []u8 {
        return self.buf.bytes()[0..self.alloc_bytes];
    }

    pub fn payloadBytes(self: GuardedBuffer) []u8 {
        const off = self.offset();
        return self.buf.bytes()[off .. off + self.payload_bytes];
    }

    pub fn payloadAs(self: GuardedBuffer, comptime T: type) []T {
        const raw = self.payloadBytes();
        std.debug.assert(raw.len % @sizeOf(T) == 0);
        return @alignCast(std.mem.bytesAsSlice(T, raw));
    }

    pub fn payloadConstAs(self: GuardedBuffer, comptime T: type) []const T {
        const raw = self.payloadBytes();
        std.debug.assert(raw.len % @sizeOf(T) == 0);
        return @alignCast(std.mem.bytesAsSlice(T, raw));
    }

    pub fn resetGuard(self: GuardedBuffer, poison_payload: bool) void {
        if (!self.guarded) return;
        _ = CanaryRegion.init(self.rawSlice(), self.payload_bytes, poison_payload);
    }

    pub fn verify(self: GuardedBuffer) ?CanaryViolation {
        if (!self.guarded) return null;
        const region: CanaryRegion = .{
            .raw = self.rawSlice(),
            .payload_bytes = self.payload_bytes,
        };
        return region.verify();
    }

    pub fn release(self: GuardedBuffer) void {
        self.buf.release();
        self.tracker.release(self.alloc_bytes);
    }
};

/// Allocates an input `MTLBuffer` (also canary-wrapped so stray writes to read-only inputs are caught).
pub fn allocInput(dev: *const metal.Device, tracker: *BudgetTracker, payload_bytes: usize) (metal.Error || GuardError)!GuardedBuffer {
    const total = CanaryRegion.totalBytes(payload_bytes);
    try tracker.reserve(total);
    errdefer tracker.release(total);
    const buf = try dev.alloc(total);
    _ = CanaryRegion.init(buf.bytes()[0..total], payload_bytes, false);
    @memset(buf.bytes()[guard_bytes .. guard_bytes + payload_bytes], 0);
    return .{
        .buf = buf,
        .payload_bytes = payload_bytes,
        .alloc_bytes = total,
        .guarded = true,
        .tracker = tracker,
    };
}

/// Allocates a guarded output `MTLBuffer` with leading + trailing canaries and poisoned payload.
pub fn allocOutput(dev: *const metal.Device, tracker: *BudgetTracker, payload_bytes: usize) (metal.Error || GuardError)!GuardedBuffer {
    const total = CanaryRegion.totalBytes(payload_bytes);
    try tracker.reserve(total);
    errdefer tracker.release(total);
    const buf = try dev.alloc(total);
    _ = CanaryRegion.init(buf.bytes()[0..total], payload_bytes, true);
    return .{
        .buf = buf,
        .payload_bytes = payload_bytes,
        .alloc_bytes = total,
        .guarded = true,
        .tracker = tracker,
    };
}

test "litegpu canary guard catches 1-byte leading and trailing OOB writes even on unaligned payloads" {
    const t = std.testing;
    const payload_len: usize = 17; // odd byte length to verify zero tail padding hides OOB writes
    var backing: [CanaryRegion.totalBytes(payload_len)]u8 = undefined;

    const region = CanaryRegion.init(&backing, payload_len, true);
    try t.expect(region.verify() == null);
    for (region.payload()) |b| try t.expectEqual(poison_byte, b);

    // Legal writes over the full payload must keep both canary zones intact.
    for (region.payload(), 0..) |*b, i| b.* = @truncate(i ^ 0x33);
    try t.expect(region.verify() == null);

    // 1-byte write immediately before payload (byte 63) triggers leading violation at distance 1.
    const orig_lead = backing[guard_bytes - 1];
    backing[guard_bytes - 1] ^= 0x01;
    const v_lead = region.verify() orelse return error.TestUnexpectedResult;
    try t.expectEqual(CanarySide.leading, v_lead.side);
    try t.expectEqual(@as(usize, 1), v_lead.oob_offset);
    try t.expectEqual(guard_bytes - 1, v_lead.raw_offset);
    try t.expectEqual(orig_lead, v_lead.expected);
    try t.expectEqual(orig_lead ^ 0x01, v_lead.actual);
    backing[guard_bytes - 1] = orig_lead;
    try t.expect(region.verify() == null);

    // 1-byte write immediately after payload (byte 64 + 17) triggers trailing violation at offset 0.
    const trail_pos = guard_bytes + payload_len;
    const orig_trail = backing[trail_pos];
    backing[trail_pos] ^= 0x80;
    const v_trail = region.verify() orelse return error.TestUnexpectedResult;
    try t.expectEqual(CanarySide.trailing, v_trail.side);
    try t.expectEqual(@as(usize, 0), v_trail.oob_offset);
    try t.expectEqual(trail_pos, v_trail.raw_offset);
    try t.expectEqual(orig_trail, v_trail.expected);
    try t.expectEqual(orig_trail ^ 0x80, v_trail.actual);
}

test "litegpu buffer budget tracker enforces hard 32 MiB cap and reclaims on release" {
    const t = std.testing;
    var tracker: BudgetTracker = .{ .cap_bytes = 1024 };
    try tracker.reserve(600);
    try t.expectEqual(@as(usize, 600), tracker.live_bytes);
    try t.expectEqual(@as(usize, 600), tracker.peak_bytes);
    try expectError(error.GpuBufferBudgetExceeded, tracker.reserve(500));
    try t.expectEqual(@as(usize, 600), tracker.live_bytes);
    tracker.release(200);
    try tracker.reserve(500);
    try t.expectEqual(@as(usize, 900), tracker.live_bytes);
    try t.expectEqual(@as(usize, 900), tracker.peak_bytes);
    tracker.release(900);
    try t.expectEqual(@as(usize, 0), tracker.live_bytes);
    try t.expectEqual(@as(usize, 900), tracker.peak_bytes);
}
