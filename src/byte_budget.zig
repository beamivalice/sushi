//! What one message read off the wire may cost, for the chunked request reader and the WebSocket reader alike: its
//! decoded payload against `payload_cap` (a message of exactly the cap is read, in pieces of any size: a piece's own
//! minimal framing rides free with the bytes it carries), and framing that carries nothing (chunk extensions and
//! padding, the last chunk and trailers, empty fragments) against a fixed allowance, so it cannot run on.
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;

pub const ByteBudget = struct {
    payload_cap: usize,
    payload: usize = 0,
    idle: usize = 0,

    /// Framing that carries no payload a message may hold: a client sends none or a few bytes of it (a last chunk, a
    /// trailer, an empty final fragment); 8 KiB is the trailer room the chunked reader always allowed.
    pub const idle_framing_cap: usize = 8 * 1024;

    pub fn init(payload_cap: usize) ByteBudget {
        return .{ .payload_cap = payload_cap };
    }

    pub const Error = error{
        /// The payload is over the cap.
        TooLarge,
        /// Framing that carries nothing is over `idle_framing_cap`.
        FramingOverAllowance,
    };

    /// Charges `payload` decoded bytes and `idle` framing bytes that carried none.
    /// Uses remaining-allowance comparison (`Admission.wire_shortcut`) so a cap at `maxInt(usize)`
    /// cannot be bypassed by saturation (`Admission.wire_overflow`), while preserving both counter
    /// updates and payload-first error precedence (`Admission.wire_priority`).
    pub fn take(b: *ByteBudget, payload: usize, idle: usize) Error!void {
        const payload_over = b.payload > b.payload_cap or payload > b.payload_cap - b.payload;
        const idle_over = b.idle > idle_framing_cap or idle > idle_framing_cap - b.idle;
        b.payload +|= payload;
        b.idle +|= idle;
        if (payload_over) return error.TooLarge;
        if (idle_over) return error.FramingOverAllowance;
    }
};

test "ByteBudget: a payload of exactly the cap is taken, a byte more is not, and idle framing has its own allowance" {
    var b = ByteBudget.init(8);
    try b.take(8, 0);
    try expectError(error.TooLarge, b.take(1, 0));
    var c = ByteBudget.init(8);
    try c.take(0, ByteBudget.idle_framing_cap);
    try expectError(error.FramingOverAllowance, c.take(0, 1));
}

test "ByteBudget: wire_shortcut guards maxInt(usize) cap and preserves counter updates and precedence (proof/sched-batch/Admission.lean)" {
    // `Admission.wire_overflow` / `Admission.wire_shortcut`: saturating add must not pass cap = maxInt(usize).
    const top = std.math.maxInt(usize);
    var b = ByteBudget.init(top);
    try b.take(top, ByteBudget.idle_framing_cap);
    try b.take(0, 0);
    try expectError(error.TooLarge, b.take(1, 0));
    try std.testing.expectEqual(top, b.payload);
    try expectError(error.FramingOverAllowance, b.take(0, 1));

    // `Admission.wire_priority`: payload error beats framing error while both counters still update.
    var p = ByteBudget.init(8);
    try p.take(8, ByteBudget.idle_framing_cap);
    try expectError(error.TooLarge, p.take(1, 1));
    try std.testing.expectEqual(@as(usize, 9), p.payload);
    try std.testing.expectEqual(ByteBudget.idle_framing_cap + 1, p.idle);
}
