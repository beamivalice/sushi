//! Leaf warm/chunk billing helpers (`warmRequestBill`, `resolveWarmChunk`, `ArenaAt`,
//! `LedgerChoice`, `refuseStaticChunkBeforePlans`, `fixStaticPrefillChunk`) split out of
//! `src/billing/root.zig` so `cooler_warm.zig`, `model_load/cooler_lifecycle.zig`, and
//! architecture units never pull `scheduler/*` or `server_state.zig`.
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const model_mod = @import("../model.zig");
const log = @import("../log.zig");
const bills_policy = @import("policy.zig");
const bills_ledger = @import("ledger_plan.zig");

/// What the served warm's request (`cooler_warm`) needs at `chunk`: the static-bill ledger's
/// pre-load bill when on the ledger, or the off-ledger MLX estimator otherwise.
pub fn warmRequestBill(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, mtp_on: bool) u64 {
    return bills_ledger.ledgerWarmRequestBill(config, kv_bits, chunk) orelse
        bills_ledger.offLedgerWarmRequestBill(config, kv_bits, chunk, mtp_on);
}

pub const WarmChunkPick = struct {
    chunk: u32,
    headroom: u64,
    floor_peak: u64,
};

/// Resolves the warm prefill chunk for `cooler_warm`: a static-bill load uses the chunk fixed on
/// its ledger (`static_prefill_chunk`) without touching the legacy MLX estimator; off-ledger loads
/// pick the widest ladder rung up to `top` that fits live headroom.
pub fn resolveWarmChunk(config: *const model_mod.ModelConfig, kv_bits: u64, top: u32) WarmChunkPick {
    if (config.static_prefill_chunk != 0) {
        return .{ .chunk = config.static_prefill_chunk, .headroom = 0, .floor_peak = 0 };
    }
    const headroom = bills_policy.headroomNow(config, 0).bound();
    const chunk = bills_policy.warmChunkAdmitted(config, kv_bits, top, headroom);
    const floor = bills_policy.PREFILL_CHUNK_LADDER[bills_policy.PREFILL_CHUNK_LADDER.len - 1];
    const floor_peak = if (chunk == 0) bills_policy.warmChunkPeakBytes(config, kv_bits, floor) else 0;
    return .{ .chunk = chunk, .headroom = headroom, .floor_peak = floor_peak };
}

/// The arena a load on the ledger holds with prefill chunks of a candidate's rows, measured from its recorded plans and
/// the region the chunk asks (D98, `arch/cooler.zig` `planArena`).
pub const ArenaAt = struct {
    ctx: *anyopaque,
    at: *const fn (ctx: *anyopaque, chunk: u32) anyerror!u64,

    pub fn of(a: ArenaAt, chunk: u32) anyerror!u64 {
        return a.at(a.ctx, chunk);
    }
};

/// A load on the ledger's choice: the room it is made in (`static_bill.open`) and its arena at each candidate.
/// `kv_slab`: the SSD KV-offload slab pool the load will hold (`kv_offload` pinned-tail + LRU frames) when it is not yet
/// in `room`'s `held` count; deducted once, whatever the chunk, so the choice stays monotonic in `room`.
pub const LedgerChoice = struct { room: u64, arena: ArenaAt, kv_slab: u64 = 0 };

/// A static-bill load whose room holds no chunk even with no arena is refused by name before it records its plans
/// (`refusedBeforePlans`); any other load goes on to record them.
pub fn refuseStaticChunkBeforePlans(config: *const model_mod.ModelConfig, room: u64) anyerror!void {
    var buf: [256]u8 = undefined;
    const b = switch (bills_ledger.prefillChunkBounds(&buf, config)) {
        .bounds => |b| b,
        .refused => return,
    };
    const r = try bills_ledger.refusedBeforePlans(config, b, room) orelse return;
    log.err("{s}\n", .{bills_ledger.staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .at_least)});
    return error.PrefillChunkDoesNotFit;
}

/// Formats the `[prefill]` load line for `fixStaticPrefillChunk`, appending the interleave width and (on a
/// streamed load that landed below `b.max`) the reduced slot count that would fit the next wider rung (#1156).
pub fn staticPrefillChunkLoadLine(
    buf: []u8,
    chunk: u32,
    b: bills_ledger.ChunkBounds,
    beside: u32,
    hint: ?bills_ledger.StreamedWiderHint,
) []const u8 {
    const max_note = if (!b.max_given) ", the default; --prefill-chunk-max sets it" else "";
    var hint_buf: [64]u8 = undefined;
    const hint_note: []const u8 = if (hint) |h|
        std.fmt.bufPrint(&hint_buf, "; {d} would fit with {d} slots/layer", .{ h.wider_chunk, h.fits_slots }) catch ""
    else
        "";
    if (beside != 0 and beside < chunk)
        return std.fmt.bufPrint(buf, "[prefill] chunk {d} fixed at load (min {d}, max {d}{s}{s}), {d} beside a decoding request", .{ chunk, b.min, b.max, max_note, hint_note, beside }) catch "[prefill] chunk fixed at load"
    else
        return std.fmt.bufPrint(buf, "[prefill] chunk {d} fixed at load (min {d}, max {d}{s}{s})", .{ chunk, b.min, b.max, max_note, hint_note }) catch "[prefill] chunk fixed at load";
}

/// Fixes a static-bill load's prefill chunk once, before its warm (D4): every prefill then runs chunks of it, and
/// nothing re-sizes it. `ledger` is the load's (`static_bill.open`): the chunk is chosen on it, and a static-bill load
/// with none (it does not warm) is refused by name. 0 for a load off the static bill.
pub fn fixStaticPrefillChunk(config: *model_mod.ModelConfig, ledger: ?LedgerChoice) anyerror!u32 {
    if (!bills_ledger.ledgerArch(config) or arch_config.staticChunkMax(config) == 0) return 0;
    var buf: [256]u8 = undefined;
    const b = switch (bills_ledger.prefillChunkBounds(&buf, config)) {
        .refused => |line| {
            log.err("{s}\n", .{line});
            return error.LaunchFlagUnsupported;
        },
        .bounds => |b| b,
    };
    // The ledger a load joins at its warm prices the chunk: a load that does not warm has none to fix it on.
    const l = ledger orelse {
        log.err("[prefill] this model fixes its prefill chunk on the ledger a load joins at its warm, and this load does not warm\n", .{});
        return error.StaticBillLoadDoesNotWarm;
    };
    const decision = try bills_ledger.chooseLedgerPrefillChunkDetailed(config, b, l);
    switch (decision.choice) {
        .chunk => |c| {
            config.static_prefill_chunk = c;
            config.pinned_prefill_chunk = c;
            config.tail_alias_wide_arena = decision.tail_alias;
            const beside = bills_ledger.fixInterleaveChunk(config, c);
            const hint = bills_ledger.streamedWiderChunkHint(config, b, c, l) catch null;
            var line_buf: [320]u8 = undefined;
            log.info("{s}\n", .{staticPrefillChunkLoadLine(&line_buf, c, b, beside, hint)});
            return c;
        },
        .refused => |r| {
            log.err("{s}\n", .{bills_ledger.staticChunkRefusalLine(&buf, r.min, r.needed, r.free, r.context, .measured)});
            return error.PrefillChunkDoesNotFit;
        },
    }
}
