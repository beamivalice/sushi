//! Transfer a committed, parked Cooler conversation. Attach builds a separate
//! state and live record, then publishes both together on the inference thread.
const std = @import("std");
const transfer = @import("../cache_transfer.zig");
const Loaded = @import("../model_registry.zig").LoadedModel;
const handle = @import("../arch/handle.zig");
const ds = @import("dsv41_state.zig");
const model = @import("dsv41_model.zig");
const prefix = @import("dsv41_prefix.zig");
const snapshot = @import("dsv41_snapshot.zig");
const store = @import("dsv41_store.zig");
const ablation = @import("../ablation.zig");
const meta = @import("dsv41_transfer_meta.zig");
const Allocator = std.mem.Allocator;

fn tag(session: []const u8) [32]u8 {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(session, &hash, .{});
    return hash;
}

fn parked(m: *model.Model, i: usize) ?*?store.State {
    if (!m.serves_rows) return if (i == 0 and m.bound == null) &m.dec_state else null;
    if (i >= m.seats.len or m.seats[i].holder != null) return null;
    return &m.seats[i].req.state;
}

fn installPeak(lm: *Loaded, m: *model.Model, n: usize) !u64 {
    const terms = @import("dsv41_bill.zig").ledgerTerms(lm.config.?, 0, 1) orelse return error.UnsupportedModel;
    return terms.fixed +| terms.points +| m.cfg.stateReservedBytes(true, n) +| n *| 16;
}

fn isZeroTag(session_tag: [32]u8) bool {
    return std.mem.allEqual(u8, &session_tag, 0);
}

fn captureSeat(
    lm: *Loaded,
    m: *model.Model,
    base_id: transfer.Identity,
    live: anytype,
    st: *const store.State,
    a: Allocator,
    budget: transfer.Budget,
) !transfer.Snapshot {
    if (st.id != live.state_id or st.n == 0 or live.tokens.len != st.n) return error.NotFound;
    if (live.media_start != null or live.vision_key != 0 or st.extra_rings.len != 0) return error.UnsupportedModel;
    const peak = m.cfg.stateFixedBytes(m.dspark != null) +| m.cfg.stateReservedBytes(true, st.n) +| live.tokens.len * 4;
    const lease = try budget.reserve(peak *| 3 +| meta.size);
    errdefer lease.release();
    const was = model.ownBegin(m);
    defer model.ownEnd(m, was);
    const raw = try snapshot.packState(a, m, st, true);
    defer a.free(raw);
    const payload = try meta.encode(a, raw, live.has_tools, live.ablation);
    errdefer a.free(payload);
    var id = base_id;
    id.ablation_key = ablation.ablationCacheKey(live.ablation);
    const install_peak = try installPeak(lm, m, st.n);
    return .{
        .identity = id,
        .payload = payload,
        .ids = try a.dupe(u32, live.tokens),
        .lease = lease,
        .import_peak = install_peak +| payload.len +| live.tokens.len * 4 +| 256,
    };
}

pub fn capture(lm: *Loaded, a: Allocator, session: []const u8, budget: transfer.Budget) !transfer.Snapshot {
    const m = ds.modelOf(handle.trunk(lm.handle.?)) orelse return error.UnsupportedModel;
    const id = lm.config.?.cache_identity orelse return error.UnsupportedModel;
    const hc = if (lm.prefix_cache) |*cache| cache else return error.NotFound;
    const session_tag = tag(session);
    for (prefix.records(hc), 0..) |*live, i| {
        if (!live.ready or !std.mem.eql(u8, &session_tag, &live.session_tag)) continue;
        const at = parked(m, i) orelse continue;
        const st = if (at.*) |*state| state else continue;
        return captureSeat(lm, m, id, live, st, a, budget) catch |err| switch (err) {
            error.NotFound => continue,
            else => return err,
        };
    }
    return error.NotFound;
}

pub fn captureAllParked(lm: *Loaded, a: Allocator, budget: transfer.Budget) ![]transfer.ParkedCapture {
    const m = ds.modelOf(handle.trunk(lm.handle.?)) orelse return a.alloc(transfer.ParkedCapture, 0);
    const id = lm.config.?.cache_identity orelse return a.alloc(transfer.ParkedCapture, 0);
    const hc = if (lm.prefix_cache) |*cache| cache else return a.alloc(transfer.ParkedCapture, 0);
    var out: std.ArrayList(transfer.ParkedCapture) = .empty;
    errdefer {
        for (out.items) |item| {
            item.snapshot.lease.release();
            a.free(item.snapshot.ids);
            a.free(item.snapshot.payload);
        }
        out.deinit(a);
    }
    for (prefix.records(hc), 0..) |*live, i| {
        if (!live.ready or isZeroTag(live.session_tag)) continue;
        const at = parked(m, i) orelse continue;
        const st = if (at.*) |*state| state else continue;
        const snap = captureSeat(lm, m, id, live, st, a, budget) catch continue;
        try out.append(a, .{ .session_tag = live.session_tag, .snapshot = snap });
    }
    return out.toOwnedSlice(a);
}

pub fn attach(lm: *Loaded, session: []const u8, view: transfer.Decoded, budget: transfer.Budget, reg: ?*const ablation.Registry) !void {
    const m = ds.modelOf(handle.trunk(lm.handle.?)) orelse return error.UnsupportedModel;
    var id = lm.config.?.cache_identity orelse return error.UnsupportedModel;
    const hc = if (lm.prefix_cache) |*cache| cache else return error.CommitDeclined;
    const descriptor = try meta.decode(view.payload);
    const active = try descriptor.active(reg, m.cfg.dim, lm.config.?.config_sha256.?);
    id.ablation_key = ablation.ablationCacheKey(active);
    if (!std.meta.eql(view.identity, id)) return error.IdentityMismatch;
    const n = view.token_bytes.len / 4;
    if (n == 0 or n > lm.config.?.contextCap()) return error.InvalidEnvelope;
    const lease = try budget.reserve(try installPeak(lm, m, n));
    defer lease.release();
    const session_tag = tag(session);
    var idx: ?usize = null;
    var oldest: u64 = std.math.maxInt(u64);
    for (prefix.records(hc), 0..) |*live, i| {
        if (live.ready and std.mem.eql(u8, &session_tag, &live.session_tag)) return error.Duplicate;
        if (m.serves_rows and i < m.seats.len) {
            if (m.seats[i].holder) |h| if (std.mem.eql(u8, &session_tag, &h.session_tag)) return error.Duplicate;
        } else if (!m.serves_rows and i == 0) {
            if (m.bound) |b| if (std.mem.eql(u8, &session_tag, &b.session_tag)) return error.Duplicate;
        }
        const at = parked(m, i) orelse continue;
        const age = if (at.* != null and m.serves_rows) m.seats[i].used else 0;
        if (idx == null or age < oldest) {
            idx = i;
            oldest = age;
        }
    }
    const dest = idx orelse return error.CommitDeclined;
    const ids = try hc.allocator.alloc(u32, n);
    defer hc.allocator.free(ids);
    for (ids, 0..) |*token, i| {
        token.* = view.token(i);
        if (token.* >= m.cfg.vocab) return error.InvalidEnvelope;
    }
    var req: model.Request = .{ .session_tag = session_tag, .ablation = active };
    defer req.deinit();
    const was = model.ownBegin(m);
    defer model.ownEnd(m, was);
    var record: prefix.Live = .{};
    errdefer record.deinit(hc.allocator);
    {
        const lent = model.lend(m, &req);
        defer lent.end();
        snapshot.unpackRestoredState(m, n, n, ids, descriptor.rows) catch |err| return switch (err) {
            error.Dsv41CheckpointMismatch => error.InvalidEnvelope,
            else => err,
        };
        if (m.hash != null) for (req.state.?.hist.items, ids) |*h, t| {
            h.* = m.compressedId(t);
        };
        req.state.?.tp_sync_needed = true;
        try record.keepRestoredFromState(hc.allocator, m, n, null);
        try record.publish(hc.allocator, m, ids, descriptor.has_tools, 0, null);
        if (!record.ready) return error.OutOfMemory;
    }
    const target = if (m.serves_rows) &m.seats[dest].req.state else &m.dec_state;
    const previous = &prefix.records(hc)[dest];
    if (previous.ready and previous.ablation == null and target.* != null) {
        if (m.serves_rows) {
            const seat_lent = model.lend(m, &m.seats[dest].req);
            defer seat_lent.end();
            prefix.flushLiveDsv41(hc, m, "transfer");
        } else {
            prefix.flushLiveDsv41(hc, m, "transfer");
        }
    }
    previous.deinit(hc.allocator);
    if (target.*) |*old| old.deinit();
    target.* = req.state;
    req.state = null;
    previous.* = record;
    if (m.serves_rows) {
        m.seat_clock += 1;
        m.seats[dest].used = m.seat_clock;
        m.seats[dest].turn = .{};
    }
}
