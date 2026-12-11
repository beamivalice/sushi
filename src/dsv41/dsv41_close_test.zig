//! DeepSeek-V4.1 past its load's seal (docs/bill_redesign.md): the pool closes for the model's turns, so served
//! requests outside wide phases ask the pool nothing, reproduce plans-off tokens identically, and run cleanly against
//! the static ledger.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../mlx.zig");
const core = @import("../tensor/core.zig");
const contract = @import("../cooler_contract_test.zig");
const dsv41_contract = @import("dsv41_contract.zig");
const dsv41_state = @import("dsv41_state.zig");
const dsv41_sched = @import("dsv41_sched.zig");
const dsv41_model = @import("dsv41_model.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const static_bill = @import("../billing/static_bill.zig");
const sampler = @import("../sampler.zig");
const Generator = @import("../generate.zig").Generator;
const prefill_job = @import("../prefill_job.zig");
const Tokenizer = @import("../text/tokenizer.zig").Tokenizer;
const arch_handle = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");
const spec_dispatch = @import("../arch/spec_dispatch.zig");

const io = std.Io.Threaded.global_single_threaded.io();

const Said = struct {
    tokens: std.ArrayList(u32) = .empty,
    closed: u64 = 0,

    fn deinit(s: *Said) void {
        s.tokens.deinit(testing.allocator);
    }
};

fn generated(ld: *contract.Load, prompt: []const u32, n: u32, sampling: sampler.SamplingParams, opts: Generator.InitOptions, planned: bool) !Said {
    const a = testing.allocator;
    const m = dsv41_state.modelOf(ld.xfm).?;
    const saved = m.plans;
    if (!planned) m.plans = null;
    defer m.plans = saved;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    try testing.expectEqual(core.PoolGate.refuse, core.poolGate());
    const wide: ?core.Wide = if (planned) null else core.widePhase();
    defer if (wide) |w| w.end();
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    const own: ?dsv41_model.Lent = if (m.serves_rows and m.bound == null) dsv41_model.lendOwn(m) else null;
    defer if (own) |l| l.end();
    try ld.xfm.resetCache();
    if (dsv41_model.currentState(m) catch null) |st| {
        if (st.reach < prompt.len + n + 16) try dsv41_model.reserveNew(m, prompt.len + n + 16);
    } else try dsv41_model.reserveNew(m, prompt.len + n + 16);
    const before = core.stats().closed_asks;
    var out: Said = .{};
    errdefer out.deinit();
    var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, n, sampling, &.{}, opts);
    defer gen.deinit(a);
    if (opts.drafter_enabled) {
        while (try spec_dispatch.nextDrafterRound(&gen, a)) |r| {
            defer a.free(r.tokens);
            try out.tokens.appendSlice(a, r.tokens);
        }
    } else while (try gen.next(a)) |t| try out.tokens.append(a, t);
    out.closed = core.stats().closed_asks - before;
    return out;
}

fn expectSame(what: []const u8, want: *const Said, got: *const Said) !void {
    errdefer std.debug.print("dsv41 close: {s}: {d} tokens planned against {d}, {d} asks of the closed pool\n", .{ what, got.tokens.items.len, want.tokens.items.len, got.closed });
    try testing.expectEqualSlices(u32, want.tokens.items, got.tokens.items);
    try testing.expectEqual(@as(u64, 0), got.closed);
}

fn checkCloseFixture(env_name: [:0]const u8) !void {
    try mlx.requireGpu();
    const raw = std.c.getenv(env_name) orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const m = dsv41_state.modelOf(ld.xfm).?;
    try testing.expect(ld.config.static_ledger != null);
    try testing.expect(m.plans != null);
    try testing.expectEqual(core.PoolGate.refuse, ld.xfm.cooler_budget.gate);

    const Case = struct { what: []const u8, sampling: sampler.SamplingParams, opts: Generator.InitOptions = .{}, need_dspark: bool = false };
    const cases = [_]Case{
        .{ .what = "greedy", .sampling = .{ .temperature = 0 } },
        .{ .what = "sampled", .sampling = .{ .temperature = 0.8, .top_k = 40, .top_p = 0.9, .seed = 11 } },
        .{ .what = "penalties", .sampling = .{ .temperature = 0.8, .seed = 11, .repeat_penalty = 1.2, .presence_penalty = 0.4 } },
        .{ .what = "DSpark greedy", .sampling = .{ .temperature = 0 }, .opts = .{ .drafter_enabled = true }, .need_dspark = true },
        .{ .what = "DSpark sampled", .sampling = .{ .temperature = 0.8, .seed = 7 }, .opts = .{ .drafter_enabled = true }, .need_dspark = true },
    };
    const prompt = ids[0..@min(ids.len, 24)];
    for (cases) |c| {
        if (c.need_dspark and m.dspark == null) continue;
        var want = try generated(&ld, prompt, 12, c.sampling, c.opts, false);
        defer want.deinit();
        var got = try generated(&ld, prompt, 12, c.sampling, c.opts, true);
        defer got.deinit();
        try expectSame(c.what, &want, &got);
    }
}

/// Calls `visit` with every non-increasing split of up to `total` into `parts` parts of 1 to `most`.
fn eachSplit(parts: usize, total: usize, most: u32, buf: *[16]u32, at: usize, ctx: anytype) !void {
    if (at == parts) return ctx.visit(buf[0..parts]);
    const left = parts - at - 1;
    var w: u32 = @intCast(@min(@as(usize, most), total -| left));
    while (w >= 1) : (w -= 1) {
        buf[at] = w;
        try eachSplit(parts, total - w, w, buf, at + 1, ctx);
    }
}

test "dsv41 plans: the pipelines made for grouped DSpark ticks from the plans cover every way a tick splits the joined rows, keeps its blocks' rows and drafts, at each depth and at a load of few joined rows (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dsv41_plan = @import("dsv41_plan.zig");
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const m = dsv41_state.modelOf(ld.xfm).?;
    const p = m.plans orelse return error.SkipZigTest;
    if (m.dspark == null or p.joined < 3) return error.SkipZigTest;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();

    const store_mod = @import("dsv41_store.zig");
    const ProbeKey = struct {
        phase: dsv41_plan.Phase,
        want: @FieldType(dsv41_plan.Probe, "want"),
        draft_heads: @FieldType(dsv41_plan.Probe, "draft_heads"),
        rows: u16,
        keep: u16,
        n: usize,
        at: usize,
        ns_len: u8,
        len: u8,
        acc_len: u8,
        flags: u8,
        groups: [store_mod.max_joined_slots]u8 = @splat(0),
        accepteds: [store_mod.max_joined_slots]u8 = @splat(0),

        fn of(probe: dsv41_plan.Probe) ?@This() {
            if (probe.groups.len > store_mod.max_joined_slots or probe.accepteds.len > store_mod.max_joined_slots or probe.ns.len > std.math.maxInt(u8) or probe.rows > std.math.maxInt(u16) or probe.keep > std.math.maxInt(u16)) return null;
            const at: usize = if (probe.ns.len > 0) probe.ns[0] else 0;
            for (probe.ns) |x| if (x != at) return null;
            var k: @This() = .{
                .phase = probe.phase,
                .want = probe.want,
                .draft_heads = probe.draft_heads,
                .rows = @intCast(probe.rows),
                .keep = @intCast(probe.keep),
                .n = probe.n,
                .at = at,
                .ns_len = @intCast(probe.ns.len),
                .len = @intCast(probe.groups.len),
                .acc_len = @intCast(probe.accepteds.len),
                .flags = (@as(u8, @intFromBool(probe.verify))) |
                    (@as(u8, @intFromBool(probe.has_img)) << 1) |
                    (@as(u8, @intFromBool(probe.ced_skip)) << 2) |
                    (@as(u8, @intFromBool(probe.route_spec)) << 3) |
                    (@as(u8, @intFromBool(probe.lazy_head)) << 4) |
                    (@as(u8, @intFromBool(probe.lm_head_nax)) << 5) |
                    (@as(u8, @intFromBool(probe.draft_short)) << 6),
            };
            for (probe.groups, 0..) |g, i| {
                if (g > std.math.maxInt(u8)) return null;
                k.groups[i] = @intCast(g);
            }
            for (probe.accepteds, 0..) |acc, i| {
                if (acc > std.math.maxInt(u8)) return null;
                k.accepteds[i] = @intCast(acc);
            }
            return k;
        }
    };

    const DedupMake = struct {
        seen: *std.AutoHashMapUnmanaged(ProbeKey, void),

        pub fn run(self: @This(), model: *dsv41_model.Model, gpa: std.mem.Allocator, reach: usize, probe: dsv41_plan.Probe) !void {
            if (ProbeKey.of(probe)) |key| {
                const gop = try self.seen.getOrPut(gpa, key);
                if (gop.found_existing) return;
            }
            try (dsv41_plan.Make{}).run(model, gpa, reach, probe);
        }
    };

    const featKey = struct {
        fn pack(tag: u8, di: u8, a: usize, b: usize, c: usize) u64 {
            return (@as(u64, tag) << 40) | (@as(u64, di) << 32) |
                (@as(u64, @intCast(a)) << 20) | (@as(u64, @intCast(b)) << 10) | @as(u64, @intCast(c));
        }
    }.pack;

    var exact_seen: std.AutoHashMapUnmanaged(ProbeKey, void) = .empty;
    defer exact_seen.deinit(testing.allocator);
    const dedup_make: DedupMake = .{ .seen = &exact_seen };

    const Every = struct {
        ticks: dsv41_plan.GroupTicks,
        make: DedupMake,
        at: usize = 0,
        di: u8 = 0,
        drafting: bool = false,
        seen: usize = 0,
        fwd_feats: std.AutoHashMapUnmanaged(u64, void) = .empty,
        fin_feats: std.AutoHashMapUnmanaged(u64, void) = .empty,
        drf_feats: std.AutoHashMapUnmanaged(u64, void) = .empty,

        fn deinit(self: *@This()) void {
            self.fwd_feats.deinit(self.ticks.gpa);
            self.fin_feats.deinit(self.ticks.gpa);
            self.drf_feats.deinit(self.ticks.gpa);
        }

        fn markUnseen(map: *std.AutoHashMapUnmanaged(u64, void), gpa: std.mem.Allocator, feats: []const u64) !bool {
            var any_new = false;
            for (feats) |f| {
                if (!map.contains(f)) any_new = true;
            }
            if (!any_new) return false;
            for (feats) |f| try map.put(gpa, f, {});
            return true;
        }

        fn visit(self: *@This(), parts: []const u32) !void {
            const gpa = self.ticks.gpa;
            var total: usize = 0;
            for (parts) |w| total += w;
            if (self.drafting) {
                var feats: [64]u64 = undefined;
                var nf: usize = 0;
                feats[nf] = featKey(0, self.di, parts.len, total, 0);
                nf += 1;
                var wmask: u32 = 0;
                for (parts) |w| {
                    const bit = @as(u32, 1) << @intCast(w);
                    if ((wmask & bit) == 0) {
                        wmask |= bit;
                        feats[nf] = featKey(1, self.di, total, w, 0);
                        nf += 1;
                        feats[nf] = featKey(2, self.di, parts.len, w, 0);
                        nf += 1;
                    }
                }
                if (parts.len >= 2 and parts.len <= 8) {
                    for (0..parts[0]) |step| {
                        var na: usize = 0;
                        for (parts) |w| if (step < w) {
                            na += 1;
                        };
                        feats[nf] = featKey(3, self.di, step, na, 0);
                        nf += 1;
                    }
                }
                if (!try markUnseen(&self.drf_feats, gpa, feats[0..nf])) return;
                self.seen += 1;
                return self.ticks.drafts(parts, self.at, self.make);
            }
            // Non-increasing: the blocks lead. A tick with no block is a plain one.
            var k: usize = 0;
            while (k < parts.len and parts[k] >= 2) k += 1;
            if (k == 0) return;
            {
                var feats: [64]u64 = undefined;
                var nf: usize = 0;
                const plain = parts.len - k;
                feats[nf] = featKey(0, self.di, parts.len, total, 0);
                nf += 1;
                feats[nf] = featKey(1, self.di, parts.len, plain, 0);
                nf += 1;
                var wmask: u32 = 0;
                for (parts) |w| {
                    const bit = @as(u32, 1) << @intCast(w);
                    if ((wmask & bit) == 0) {
                        wmask |= bit;
                        feats[nf] = featKey(2, self.di, total, w, 0);
                        nf += 1;
                        feats[nf] = featKey(3, self.di, parts.len, w, 0);
                        nf += 1;
                    }
                }
                if (try markUnseen(&self.fwd_feats, gpa, feats[0..nf])) {
                    self.seen += 1;
                    try self.ticks.forward(parts, self.at, self.make);
                }
            }
            var accepteds: [16]usize = undefined;
            // Every block keeping up to the same count of drafts, then counts that differ by block.
            for (0..parts[0] + 2) |pattern| {
                var total_kept: usize = 0;
                var any_trimmed = false;
                var all_trimmed = true;
                for (accepteds[0..k], parts[0..k], 0..) |*acc, w, i| {
                    acc.* = if (pattern < parts[0]) @min(w - 1, pattern) else (i + pattern) % w;
                    const keep = acc.* + 1;
                    total_kept += keep;
                    if (keep < w) any_trimmed = true else all_trimmed = false;
                }
                var feats: [24]u64 = undefined;
                var nf: usize = 0;
                feats[nf] = featKey(0, self.di, k, total_kept, 0);
                nf += 1;
                feats[nf] = featKey(1, self.di, k, @intFromBool(any_trimmed), @intFromBool(all_trimmed));
                nf += 1;
                for (parts[0..k], accepteds[0..k]) |w, acc| {
                    const f = featKey(2, self.di, total_kept, w, acc + 1);
                    var dup = false;
                    for (feats[2..nf]) |prev| if (prev == f) {
                        dup = true;
                        break;
                    };
                    if (!dup) {
                        feats[nf] = f;
                        nf += 1;
                    }
                }
                if (try markUnseen(&self.fin_feats, gpa, feats[0..nf])) {
                    self.seen += 1;
                    try self.ticks.finish(parts[0..k], accepteds[0..k], self.at, self.make);
                }
            }
        }

        /// Every tick of `joined` rows: two requests up to one short of the rows, each a row or a block; and every
        /// count of drafting requests, each up to the draft a tick hands it.
        fn all(self: *@This(), joined: usize) !void {
            self.ticks.joined = joined;
            var buf: [16]u32 = undefined;
            for (self.ticks.depths(true), 0..) |depth, di| {
                self.at = depth orelse continue;
                self.di = @intCast(di);
                self.drafting = false;
                for (2..@min(joined, 17)) |n| try eachSplit(n, joined, @intCast(self.ticks.blockMax()), &buf, 0, self);
                self.drafting = true;
                for (1..@min(joined, 17)) |n| try eachSplit(n, joined, @intCast(self.ticks.draftMax(n)), &buf, 0, self);
            }
        }
    };
    var every: Every = .{ .ticks = .{ .m = m, .gpa = testing.allocator, .reach = p.reach, .joined = p.joined }, .make = dedup_make };
    defer every.deinit();
    core.dry_makes = true;
    defer core.dry_makes = false;
    // The fewest rows a streamed load joins, then the load's own: at each, what `covering` (which `makeGroupPipelines`
    // runs) made must cover both `widest` and every split in `every.all`.
    for ([_]usize{ 3, 4, 5, 6, 7, p.joined }) |joined| {
        if (joined > p.joined) continue;
        var pass: dsv41_plan.GroupTicks = .{ .m = m, .gpa = testing.allocator, .reach = p.reach, .joined = joined };
        try pass.covering(dedup_make);
        const made = core.pipelines;
        const seen = every.seen;
        try pass.widest(dedup_make);
        try every.all(joined);
        try testing.expect(every.seen > seen);
        errdefer std.debug.print("dsv41 plans: at {d} joined rows {d} ticks made {d} pipelines the load's pass left\n", .{ joined, every.seen - seen, core.pipelines - made });
        try testing.expectEqual(made, core.pipelines);
    }
}

test "dsv41 close: past the seal, served STQ text requests greedy, sampled, under penalties and in DSpark rounds ask the closed pool nothing and match plans-off tokens (DSV41_STQ_TINY)" {
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    try checkCloseFixture("DSV41_STQ_TINY");
}

test "dsv41 close: past the seal, served FP8/MXFP4 text requests ask the closed pool nothing and match plans-off tokens (DSV41_TINY)" {
    try checkCloseFixture("DSV41_TINY");
}

test "dsv41 ledger: static ledger admits, releases at end, clears parked state, and refuses oversized context naming fitting max_tokens (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();

    const prompt = ids[0..@min(ids.len, 24)];
    const need = l.terms.?.at(prompt.len + 8);
    const budget = l.budget();
    defer l.setBudget(budget);

    const before = l.committed();
    const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 8, .deferred_media = null });
    _ = sv.sch.pending.orderedRemove(0);
    try static_bill.admit(slot);
    try testing.expectEqual(need, l.of(.state));
    try testing.expectEqual(before + need, l.committed());
    sv.sch.complete(slot);
    sv.sch.drainCleanupQueue();
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    dsv41_sched.releaseParked(sv.entry, .{});
    try testing.expectEqual(@as(u64, 0), dsv41_sched.parkedStateBytes(sv.entry));

    const asked: u32 = 1_000_000;
    const fit_room = l.terms.?.at(prompt.len + 16);
    l.setBudget(l.committed() -| l.of(.parked) + fit_room);
    const refused = switch (static_bill.check(&ld.config, prompt.len, asked, null)) {
        .refused => |r| r,
        .proceed => return error.TestExpectedRefusal,
    };
    try testing.expect(refused.fitting_max_tokens > 0 and refused.fitting_max_tokens < asked);
    try testing.expect(static_bill.check(&ld.config, prompt.len, refused.fitting_max_tokens, null) == .proceed);
}

test "dsv41 ledger: a joined request's end parks its state on its seat at the bytes the pool holds for it, the next turn takes the seat off the parked line, and admission's release gives every byte back (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const m = arch_handle.trunk(ld.h).arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const scheduler = contract.Served.scheduler;
    const prompt = try a.alloc(u32, 600);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    _ = try sv.requestToCleanup(prompt, 8, false);
    const seat = &m.seats[0];
    try testing.expect(seat.holder == null and seat.req.state != null);
    try testing.expect(hc.arch.dsv41.recs[0].ready and hc.arch.dsv41.recs[0].tokens.len > 0);
    try testing.expect(l.of(.parked) > 0);
    try testing.expectEqual(dsv41_sched.parkedStateBytes(sv.entry), l.of(.parked));
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    // The conversation's next turn takes the seat: its reservation holds the state, and the parked line lets go.
    const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 8 });
    _ = sv.sch.pending.orderedRemove(0);
    {
        errdefer {
            sv.sch.complete(slot);
            sv.sch.drainCleanupQueue();
        }
        try scheduler.runPrefill(&sv.sch, slot);
        try testing.expect(seat.holder != null and seat.req.state == null);
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
        try testing.expect(l.of(.state) > 0);
    }
    // Its client leaves: the state parks again.
    slot.cancelled.store(true, .release);
    sv.sch.complete(slot);
    sv.sch.drainCleanupQueue();
    try testing.expect(seat.holder == null and seat.req.state != null);
    try testing.expectEqual(@as(u64, 0), l.of(.state));

    // The line is what the pool holds for the seat: admission's release gives back exactly it, less the record's
    // token ids, which are host bytes.
    hc.flushPendingDisk(arch_handle.trunk(ld.h).s);
    hc.disk.?.drainWriter();
    mlx.engine.close();
    const parked = l.of(.parked);
    try testing.expectEqual(dsv41_sched.parkedStateBytes(sv.entry), parked);
    const ids_bytes: u64 = hc.arch.dsv41.recs[0].tokens.len * @sizeOf(u32);
    const in_use = mlx.engine.poolTotal() - mlx.engine.poolFree();
    dsv41_sched.releaseParked(sv.entry, .{});
    static_bill.syncParked(sv.entry);
    hc.disk.?.drainWriter();
    mlx.engine.close();
    errdefer std.debug.print("dsv41 ledger: the seat was billed {d} B ({d} B of them token ids) and its release gave the pool {d} B\n", .{ parked, ids_bytes, in_use - (mlx.engine.poolTotal() - mlx.engine.poolFree()) });
    try testing.expectEqual(parked - ids_bytes, in_use - (mlx.engine.poolTotal() - mlx.engine.poolFree()));
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expect(seat.req.state == null);
}

test "dsv41 ledger: cold miss on a taken larger LRU seat resets the evicted state at restoreEnd and cancelling before first forward parks zero bytes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..1];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_b = try a.alloc(u32, 20);
    defer a.free(prompt_b);
    for (prompt_b, 0..) |*t, i| t.* = ids[(i * 7 + 5) % ids.len];

    // Park a 600-token conversation on seat 0.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(m.seats[0].req.state != null);
    try testing.expect(m.seats[0].req.state.?.n >= 600);
    try testing.expect(l.of(.parked) > 0);

    // Short unrelated prompt B takes seat 0 (LRU) and cold-misses (slot.cache.step == 0).
    const slot_b = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
    _ = sv.sch.pending.orderedRemove(0);
    {
        defer {
            sv.sch.complete(slot_b);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_b);
        try testing.expect(arch_sched.restoreTarget(slot_b, xfm) != null);
        const r_b = slot_b.request.?.as(.dsv41).?;
        try testing.expect(r_b.state != null and r_b.state.?.n >= 600);
        // Cold miss at restoreEnd must reset the evicted state immediately before syncParked.
        arch_sched.restoreEnd(slot_b, xfm);
        try testing.expect(r_b.state == null);
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
    }
    try testing.expect(m.seats[0].req.state == null);
    try testing.expectEqual(@as(u64, 0), l.of(.parked));
    try testing.expect(l.committed() <= l.budget());
}

test "dsv41 seats: empty st.n==0 and unpublished or short SSD-only requests park zero bytes, clear turn and orphan live, and never evict a healthy parked seat (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.prepare(dsv41_contract, dir, true);
    ld.config.test_skip_warm = true;
    ld.config.max_concurrent = 2;
    try ld.loadServed(dir);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len >= 2);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..2];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const scheduler = contract.Served.scheduler;

    const prompt_a = try a.alloc(u32, 600);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_short = try a.alloc(u32, 24);
    defer a.free(prompt_short);
    for (prompt_short, 0..) |*t, i| t.* = ids[(i * 7 + 5) % ids.len];
    const prompt_c = try a.alloc(u32, 600);
    defer a.free(prompt_c);
    for (prompt_c, 0..) |*t, i| t.* = ids[(i * 11 + 2) % ids.len];

    // Healthy 600-token conversation A parks on seat 0.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    const a_parked = l.of(.parked);
    const a_n = m.seats[0].req.state.?.n;
    try testing.expect(a_parked > 0 and a_n >= 600 and hc.arch.dsv41.recs[0].ready);

    // Case 1: empty st.n == 0 state (e.g. reserved on seat 1 and cancelled before forward) parks 0 bytes.
    {
        const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_short, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot);
        try testing.expect(arch_sched.restoreTarget(slot, xfm) != null);
        const r = slot.request.?.as(.dsv41).?;
        try testing.expectEqual(@as(?u8, 1), r.seat);
        try testing.expect(r.state != null and r.state.?.n == 0);
        // Simulate leaving restoreEnd without resetting (or reserveNew on an empty seat before cancel).
        dsv41_model.unbindRows(m, null);
    }
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Case 2: <512 SSD-only request (live.ready == false) parks 0 bytes and leaves seat 1 empty.
    _ = try sv.requestToCleanup(prompt_short, 8, false);
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[1].points.items.len);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Case 3: unpublished seated prefill with an orphan prefill point (!live.ready) clears live and parks 0 bytes.
    {
        const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_c, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot);
            sv.sch.drainCleanupQueue();
        }
        try scheduler.runPrefill(&sv.sch, slot);
        try testing.expectEqual(@as(?u8, 1), slot.request.?.as(.dsv41).?.seat);
        try testing.expect(!hc.arch.dsv41.recs[1].ready);
        // Mark finished without commit/publishLive (as on pad-only / skipped commit / latched error): parkState must
        // drop the unpublished state and clear any orphan prefill points.
        slot.finished = true;
    }
    try testing.expect(m.seats[1].req.state == null);
    try testing.expectEqual(@import("../arch/prefix_controller.zig").Turn{}, m.seats[1].turn);
    try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[1].points.items.len);
    try testing.expectEqual(a_parked, l.of(.parked));

    // Next conversation C takes empty seat 1 instead of evicting healthy seat 0.
    _ = try sv.requestToCleanup(prompt_c, 8, false);
    try testing.expect(m.seats[0].req.state != null and m.seats[0].req.state.?.n == a_n);
    try testing.expect(m.seats[1].req.state != null and m.seats[1].req.state.?.n >= 600);
}

test "dsv41 ledger: restoreEnd resets a taken deep seat on lookup miss and trims on shorter rollback before dropping parked (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);
    const orig_budget = l.budget();
    defer l.setBudget(orig_budget);

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const scheduler = contract.Served.scheduler;

    // Build a deep seat on every seat slot (600-token state >= MIN_PERSIST_TOKENS with 16384-row Metal KV stores > short request's bill)
    // so short Request B must take LRU deep Seat 0.
    var prompt_a_buf: [600]u32 = undefined;
    for (&prompt_a_buf, 0..) |*t, i| t.* = ids[i % ids.len];
    const prompt_a: []const u32 = &prompt_a_buf;
    for (0..m.seats.len) |si| {
        var p_buf: [600]u32 = prompt_a_buf;
        p_buf[0] = (prompt_a_buf[0] + @as(u32, @intCast(si * 3))) % @as(u32, @intCast(m.cfg.vocab));
        _ = try sv.requestToCleanup(&p_buf, 8, false);
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        const lent = dsv41_model.lend(m, &m.seats[si].req);
        defer lent.end();
        try dsv41_model.reserveFor(m, 16384);
    }
    static_bill.syncParked(sv.entry);
    const dsv41_store = @import("dsv41_store.zig");
    const seat0 = &m.seats[0];
    try testing.expect(seat0.holder == null and seat0.req.state != null);
    const deep_bytes = dsv41_store.heldBytes(&seat0.req.state.?);
    const deep_pos = seat0.req.position();
    try testing.expect(deep_pos >= prompt_a.len);
    const parked_before = l.of(.parked);
    const parked_other = parked_before -| (deep_bytes + @as(u64, hc.arch.dsv41.recs[0].tokens.len) * @sizeOf(u32));

    // (a) Short unrelated Request B takes deep Seat 0 and lookup misses/fails leaving `slot.cache.step == 0`
    // without calling `rec.reset()`: restoreEnd must reset stale deep state before syncParked, and pre-forward
    // cancel must leave Seat 0 empty without re-parking past budget.
    {
        var prompt_b: [8]u32 = undefined;
        for (&prompt_b, 0..) |*t, i| t.* = (prompt_a[0] + 19 + @as(u32, @intCast(i))) % @as(u32, @intCast(m.cfg.vocab));
        const slot_b = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = &prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_b);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_b);
        const b_bill = slot_b.ledger.?.state();
        errdefer std.debug.print("dsv41 part a: deep={d} b_bill={d} parked={d}\n", .{ deep_bytes, b_bill, l.of(.parked) });
        try testing.expect(deep_bytes > b_bill);

        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        _ = arch_sched.restoreTarget(slot_b, xfm) orelse return error.TestUnexpectedResult;
        // Simulate a lookup miss/failure that leaves `slot_b.cache.step == 0` without calling `rec.reset()`.
        arch_sched.restoreEnd(slot_b, xfm);

        try testing.expectEqual(@as(usize, 0), slot_b.cache.step);
        const req_b = slot_b.request.?.as(.dsv41).?;
        const taken_seat = req_b.seat orelse return error.TestUnexpectedResult;
        const held_b: u64 = if (req_b.state) |*st| dsv41_store.heldBytes(st) else 0;
        errdefer std.debug.print("dsv41 restoreEnd miss: n={d} held={d} bill={d} deep={d} parked={d} other={d}\n", .{ req_b.position(), held_b, b_bill, deep_bytes, l.of(.parked), parked_other });
        try testing.expectEqual(@as(usize, 0), req_b.position());
        try testing.expectEqual(@as(u64, 0), held_b);
        try testing.expect(held_b <= b_bill);
        try testing.expectEqual(parked_other, l.of(.parked));

        // Cancel B before its first forward under a tight budget: must park nothing on taken_seat.
        l.setBudget(l.committed());
        scheduler.releaseRequestState(slot_b, "cancel before forward");
        try testing.expectEqual(parked_other, l.of(.parked));
        try testing.expect(m.seats[taken_seat].req.state == null);
        try testing.expect(l.committed() <= l.budget());
        l.setBudget(orig_budget);
    }

    // (b) Shorter-rollback trim pin: park a deep seat (~652 tokens, 16384-row reserve) carrying a live rollback
    // point at ~604 tokens, then roll back in place for short Request C; restoreEnd must trim oversized Rows to C's bill.
    {
        const dsv41_prefix = @import("dsv41_prefix.zig");
        dsv41_sched.releaseParked(sv.entry, .{});
        static_bill.syncParked(sv.entry);
        var turn1_buf: [600]u32 = undefined;
        for (&turn1_buf, 0..) |*t, i| t.* = ids[i % ids.len];
        _ = try sv.requestToCleanup(&turn1_buf, 4, false);
        const seat_b: usize = blk: {
            for (m.seats, 0..) |*st, si| if (st.req.state != null) break :blk si;
            return error.TestUnexpectedResult;
        };
        const point1 = m.seats[seat_b].req.position();
        try testing.expect(point1 >= turn1_buf.len);
        var turn2_prompt = std.ArrayList(u32).empty;
        defer turn2_prompt.deinit(a);
        try turn2_prompt.appendSlice(a, &turn1_buf);
        while (turn2_prompt.items.len < point1) try turn2_prompt.append(a, ids[turn2_prompt.items.len % ids.len]);
        var extra_buf: [48]u32 = undefined;
        for (&extra_buf, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
        try turn2_prompt.appendSlice(a, &extra_buf);
        {
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            const wide = core.widePhase();
            defer wide.end();
            const lent = dsv41_model.lend(m, &m.seats[seat_b].req);
            defer lent.end();
            // Capture a real live rollback point at `point1`, extend to 100 tokens with a 16384-row reserve, and publish.
            var cp = try dsv41_prefix.capture(a, m, point1);
            defer cp.deinit(a);
            try hc.arch.dsv41.recs[seat_b].keep(a, m, &cp, null);
            try dsv41_model.reserveFor(m, 16384);
            _ = mlx.mlx_array_free(try dsv41_model.extend(m, &extra_buf, .last));
            _ = try dsv41_prefix.publishLiveDsv41(hc, m, turn2_prompt.items, false, .{}, .dense);
        }
        static_bill.syncParked(sv.entry);

        const deep_rollback_bytes = dsv41_store.heldBytes(&m.seats[seat_b].req.state.?);
        try testing.expectEqual(turn2_prompt.items.len, m.seats[seat_b].req.position());

        // Request C matches `turn2_prompt[0..point1]` then diverges for 4 tokens (`max_tokens = 4`, far shorter than 16384 rows).
        var prompt_c = std.ArrayList(u32).empty;
        defer prompt_c.deinit(a);
        try prompt_c.appendSlice(a, turn2_prompt.items[0..point1]);
        for (0..4) |i| try prompt_c.append(a, (turn2_prompt.items[point1] + 13 + @as(u32, @intCast(i))) % @as(u32, @intCast(m.cfg.vocab)));

        const slot_c = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_c.items, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_c);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_c);
        const c_bill = slot_c.ledger.?.state();
        errdefer std.debug.print("dsv41 part b: deep={d} c_bill={d} point1={d}\n", .{ deep_rollback_bytes, c_bill, point1 });
        try testing.expect(deep_rollback_bytes > c_bill);

        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        const target = arch_sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
        const lookup = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, slot_c.vision_key, slot_c.media_start, slot_c.media_chain, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
        arch_sched.restoreEnd(slot_c, xfm);

        try testing.expectEqual(point1, lookup.matched);
        const req_c = slot_c.request.?.as(.dsv41).?;
        const held_c: u64 = if (req_c.state) |*st| dsv41_store.heldBytes(st) else 0;
        errdefer std.debug.print("dsv41 restoreEnd rollback: n={d} held={d} deep={d} bill={d}\n", .{ req_c.position(), held_c, deep_rollback_bytes, c_bill });
        try testing.expectEqual(point1, req_c.position());
        try testing.expect(held_c < deep_rollback_bytes);
        try testing.expect(held_c <= c_bill);
    }
}

test "dsv41 ledger: a one-row Cooler load bills its parked state at heldBytes (point_slots, fixed owners, and pool size classes) matching engineHeld pool (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const m = arch_handle.trunk(ld.h).arch_state.dsv41.model.?;
    const rows_was = m.serves_rows;
    m.serves_rows = false;
    defer m.serves_rows = rows_was;

    const gpu_mem = @import("../gpu_mem.zig");
    const dsv41_thought_point = @import("dsv41_thought_point.zig");
    mlx.engine.close();
    const model_static_pool = gpu_mem.engineHeld().pool;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();

    const prompt = ids[0..@min(ids.len, 24)];
    _ = try sv.requestToCleanup(prompt, 8, false);
    mlx.engine.close();

    const pool_delta = gpu_mem.engineHeld().pool -| model_static_pool;
    const billed = dsv41_thought_point.dsv41ModelStateBytes(sv.entry);
    errdefer std.debug.print("dsv41 one-row ledger: billed={d} pool_delta={d}\n", .{ billed, pool_delta });
    try testing.expect(pool_delta > 0);
    try testing.expect(billed >= pool_delta);
    try testing.expectEqual(billed, l.of(.parked));
}

test "dsv41 ledger: restoreEnd shrinks shorter live in-place rollbacks and drops unshrinkable oversized reserves to cold fallback (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const l = ld.config.static_ledger orelse return error.TestUnexpectedResult;
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..1];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const store = @import("dsv41_store.zig");
    const bills_policy = @import("../billing/policy.zig");
    const trunk = @import("../trunk.zig");

    const prompt_a = try a.alloc(u32, 620);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    // Diverge after 592 tokens so live rollback lands on the prompt-end checkpoint (~589) while end_b < st.n (~628).
    const prompt_b = try a.alloc(u32, 595);
    defer a.free(prompt_b);
    @memcpy(prompt_b[0..592], prompt_a[0..592]);
    for (prompt_b[592..], 592..) |*t, i| t.* = (prompt_a[i] + 1) % @as(u32, @intCast(m.cfg.vocab));

    // Part 1: Park conversation A with max_tokens=8 (trimReserve leaves ~667 rows, which fits rollbackState's 5/4
    // billedRows check so rollbackState keeps the larger cap, leaving restoreEnd responsible for shrinking stores to
    // the shorter request's storeRows).
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(m.seats[0].req.state != null and m.seats[0].req.state.?.n >= 620);
    try testing.expect(l.of(.parked) > 0);

    {
        const slot_b = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_b);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_b);
        const target = arch_sched.restoreTarget(slot_b, xfm) orelse return error.TestUnexpectedResult;
        const r_b = slot_b.request.?.as(.dsv41).?;
        const res = try hc.lookupImpl(&slot_b.cache, &slot_b.moe_seq_offset, target.rec, xfm.s, slot_b.full_prompt, slot_b.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_b), false, &.{}, .whole);
        try testing.expect(res.matched > 0 and slot_b.cache.step == res.matched);
        arch_sched.restoreEnd(slot_b, xfm);
        try testing.expect(slot_b.cache.step > 0);
        try testing.expect(r_b.state != null);
        const past_end = bills_policy.speculativeRowsPastEnd(&xfm.config, .{ .mtp_on = slot_b.enable_mtp and slot_b.mtp != null });
        const end_b: usize = @intCast(trunk.KVCache.requestEnd(slot_b.full_prompt.len, slot_b.max_tokens, slot_b.full_prompt.len +| slot_b.max_tokens, past_end));
        for (r_b.state.?.layers, 0..) |*ls, li| {
            const want: usize = @intCast(m.cfg.storeRows(li, end_b));
            if (ls.comp) |comp| try testing.expectEqual(want, comp.cap);
            if (ls.idx_k) |idx_k| try testing.expectEqual(want, idx_k.cap);
        }
        try testing.expect(store.heldBytes(&r_b.state.?) <= slot_b.ledger.?.state());
    }

    // Part 2: Fault restoreEnd's shrink on an oversized parked reserve; restoreEnd must clear the MLX latch, clear live,
    // reset the unshrinkable state, and zero slot.cache.step and slot.moe_seq_offset for cold fallback.
    dsv41_sched.releaseParked(sv.entry, .{});
    static_bill.syncParked(sv.entry);
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    {
        const slot_c = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_c);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_c);
        const target = arch_sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
        const r_c = slot_c.request.?.as(.dsv41).?;
        const res = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
        try testing.expect(res.matched > 0 and slot_c.cache.step == res.matched and slot_c.moe_seq_offset == res.matched);

        mlx.fault.arm(1);
        arch_sched.restoreEnd(slot_c, xfm);
        const fired_end = mlx.fault.didFire();
        mlx.fault.disarm();
        try testing.expect(fired_end);
        try testing.expect(!mlx.errorPending());
        try testing.expect(r_c.state == null);
        try testing.expectEqual(@as(usize, 0), slot_c.cache.step);
        try testing.expectEqual(@as(usize, 0), slot_c.moe_seq_offset);
        try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[0].tokens.len);
        try testing.expectEqual(@as(u64, 0), l.of(.parked));
    }
}

test "dsv41 parkState syncs before trimming so an in-flight async buffer is evicted and poolFree returns 0 (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    try testing.expect(m.serves_rows and m.seats.len > 0);
    const orig_seats = m.seats;
    m.seats = orig_seats[0..1];
    defer m.seats = orig_seats;

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const scheduler = contract.Served.scheduler;

    const slot = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = ids[0..@min(ids.len, 24)], .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
    _ = sv.sch.pending.orderedRemove(0);
    defer {
        sv.sch.complete(slot);
        sv.sch.drainCleanupQueue();
    }
    try scheduler.runPrefill(&sv.sch, slot);
    const r = slot.request.?.as(.dsv41).?;
    try testing.expect(r.seat != null and r.state != null);
    // Unpublished slot: parkState takes the !reusable discard branch.
    slot.finished = true;

    mlx.engine.sync() catch {};
    mlx.engine.trim();
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());

    const src = r.state.?.layers[0].win.buf.array;
    {
        const w = core.widePhase();
        defer w.end();
        var neg: mlx.mlx_array = .{};
        try mlx.check(mlx.mlx_negative(&neg, src, xfm.s));
        defer _ = mlx.mlx_array_free(neg);
        const v = mlx.mlx_vector_array_new_data(&[_]mlx.mlx_array{neg}, 1);
        defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_async_eval(v));
    }

    dsv41_sched.parkState(slot);
    try testing.expect(!mlx.errorPending());
    try testing.expectEqual(@as(u64, 0), mlx.engine.poolFree());
}

test "dsv41 restoreEnd single-row: cold miss and unshrinkable cold fallback clear live record and points (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    const serves_was = m.serves_rows;
    m.serves_rows = false;
    defer {
        dsv41_model.resetState(m);
        m.serves_rows = serves_was;
    }

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const prefix_arch = @import("../arch/prefix.zig");

    const prompt_a = try a.alloc(u32, 620);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_miss = try a.alloc(u32, 24);
    defer a.free(prompt_miss);
    for (prompt_miss, 0..) |*t, i| t.* = (prompt_a[i] + 5) % @as(u32, @intCast(m.cfg.vocab));
    const prompt_b = try a.alloc(u32, 595);
    defer a.free(prompt_b);
    @memcpy(prompt_b[0..592], prompt_a[0..592]);
    for (prompt_b[592..], 592..) |*t, i| t.* = (prompt_a[i] + 1) % @as(u32, @intCast(m.cfg.vocab));

    // Part 1: single-row cold miss (`slot.cache.step == 0`) must clear `recs[0]` and its points.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(prefix_arch.liveRecord(&hc.arch, 0).?.ready);
    try testing.expect(hc.arch.dsv41.recs[0].points.items.len > 0);
    {
        const slot_m = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_miss, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_m);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_m);
        const target = arch_sched.restoreTarget(slot_m, xfm) orelse return error.TestUnexpectedResult;
        const res = try hc.lookupImpl(&slot_m.cache, &slot_m.moe_seq_offset, target.rec, xfm.s, slot_m.full_prompt, slot_m.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_m), false, &.{}, .whole);
        try testing.expectEqual(@as(usize, 0), res.matched);
        try testing.expectEqual(@as(usize, 0), slot_m.cache.step);
        arch_sched.restoreEnd(slot_m, xfm);
        try testing.expect(!prefix_arch.liveRecord(&hc.arch, 0).?.ready);
        try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[0].points.items.len);
    }

    // Part 2: single-row unshrinkable cold fallback must clear `recs[0]` and its points right after `restoreEnd`.
    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(prefix_arch.liveRecord(&hc.arch, 0).?.ready);
    try testing.expect(hc.arch.dsv41.recs[0].points.items.len > 0);
    {
        const slot_c = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
        _ = sv.sch.pending.orderedRemove(0);
        defer {
            sv.sch.complete(slot_c);
            sv.sch.drainCleanupQueue();
        }
        try static_bill.admit(slot_c);
        const target = arch_sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
        const res = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
        try testing.expect(res.matched > 0 and slot_c.cache.step == res.matched);

        mlx.fault.arm(1);
        arch_sched.restoreEnd(slot_c, xfm);
        const fired_end = mlx.fault.didFire();
        mlx.fault.disarm();
        try testing.expect(fired_end);
        try testing.expect(!mlx.errorPending());
        try testing.expectEqual(@as(usize, 0), slot_c.cache.step);
        try testing.expectEqual(@as(usize, 0), slot_c.moe_seq_offset);
        try testing.expect(!prefix_arch.liveRecord(&hc.arch, 0).?.ready);
        try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[0].points.items.len);
    }
}

test "dsv41 restoreEnd single-row: held > bill fallback reads dec_state even when slot.request is non-null (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!@import("sushi_exl3").kernels.gemmNaxOn()) return error.SkipZigTest;
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(raw);
    const a = testing.allocator;
    const ids = try dsv41_contract.prompt(a, dir);
    defer a.free(ids);

    var ld: contract.Load = undefined;
    try ld.openLight(dsv41_contract, dir, true);
    defer _ = ld.close();
    const xfm = arch_handle.trunk(ld.h);
    const m = xfm.arch_state.dsv41.model.?;
    const serves_was = m.serves_rows;
    m.serves_rows = false;
    defer {
        dsv41_model.resetState(m);
        m.serves_rows = serves_was;
    }

    var sv: contract.Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    const hc = &sv.entry.prefix_cache.?;
    const prefix_arch = @import("../arch/prefix.zig");
    const dsv41_store = @import("dsv41_store.zig");

    const prompt_a = try a.alloc(u32, 620);
    defer a.free(prompt_a);
    for (prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
    const prompt_b = try a.alloc(u32, 595);
    defer a.free(prompt_b);
    @memcpy(prompt_b[0..592], prompt_a[0..592]);
    for (prompt_b[592..], 592..) |*t, i| t.* = (prompt_a[i] + 1) % @as(u32, @intCast(m.cfg.vocab));

    _ = try sv.requestToCleanup(prompt_a, 8, false);
    try testing.expect(m.dec_state != null);
    try testing.expect(m.bound == null);
    try testing.expect(prefix_arch.liveRecord(&hc.arch, 0).?.ready);

    // Scheduled single-row slot keeps a non-null empty `slot.request` while live state lives in `m.dec_state`.
    // Larger max_tokens ensures `storesExceed` is false (needs grow, not shrink), so ONLY `held > bill` triggers fallback.
    const slot_c = try sv.sch.submit(.{ .model = sv.entry, .prompt_ids = prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 4096 });
    _ = sv.sch.pending.orderedRemove(0);
    defer {
        sv.sch.complete(slot_c);
        sv.sch.drainCleanupQueue();
    }
    try testing.expect(slot_c.request != null);
    try static_bill.admit(slot_c);
    mlx.fault.arm(1);
    const target = arch_sched.restoreTarget(slot_c, xfm) orelse return error.TestUnexpectedResult;
    const fired_target = mlx.fault.didFire();
    mlx.fault.disarm();
    try testing.expect(fired_target);
    try testing.expect(!mlx.errorPending());
    const res = try hc.lookupImpl(&slot_c.cache, &slot_c.moe_seq_offset, target.rec, xfm.s, slot_c.full_prompt, slot_c.has_tools, 0, null, &.{}, null, null, @intFromPtr(slot_c), false, &.{}, .whole);
    try testing.expect(res.matched > 0 and slot_c.cache.step == res.matched);

    const held_before = dsv41_store.heldBytes(&m.dec_state.?);
    try testing.expect(held_before > 1);
    try testing.expect(!dsv41_snapshot.storesExceed(m, prompt_b.len + 4096));

    const orig_reach = slot_c.ledger.?.reach;
    slot_c.ledger.?.reach = held_before - 1;
    defer slot_c.ledger.?.reach = orig_reach;

    mlx.fault.arm(1);
    arch_sched.restoreEnd(slot_c, xfm);
    const fired_end = mlx.fault.didFire();
    mlx.fault.disarm();
    try testing.expect(fired_end);
    try testing.expect(!mlx.errorPending());
    try testing.expectEqual(@as(usize, 0), slot_c.cache.step);
    try testing.expectEqual(@as(usize, 0), slot_c.moe_seq_offset);
    try testing.expect(m.dec_state == null);
    try testing.expect(!prefix_arch.liveRecord(&hc.arch, 0).?.ready);
    try testing.expectEqual(@as(usize, 0), hc.arch.dsv41.recs[0].points.items.len);
}
