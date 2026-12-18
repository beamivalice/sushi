//! The Sushi Cooler contract's pool cells: what a request holds against its bill and cap, and a request refused at a
//! pool buffer. The runner and the shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const model_mod = @import("model.zig");
const arch_handle = @import("arch/handle.zig");
const test_support = @import("test_support.zig");
const arch_sched = @import("arch/sched.zig");
const arch_cooler = @import("arch/handle.zig");
const prefill_plan = @import("prefill_plan.zig");
const Generator = @import("generate.zig").Generator;
const mtp_round = @import("mtp_round.zig");
const prefill_job = @import("prefill_job.zig");
const Tokenizer = @import("text/tokenizer.zig").Tokenizer;
const SamplingParams = @import("sampler.zig").SamplingParams;
const io = std.Io.Threaded.global_single_threaded.io();
const contract = @import("cooler_contract_test.zig");
const expectError = @import("test_expect.zig").expectError;
const ContractOf = contract.ContractOf;
const Load = contract.Load;
const MixedTick = contract.MixedTick;
const Served = contract.Served;
const Sheet = contract.Sheet;
const inUsePeak = contract.inUsePeak;
const eachArch = contract.eachArch;
const eachQwenServed = contract.eachQwenServed;
const eachResidency = contract.eachResidency;
const fixtureChosen = contract.fixtureChosen;
const greedy = contract.greedy;
const qwenTinyServed = contract.qwenTinyServed;
const selection = contract.selection;
const servedOn = contract.servedOn;
const servedRows = contract.servedRows;

fn leasedPrefillRows(config: *const model_mod.ModelConfig, prompt: []const u32) usize {
    if (prompt.len <= 1) return 0;
    var tok = Tokenizer.initEmpty(testing.allocator);
    defer tok.deinit();
    const prefix_len = prompt.len - 1;
    const arch_config = @import("arch/config.zig");
    const raw = arch_config.snapshotBackoff(config, arch_config.TokenLookup.from(Tokenizer, &tok), prompt) orelse prefill_plan.SSM_SNAPSHOT_BACKOFF;
    return prefix_len - prefill_plan.snapshotBackoffOf(true, prefix_len, false, raw);
}

test "cooler pool: leasedPrefillRows matches snapshotBackoffOf without underflow on short prompts" {
    const cfg: model_mod.ModelConfig = .{};
    try testing.expectEqual(@as(usize, 0), leasedPrefillRows(&cfg, &.{}));
    try testing.expectEqual(@as(usize, 0), leasedPrefillRows(&cfg, &.{1}));
    var short: [prefill_plan.SSM_SNAPSHOT_BACKOFF]u32 = @splat(1);
    try testing.expectEqual(@as(usize, short.len - 1), leasedPrefillRows(&cfg, &short));
    var at_bound: [prefill_plan.SSM_SNAPSHOT_BACKOFF + 1]u32 = @splat(1);
    try testing.expectEqual(@as(usize, at_bound.len - 1), leasedPrefillRows(&cfg, &at_bound));
    var past_bound: [prefill_plan.SSM_SNAPSHOT_BACKOFF + 2]u32 = @splat(1);
    try testing.expectEqual(@as(usize, 1), leasedPrefillRows(&cfg, &past_bound));
}

fn requirePoolCapDir(comptime C: type, dir: []const u8) !void {
    var cfg = try contract.prepareConfig(C, dir, true);
    defer cfg.deinit(testing.allocator);
    try contract.requirePoolCap(&cfg);
}

fn resetQwenHeld(ld: *Load) !void {
    const prefix_arch = @import("arch/prefix.zig");
    try ld.xfm.resetCache();
    if (ld.xfm.ssm_entries) |entries| for (entries) |*e| {
        prefix_arch.aux.clearQsaReservation(e);
    };
    const arch_reg = @import("arch/registry.zig");
    if (comptime @hasField(arch_reg.Tag, "qwen4")) {
        if (ld.xfm.arch_state.getMut(arch_reg.Mod(.qwen4).State)) |qs| {
            if (qs.mtp) |*m| {
                prefix_arch.aux.clearQsaReservation(&m.entry);
            }
        }
    }
}

test "cooler contract: a Cooler request ends with its pass closed and at most its resting cap free in the pool, and the unload leaves the pool empty" {
    try eachResidency(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const before = Sheet.now();
            var ld: Load = undefined;
            try ld.openLight(C, dir, true);
            {
                errdefer _ = ld.close();
                // Lengths rising: each new one takes buffers of new sizes, which a pool without an owner keeps.
                var long: [1500]u32 = undefined;
                for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
                for ([_]usize{ 1, 40, 300, 1500 }) |len| {
                    var got = try greedy(&ld, long[0..len], 2);
                    got.deinit(testing.allocator);
                    const st = mlx.engine.stats();
                    const rest = arch_cooler.restCap(&ld.config);
                    errdefer std.debug.print("cooler contract: after a request over {d} tokens, {d} dispatches open, {d} B free in the pool beside {d} B asked, resting cap {d} B\n", .{ len, mlx.engine.openDispatches(), st.pool_free, st.pool_asked, rest });
                    try testing.expectEqual(@as(u32, 0), mlx.engine.openDispatches());
                    try testing.expect(st.pool_free <= rest);
                }
            }
            _ = ld.close();
            const st = mlx.engine.stats();
            errdefer std.debug.print("cooler contract: after the unload the pool holds {d} B, {d} B of them free, {d} B in use before the load\n", .{ st.pool_bytes, st.pool_free, before.in_use });
            try testing.expectEqual(@as(u64, 0), st.pool_free);
            // Every array a cache kept for the engine's side goes with its last model (`side_cache.dropAll`): the
            // pool holds only what was in use before the load, nothing when this test runs alone.
            try testing.expectEqual(before.in_use, st.pool_bytes);
        }
    }.run);
}

/// A prefill's chunk boundaries as the served width hook meets them: where each is, the room the loop reads there and
/// the arch's row stores.
fn BoundaryLog(comptime D: type) type {
    return struct {
        const Self = @This();
        const Room = @import("kv_cache.zig").Room;
        xfm: *@import("trunk.zig").Trunk,
        n: usize = 0,
        pos: [128]usize = undefined,
        room: [128]Room = undefined,
        stores: [128]D.RowStores = undefined,
        failed: ?anyerror = null,

        fn call(ctx: *anyopaque, pos: usize, cur: u32, cap: u32, st: *@import("mtp_plan.zig").AdaptiveWidthState) u32 {
            _ = cur;
            _ = cap;
            const self: *Self = @ptrCast(@alignCast(ctx));
            if (self.n == self.pos.len) return 0;
            self.pos[self.n] = pos;
            self.room[self.n] = st.room;
            self.stores[self.n] = D.rowStores(self.xfm) catch |e| blk: {
                self.failed = e;
                break :blk .{};
            };
            self.n += 1;
            return 0;
        }

        fn confirm(_: *anyopaque, _: usize, _: u32) bool {
            return false;
        }
    };
}

test "cooler contract: a contract load bills a chunk from what its trunk serves, the facts its load recorded past the parse (a probe serving the arm the parse did not guess) included" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            _ = ids;
            if (comptime !@hasDecl(C, "armsAgainstParse")) return error.SkipZigTest;
            C.armsAgainstParse(true);
            defer C.armsAgainstParse(false);
            var ld: Load = undefined;
            try ld.openLight(C, dir, true);
            defer _ = ld.close();
            const bills_policy = @import("billing/policy.zig");
            const bills_mlx = @import("billing/legacy_mlx.zig");
            const kv = bills_policy.configuredKvQuantFor(&ld.config);
            const bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
            const top: u64 = 8192;
            const room: @import("kv_cache.zig").Room = .{ .hold = .{ .reserve = 0, .end = top + 2 } };
            // The config the cells bill from, given what the trunk recorded at its load as a served load hands it over.
            var recorded = ld.config;
            @import("arch/config.zig").adoptLoaded(&recorded, &ld.xfm.config);
            const billed = bills_mlx.prefillChunkCost(&ld.config, bits, top, top + 1, room);
            const served = bills_mlx.prefillChunkCost(&recorded, bits, top, top + 1, room);
            errdefer std.debug.print("cooler contract: a {d}-row chunk billed {d} KB from the load's config, {d} KB with what its trunk recorded\n", .{ top, billed >> 10, served >> 10 });
            try testing.expectEqual(served, billed);
        }
    }.run);
}

test "an MLX Flash-Next prefill with its MTP head holds no more per prompt token than its bill's storage" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "specOptions")) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!fixtureChosen(selection(), "QWEN4_STQ_TINY")) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    try headPrefillWithinStorage(Q, dir);
}

/// What a prefill's chunks start on, and what the bill's storage terms price, for two prompt lengths: the growth between
/// them is the hold a prompt token adds, which no fixed part of either reading can hide.
fn headPrefillWithinStorage(comptime Q: type, dir: []const u8) !void {
    const a = testing.allocator;
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const generate = @import("generate.zig");
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.openLight(Q, dir, false);
    defer _ = ld.close();
    const c = &ld.config;
    const chunk: usize = 1024;
    const kv = bills_policy.configuredKvQuantFor(c);
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    var held: [2]u64 = undefined;
    var storage: [2]u64 = undefined;
    // Two multi-chunk lengths 4,096 tokens apart (2 chunks vs 6 chunks at 1024 rows) so per-token storage growth
    // dwarfs any fixed noise while avoiding quadratic MLX prefill cost.
    const lens = [2]usize{ 2049, 6145 };
    for (lens, 0..) |len, k| {
        const long = try a.alloc(u32, len);
        defer a.free(long);
        for (long, 0..) |*t, i| t.* = ids[(i * 7919) % ids.len];
        const terms = bills.prefillRequestTerms(c, len, 1, kv_bits, chunk, .{ .mtp_on = true });
        storage[k] = len * bills_policy.kvBytesPerTokenAtBits(c.kvBytesPerToken(), kv_bits) + terms.reserved_kv_bytes + terms.state_bytes +
            terms.checkpoint_bytes + terms.grow_coexist_bytes + terms.qsa_ring_bytes + terms.mtp_head_kv_bytes;
        const turn = arch_handle.turnFor(ld.h, c);
        defer turn.end();
        defer arch_sched.endRequest(c);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        _ = mlx.mlx_clear_cache();
        var active0: usize = 0;
        _ = mlx.mlx_get_active_memory(&active0);
        generate.shared().held_between_chunks_for_test = 0;
        var opts = Q.specOptions(ld.xfm, 0);
        opts.pinned_prefill_chunk = chunk;
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long, 1, .{ .temperature = 0.0 }, &.{}, opts);
        defer gen.deinit(a);
        if (try mtp_round.nextMtp(&gen, a)) |r| a.free(r.tokens);
        held[k] = generate.shared().held_between_chunks_for_test -| active0;
    }
    const grew = held[1] -| held[0];
    const billed = storage[1] -| storage[0];
    if (grew > billed) std.debug.print("{s}: from {d} to {d} prompt tokens at {d}-row chunks a chunk started on {d} KB more, the billed storage {d} KB more\n", .{ dir, lens[0], lens[1], chunk, grew >> 10, billed >> 10 });
    try testing.expect(grew <= billed);
}

/// A box whose free memory is `base` plus what the decoder pools gave back, less a resident pack's union workspace (as
/// `dsv41_stream.BorrowProbe`); it counts the pools released and read back between its reads.
const LeaseProbe = struct {
    var engine: ?*@import("expert_stream.zig").Engine = null;
    var base: u64 = 0;
    var seen: usize = 0;
    var released: usize = 0;
    var restored: usize = 0;
    /// Armed at the next read: a decode forward's first read is its first read-back's, so the fault arms there.
    var arm_pt: ?mlx.FaultSites.SitePoint = null;
    /// With `mark`, records only the first read-back's pool-buffer asks (between the first two reads).
    var mark: bool = false;
    var marked: usize = 0;

    fn reset() void {
        seen = 0;
        released = 0;
        restored = 0;
    }

    fn headroom(_: *const model_mod.ModelConfig) @import("billing/policy.zig").Headroom {
        if (arm_pt) |pt| {
            mlx.engine.fault.armAt(pt);
            arm_pt = null;
        }
        if (mark) {
            if (marked == 0) {
                if (mlx.engine.fault.sites.list != null) mlx.engine.fault.sites.paused = false;
            } else if (marked == 1) {
                if (mlx.engine.fault.sites.list != null) mlx.engine.fault.sites.paused = true;
            }
            marked += 1;
        }
        const e = engine.?;
        var lent: u64 = 0;
        var n: usize = 0;
        for (e.borrow_from..e.layers.len) |li| {
            lent += e.lentBytes(@intCast(li));
            n += @intFromBool(e.isBorrowed(@intCast(li)));
        }
        if (n > seen) released += n - seen;
        if (n < seen) restored += seen - n;
        seen = n;
        const made = if (e.plan.resident and e.grouped_union.len != 0) e.unionBytes() else 0;
        return .{ .live = (base + lent) -| made };
    }
};

const LeaseRun = struct {
    a_tokens: std.ArrayList(u32) = .empty,
    released: usize = 0,
    restored: usize = 0,
    filled: u64 = 0,
    b_ticks: u32 = 0,
    failed: usize = 0,

    fn deinit(self: *LeaseRun) void {
        self.a_tokens.deinit(testing.allocator);
    }
};

/// Request A prefills `a_prompt` under the probe; with `b_spec`, request B (in DSpark rounds or not) decodes joined
/// rows between A's chunks. Then both decode to their end.
fn leaseRun(ld: *Load, dir: []const u8, a_prompt: []const u32, b_prompt: []const u32, b_spec: ?bool) !LeaseRun {
    const scheduler = Served.scheduler;
    const a = testing.allocator;
    var sv: Served = undefined;
    try sv.init(ld, dir);
    defer sv.deinit();
    const sch = &sv.sch;
    const engine = LeaseProbe.engine.?;
    var run: LeaseRun = .{};
    errdefer run.deinit();
    var slots: [2]?*scheduler.Slot = .{ null, null };
    defer {
        for (slots) |s| if (s) |x| sch.complete(x);
        sch.deinitCleanupQueueForTest();
    }
    if (b_spec) |spec| {
        const head = if (spec) @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
        const b = try sch.submit(.{ .model = sv.entry, .prompt_ids = b_prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 24, .enable_mtp = spec, .mtp = head });
        slots[1] = b;
        _ = sch.pending.orderedRemove(0);
        try scheduler.runPrefill(sch, b);
        if (!scheduler.postPrefillTerminal(sch, b)) try sch.decoding.append(a, b);
        var one = [_]*scheduler.Slot{b};
        for (0..2) |_| try scheduler.runDecodeTick(sch, &one);
    }
    const b_before: u32 = if (slots[1]) |b| b.completion_tokens else 0;
    const fill0 = engine.fill_bytes_total;
    LeaseProbe.reset();
    const slot_a = try sch.submit(.{ .model = sv.entry, .prompt_ids = a_prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 8 });
    slots[0] = slot_a;
    _ = sch.pending.orderedRemove(0);
    scheduler.runPrefill(sch, slot_a) catch |e| slot_a.markError(@errorName(e));
    run.released = LeaseProbe.released;
    run.restored = LeaseProbe.restored;
    run.filled = engine.fill_bytes_total - fill0;
    run.b_ticks = (if (slots[1]) |b| b.completion_tokens else 0) - b_before;
    if (!scheduler.postPrefillTerminal(sch, slot_a)) try sch.decoding.append(a, slot_a);
    var guard: usize = 0;
    while (guard < 2000) : (guard += 1) {
        var act: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (sch.decoding.items) |s| if (s.joinsTick()) {
            act[k] = s;
            k += 1;
        };
        if (k == 0) break;
        scheduler.runDecodeTick(sch, act[0..k]) catch |e| for (act[0..k]) |s| s.markError(@errorName(e));
        scheduler.cullDecoding(sch);
    }
    scheduler.cullDecoding(sch);
    for (slots) |s| if (s) |x| if (x.error_code != null) {
        run.failed += 1;
        var msg: [300]u8 = undefined;
        _ = mlx.takeError(&msg);
    };
    if (slot_a.error_code == null) try run.a_tokens.appendSlice(a, slot_a.legacy_gen.?.generated_ids.items);
    return run;
}

test "cooler contract: a DeepSeek prefill that releases decoder pools keeps them released through another request's joined and DSpark decode ticks between its chunks, and says its solo tokens" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const a = testing.allocator;
    const ids = try D.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.openLight(D, dir, true);
    defer _ = ld.close();
    if ((arch_sched.rowCap(&ld.config) orelse 1) < 2) return error.SkipZigTest;
    const borrow = @import("dsv41/dsv41_borrow.zig");
    const xfm = arch_handle.trunk(ld.h);
    const engine = xfm.expert_stream.?;
    const m = @import("dsv41/dsv41_state.zig").modelOf(xfm).?;
    // Three 2048-row chunks and the held-back span; the free memory is the second chunk's need less half a pool, so the
    // first chunk fits, the second and third release pools, and a decode step between them finds room to read one back.
    ld.config.pinned_prefill_chunk = 2048;
    const len: usize = 3 * 2048 + prefill_plan.SSM_SNAPSHOT_BACKOFF + 1;
    var long: [len]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
    var short: [40]u32 = undefined;
    for (&short, 0..) |*t, i| t.* = ids[(i * 5 + 2) % ids.len];
    const need = borrow.prefillNeed(&m.cfg, @import("cooler_side.zig").onEngine(&ld.config), 2048, 4096);
    LeaseProbe.engine = engine;
    defer LeaseProbe.engine = null;
    LeaseProbe.base = need - engine.poolBytes(@intCast(engine.layers.len - 1)) / 2;
    borrow.headroom_fn = &LeaseProbe.headroom;
    defer borrow.headroom_fn = null;
    var solo = try leaseRun(&ld, dir, &long, &short, null);
    defer solo.deinit();
    try testing.expect(solo.failed == 0 and solo.released > 0);
    for ([_]bool{ false, true }) |b_spec| {
        var pair = try leaseRun(&ld, dir, &long, &short, b_spec);
        defer pair.deinit();
        errdefer std.debug.print("B {s}, {d} of its tokens inside A's prefill: A alone released {d} pools, read back {d}, filled {d} KB; beside B {d}, {d}, {d} KB\n", .{
            if (b_spec) "in DSpark rounds" else "joined", pair.b_ticks, solo.released, solo.restored, solo.filled >> 10, pair.released, pair.restored, pair.filled >> 10,
        });
        try testing.expect(pair.b_ticks > 0);
        try testing.expectEqual(@as(usize, 0), pair.failed);
        try testing.expectEqual(solo.released, pair.released);
        try testing.expectEqual(solo.restored, pair.restored);
        try testing.expectEqualSlices(u32, solo.a_tokens.items, pair.a_tokens.items);
    }
}

test "cooler contract: a DeepSeek decoder pool left released with no lessee, on Sushi Cooler beside the engine's parked free buffers and on MLX, is held off admission, a co-loaded model's, the other forwards' headroom and a load's preflight, and only the lessee's own reading counts it" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    var ran = false;
    for ([_]bool{ true, false }) |cooler| {
        {
            var cfg = try contract.prepareConfig(D, dir, cooler);
            const on_ledger = @import("billing/ledger_plan.zig").ledgerArch(&cfg);
            cfg.deinit(testing.allocator);
            if (on_ledger) continue;
        }
        try lentHeldOff(dir, cooler);
        ran = true;
    }
    if (!ran) return error.SkipZigTest;
}

fn lentHeldOff(dir: []const u8, cooler: bool) !void {
    const bills = @import("billing/root.zig");
    const gpu_mem = @import("gpu_mem.zig");
    var lease: LentLease = undefined;
    try lease.open(dir, cooler);
    defer lease.close();
    const engine = lease.engine;
    // On Cooler the request parked the engine's free buffers, which admission credits as its forwards reuse them.
    if (cooler) try testing.expect(gpu_mem.engineFree() > 0);
    const config = &lease.ld.config;
    var qwen = @import("billing/fixtures_test.zig").qwen4ExpOomConfig();
    const Reading = struct { admission: u64, beside: u64, forward: u64, load: u64, own: u64 };
    const read = struct {
        fn at(c: *const model_mod.ModelConfig, q: *const model_mod.ModelConfig) Reading {
            return .{
                .admission = bills.admissionAvailableNow(c),
                .beside = bills.admissionAvailableNow(q),
                .forward = bills.prefillHeadroomNow(c, 0),
                .load = @import("billing/machine.zig").FitReadings.now().preflightAvailable().bytes orelse 0,
                .own = @import("dsv41/dsv41_bill.zig").dsv41Headroom(c).bound(),
            };
        }
    }.at;
    // On a resident pack the first release makes the union workspace, which the read-back holds beside the pools (the
    // read-back cell): made before the reading at rest, so only the pools move these readings.
    if (engine.layers.len - engine.borrow_from < 3) return error.SkipZigTest;
    const last: u16 = @intCast(engine.layers.len - 1);
    _ = try engine.borrowLayer(last - 2);
    defer engine.restoreLayer(last - 2) catch {};
    const rest = read(config, &qwen);
    // A borrower that ended before any decode-width forward (cancelled, failed, its reply done at its prefill) leaves
    // its pools released with no lessee: the next decode-width forward reads them back whole.
    var lent = try engine.borrowLayer(last);
    lent += engine.borrowLayer(last - 1) catch |e| {
        try engine.restoreLayer(last);
        return e;
    };
    const now = read(config, &qwen);
    try engine.restoreLayer(last - 1);
    try engine.restoreLayer(last);
    errdefer std.debug.print("cooler contract on {s}: {d} B lent, union {d} B; at rest {any}, lent {any}\n", .{ if (cooler) "Sushi Cooler" else "MLX", lent, engine.unionBytes(), rest, now });
    try testing.expect(lent > 0);
    // Held off once: a reading that credits no free buffer falls by those the release parked, none by the pools again.
    for ([_][2]u64{ .{ rest.admission, now.admission }, .{ rest.beside, now.beside }, .{ rest.forward, now.forward }, .{ rest.load, now.load } }) |r| {
        try testing.expect(r[1] <= r[0]);
        try testing.expect(r[0] - r[1] < lent / 2);
    }
    // The read-back's room: the lessee's own reading counts what it takes back.
    try testing.expect(now.own > rest.own);
}

/// The DeepSeek STQ tiny on Sushi Cooler or MLX after one served request (a Cooler load's free buffers parked), at a
/// free RAM that never binds: only what the load holds moves the readings.
const LentLease = struct {
    ld: Load,
    sv: Served,
    avail_was: ?u64,
    engine: *@import("expert_stream.zig").Engine,

    fn open(self: *LentLease, dir: []const u8, cooler: bool) !void {
        const D = ContractOf("dsv41");
        try self.ld.openLight(D, dir, cooler);
        errdefer _ = self.ld.close();
        const status = @import("status.zig");
        self.avail_was = status.shared().available_mem_override;
        status.shared().available_mem_override = 1 << 40;
        errdefer status.shared().available_mem_override = self.avail_was;
        try self.sv.init(&self.ld, dir);
        errdefer self.sv.deinit();
        if (cooler) {
            const a = testing.allocator;
            const ids = try D.prompt(a, dir);
            defer a.free(ids);
            var prompt: [40]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 2) % ids.len];
            var f: u32 = 0;
            var said = try self.sv.request(&prompt, 8, &f);
            said.deinit(a);
        }
        self.engine = arch_handle.trunk(self.ld.h).expert_stream.?;
    }

    fn close(self: *LentLease) void {
        self.sv.deinit();
        @import("status.zig").shared().available_mem_override = self.avail_was;
        _ = self.ld.close();
    }
};

/// Admission's reading of what a pool's release frees, on either engine: the engine's free buffers, which a Cooler
/// admission credits, less the active bytes, MLX's and the engine's.
fn admissionReading() i64 {
    const gpu_mem = @import("gpu_mem.zig");
    return @as(i64, @intCast(gpu_mem.engineFree())) - @as(i64, @intCast(gpu_mem.activeBytes()));
}

/// One step of a pool's lease on the two last decoder layers, run from the state it starts in, and what every exit of
/// it must leave: the lent total the pools left unmapped, admission no higher than at rest.
const LentSweep = struct {
    engine: *@import("expert_stream.zig").Engine,
    config: *const model_mod.ModelConfig,
    /// The last layer, whose steps are swept, and the one before, released beside it.
    layer: [2]u16,
    /// Each pool as its release moves the reading, measured with the union workspace already made.
    pool: [2]i64 = .{ 0, 0 },
    /// What making the union workspace takes from the reading, measured on the release that makes it.
    union_read: i64 = 0,
    rest: u64 = 0,
    /// Admission read at a stranded layer, before the heal makes its workspace.
    stranded: u64 = 0,
    step: Step = .release,
    /// A host allocation index that strands the last layer: its workspace fails and its take-back too.
    strands_at: ?usize = null,
    /// The refusing allocator a step runs on. What the step makes keeps it (`PageSlab.allocator`) and is freed through
    /// it after the step, so it lives as long as the sweep, never a step's frame.
    failing: testing.FailingAllocator = undefined,

    const Step = enum { release, release_beside, read_back, heal };

    fn run(self: *LentSweep) anyerror!void {
        const e = self.engine;
        switch (self.step) {
            .release => _ = try e.borrowLayer(self.layer[0]),
            .release_beside => _ = try e.borrowLayer(self.layer[1]),
            .read_back => try e.restoreLayer(self.layer[0]),
            .heal => try e.healReleased(),
        }
    }

    /// The state the step starts from: at rest, the last layer released, or released with no union workspace.
    fn start(self: *LentSweep) !void {
        try self.toRest();
        switch (self.step) {
            .release => {},
            .release_beside, .read_back => _ = try self.engine.borrowLayer(self.layer[0]),
            .heal => {
                try self.strand();
                self.stranded = @import("billing/root.zig").admissionAvailableNow(self.config);
            },
        }
    }

    fn strand(self: *LentSweep) !void {
        const e = self.engine;
        const gpa = e.allocator;
        defer e.allocator = gpa;
        var k: usize = self.strands_at orelse 0;
        while (true) : (k += 1) {
            if (k > 10_000) return error.NeverStranded;
            try self.toRest();
            self.failing = testing.FailingAllocator.init(gpa, .{ .fail_index = k });
            e.allocator = self.failing.allocator();
            _ = e.borrowLayer(self.layer[0]) catch 0;
            e.allocator = gpa;
            if (e.isBorrowed(self.layer[0]) and e.grouped_union.len == 0) break;
        }
        self.strands_at = k;
    }

    fn toRest(self: *LentSweep) !void {
        const e = self.engine;
        try e.healReleased();
        for (self.layer) |li| try e.restoreLayer(li);
        try testing.expectEqual(@as(u64, 0), @import("gpu_mem.zig").lentBytes());
    }

    /// The lent total is the bytes the released pools left unmapped, measured, and at a stranded layer at least those
    /// and the workspace its heal makes; admission reads no more than at rest, and what it read at a stranded layer
    /// still fits once the heal has made the workspace.
    fn check(self: *LentSweep, refused: []const u8, k: u64) !void {
        const e = self.engine;
        var unmapped: i64 = 0;
        for (self.layer, self.pool) |li, bytes| {
            if (e.isBorrowed(li)) unmapped += bytes;
        }
        const stranded = unmapped > 0 and e.grouped_union.len == 0;
        const lent: i64 = @intCast(@import("gpu_mem.zig").lentBytes());
        const now = @import("billing/root.zig").admissionAvailableNow(self.config);
        errdefer std.debug.print("{t} with {s} {d} refused: released {any}, union {}; lent {d} B, pools unmapped {d} B, union {d} B; admission at rest {d}, stranded {d}, now {d}\n", .{
            self.step, refused, k, .{ e.isBorrowed(self.layer[0]), e.isBorrowed(self.layer[1]) }, e.grouped_union.len != 0, lent, unmapped, self.union_read, self.rest, self.stranded, now,
        });
        // Never under. Over by at most a page, from one cause: MLX's active bytes are the process's, and MLX frees a
        // finished command buffer's temporaries on its completion thread, which can land inside a release's reading
        // after the synchronize before it (116 B once on MLX); it can only free, so it never reads under.
        if (stranded) {
            try testing.expect(lent >= unmapped + self.union_read);
        } else {
            try testing.expect(lent >= unmapped);
            try testing.expect(lent - unmapped <= 16 << 10);
        }
        try testing.expect(now <= self.rest);
        if (self.step == .heal) try testing.expect(now >= self.stranded);
    }

    /// Each site of `F` (`mlx.fault`, `mlx.engine.fault`) the step reaches refused once, at its first ask.
    fn sweepSites(self: *LentSweep, comptime F: type, name: []const u8) !void {
        const a = testing.allocator;
        try self.start();
        F.sites = .{ .lasts = false };
        defer F.sites = .{};
        const ks = try mlx.sweepPoints(a, &F.sites, self, run);
        defer a.free(ks);
        try self.check("nothing", 0);
        for (ks) |k| {
            try self.start();
            F.arm(k);
            self.run() catch {};
            const fired = if (comptime F == mlx.fault) F.didFire() else !F.armed();
            F.disarm();
            var msg: [300]u8 = undefined;
            _ = mlx.takeError(&msg);
            try testing.expect(fired);
            try self.check(name, k);
        }
    }

    /// Every host allocation from the k-th on refused, k from 0 until the step needs none: a refused step's take-back,
    /// or a heal's restore after its workspace, is refused too.
    fn sweepHost(self: *LentSweep) !void {
        const e = self.engine;
        const gpa = e.allocator;
        defer e.allocator = gpa;
        var k: usize = 0;
        while (true) : (k += 1) {
            try self.start();
            self.failing = testing.FailingAllocator.init(gpa, .{ .fail_index = k });
            e.allocator = self.failing.allocator();
            const r = self.run();
            e.allocator = gpa;
            try self.check("every host allocation from", k);
            if (!self.failing.has_induced_failure) return r;
        }
    }
};

test "cooler contract: every exit of a DeepSeek pool's release, read-back and heal, one refused step or two included, and of an unload mid-lease, on Sushi Cooler and on MLX, publishes as lent what the pools left free in admission's reading and, at a stranded layer, the workspace its heal makes, and admission never reads more than at rest nor than a heal leaves" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    defer mlx.engine.fault.disarm();
    defer mlx.fault.disarm();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    var ran = false;
    for ([_]bool{ true, false }) |cooler| {
        {
            var cfg = try contract.prepareConfig(D, dir, cooler);
            const on_ledger = @import("billing/ledger_plan.zig").ledgerArch(&cfg);
            cfg.deinit(testing.allocator);
            if (on_ledger) continue;
        }
        try lentSweep(dir, cooler);
        ran = true;
    }
    if (!ran) return error.SkipZigTest;
}

fn lentSweep(dir: []const u8, cooler: bool) !void {
    const gpu_mem = @import("gpu_mem.zig");
    var lease: LentLease = undefined;
    try lease.open(dir, cooler);
    var open = true;
    defer if (open) lease.close();
    const e = lease.engine;
    errdefer std.debug.print("on {s}\n", .{if (cooler) "Sushi Cooler" else "MLX"});
    if (e.layers.len - e.borrow_from < 2) return error.SkipZigTest;
    const last: u16 = @intCast(e.layers.len - 1);
    var sw: LentSweep = .{ .engine = e, .config = &lease.ld.config, .layer = .{ last, last - 1 } };
    // Each pool alone: released beside the other, which made the union workspace. The least of three: a free MLX
    // makes off its thread only adds to a reading (`check`).
    for (0..2) |i| {
        sw.pool[i] = std.math.maxInt(i64);
        for (0..3) |_| {
            _ = try e.borrowLayer(sw.layer[1 - i]);
            const before = admissionReading();
            _ = try e.borrowLayer(sw.layer[i]);
            sw.pool[i] = @min(sw.pool[i], admissionReading() - before);
            try sw.toRest();
        }
        try testing.expect(sw.pool[i] > 0);
    }
    // The first release makes the union workspace out of its pool.
    const before = admissionReading();
    _ = try e.borrowLayer(sw.layer[0]);
    sw.union_read = sw.pool[0] - (admissionReading() - before);
    try sw.toRest();
    try testing.expect(sw.union_read > 0);
    sw.rest = @import("billing/root.zig").admissionAvailableNow(sw.config);
    for (std.meta.tags(LentSweep.Step)) |step| {
        sw.step = step;
        try sw.sweepSites(mlx.engine.fault, "pool buffer");
        try sw.sweepSites(mlx.fault, "checked call");
        try sw.sweepHost();
    }
    try sw.toRest();
    // An unload mid-lease takes its engine's share out of the process's total.
    _ = try e.borrowLayer(sw.layer[0]);
    _ = try e.borrowLayer(sw.layer[1]);
    try sw.check("nothing", 0);
    open = false;
    lease.close();
    try testing.expectEqual(@as(u64, 0), gpu_mem.lentBytes());
}

test "cooler contract: a DeepSeek read-back holds the union workspace beside the pools it takes back, on Sushi Cooler and on MLX, and admission read during the lease never exceeds what is free through it" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    var ran = false;
    for ([_]bool{ true, false }) |cooler| {
        {
            var cfg = try contract.prepareConfig(D, dir, cooler);
            const on_ledger = @import("billing/ledger_plan.zig").ledgerArch(&cfg);
            cfg.deinit(testing.allocator);
            if (on_ledger) continue;
        }
        try readBackHoldsUnion(dir, cooler);
        ran = true;
    }
    if (!ran) return error.SkipZigTest;
}

fn readBackHoldsUnion(dir: []const u8, cooler: bool) !void {
    const bills = @import("billing/root.zig");
    var lease: LentLease = undefined;
    try lease.open(dir, cooler);
    defer lease.close();
    const e = lease.engine;
    if (e.layers.len - e.borrow_from < 3) return error.SkipZigTest;
    const config = &lease.ld.config;
    const last: u16 = @intCast(e.layers.len - 1);
    // The first release makes the union workspace; the middle layer stays lent through the read-back of the other two,
    // so the read-back's whole window, the union held beside every pool back, can be read before the union drops.
    const order = [_]u16{ last, last - 1, last - 2 };
    defer for (order) |li| e.restoreLayer(li) catch {};
    for (order) |li| _ = try e.borrowLayer(li);
    const admitted = bills.admissionAvailableNow(config);
    for ([_]u16{ last, last - 2 }) |li| {
        try e.restoreLayer(li);
        const free = bills.admissionAvailableNow(config);
        errdefer std.debug.print("on {s}, read back layer {d}: admission during the lease {d}, through the read-back {d} (union {d} B)\n", .{ if (cooler) "Sushi Cooler" else "MLX", li, admitted, free, e.unionBytes() });
        try testing.expect(e.grouped_union.len != 0);
        try testing.expect(admitted <= free);
    }
}

test "cooler contract: a second DeepSeek model's own lessee reading counts only its own lent pools free, not the first model's, on Sushi Cooler and on MLX" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    const dir2 = std.mem.span(std.c.getenv("DSV41_STQ_TINY_PM") orelse return error.SkipZigTest);
    // Each engine is read whatever the other said.
    var failed: ?anyerror = null;
    var ran = false;
    for ([_]bool{ true, false }) |cooler| {
        {
            var cfg = try contract.prepareConfig(D, dir, cooler);
            const on_ledger = @import("billing/ledger_plan.zig").ledgerArch(&cfg);
            cfg.deinit(testing.allocator);
            if (on_ledger) continue;
        }
        ran = true;
        twoLessees(dir, dir2, cooler) catch |e| {
            if (e == error.SkipZigTest) return e;
            failed = failed orelse e;
        };
    }
    if (failed) |e| return e;
    if (!ran) return error.SkipZigTest;
}

fn twoLessees(dir: []const u8, dir2: []const u8, cooler: bool) !void {
    const own = @import("dsv41/dsv41_bill.zig").dsv41Headroom;
    var lease: LentLease = undefined;
    try lease.open(dir, cooler);
    defer lease.close();
    var other: Load = undefined;
    try other.openLight(ContractOf("dsv41"), dir2, cooler);
    defer _ = other.close();
    const e = lease.engine;
    if (e.layers.len - e.borrow_from < 3) return error.SkipZigTest;
    const last: u16 = @intCast(e.layers.len - 1);
    // The union workspace made first, so only the pools move the readings.
    _ = try e.borrowLayer(last - 2);
    defer e.restoreLayer(last - 2) catch {};
    const rest = .{ own(&lease.ld.config).bound(), own(&other.config).bound() };
    var lent = try e.borrowLayer(last);
    lent += try e.borrowLayer(last - 1);
    const now = .{ own(&lease.ld.config).bound(), own(&other.config).bound() };
    try e.restoreLayer(last - 1);
    try e.restoreLayer(last);
    errdefer std.debug.print("on {s}: {d} B lent by the first model; its own reading {d} -> {d}, the second's {d} -> {d}\n", .{ if (cooler) "Sushi Cooler" else "MLX", lent, rest[0], now[0], rest[1], now[1] });
    try testing.expect(lent > 0);
    // The lessee's read-back takes its own pools back; another model's borrow or read-back would take them twice.
    try testing.expect(now[0] > rest[0]);
    try testing.expect(now[1] <= rest[1] + lent / 2);
}

/// One request prefilled under `LeaseProbe`, so its wide chunk released decoder pools, and decoding.
const LeasedDecode = struct {
    sv: Served,
    slot: *Served.scheduler.Slot,

    fn begin(self: *LeasedDecode, ld: *Load, dir: []const u8, prompt: []const u32) !void {
        const scheduler = Served.scheduler;
        try self.sv.init(ld, dir);
        errdefer self.sv.deinit();
        const sch = &self.sv.sch;
        self.slot = try sch.submit(.{ .model = self.sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 8 });
        _ = sch.pending.orderedRemove(0);
        errdefer {
            sch.complete(self.slot);
            sch.deinitCleanupQueueForTest();
        }
        try scheduler.runPrefill(sch, self.slot);
        if (!scheduler.postPrefillTerminal(sch, self.slot)) try sch.decoding.append(testing.allocator, self.slot);
    }

    fn tick(self: *LeasedDecode) void {
        const scheduler = Served.scheduler;
        var one = [_]*scheduler.Slot{self.slot};
        if (self.slot.joinsTick()) scheduler.runDecodeTick(&self.sv.sch, &one) catch |e| self.slot.markError(@errorName(e));
    }

    fn end(self: *LeasedDecode) void {
        const sch = &self.sv.sch;
        sch.complete(self.slot);
        sch.deinitCleanupQueueForTest();
        self.sv.deinit();
    }
};

test "cooler contract: a DeepSeek decode whose read-back of a released pool is refused decodes through the union workspace and says the same tokens" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    defer mlx.engine.fault.disarm();
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const a = testing.allocator;
    const ids = try D.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.openLight(D, dir, true);
    defer _ = ld.close();
    const borrow = @import("dsv41/dsv41_borrow.zig");
    const xfm = arch_handle.trunk(ld.h);
    const engine = xfm.expert_stream.?;
    const m = @import("dsv41/dsv41_state.zig").modelOf(xfm).?;
    // One 2048-row chunk and the held-back span: the chunk's need less half a pool is the free memory, so it releases a
    // pool, and the first decode step finds room to read it back.
    ld.config.pinned_prefill_chunk = 2048;
    var long: [2048]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
    const wide = leasedPrefillRows(&ld.config, &long);
    const need = borrow.prefillNeed(&m.cfg, @import("cooler_side.zig").onEngine(&ld.config), wide, wide);
    LeaseProbe.engine = engine;
    defer LeaseProbe.engine = null;
    const at_prefill = need - engine.poolBytes(@intCast(engine.layers.len - 1)) / 2;
    // Once the prefill's working set is free again, the decode has its own cap and the union workspace beside the pools.
    const at_decode = @max(at_prefill, m.cfg.forwardCap(1, long.len + 1) + engine.unionBytes());
    LeaseProbe.base = at_prefill;
    borrow.headroom_fn = &LeaseProbe.headroom;
    defer borrow.headroom_fn = null;
    const Released = struct {
        fn count(e: *const @import("expert_stream.zig").Engine) usize {
            var n: usize = 0;
            for (e.borrow_from..e.layers.len) |li| n += @intFromBool(e.isBorrowed(@intCast(li)));
            return n;
        }
    };
    var want: std.ArrayList(u32) = .empty;
    defer want.deinit(a);
    {
        var r: LeasedDecode = undefined;
        try r.begin(&ld, dir, &long);
        defer r.end();
        try testing.expect(Released.count(engine) >= 2);
        LeaseProbe.base = at_decode;
        r.tick();
        try testing.expectEqual(@as(usize, 0), Released.count(engine));
        while (r.slot.joinsTick()) r.tick();
        try testing.expect(r.slot.error_code == null);
        try want.appendSlice(a, r.slot.legacy_gen.?.generated_ids.items);
    }
    const Probe = struct {
        ld: *Load,
        dir: []const u8,
        long: []const u32,
        at_prefill: u64,
        at_decode: u64,
        fn go(q: @This()) anyerror!void {
            mlx.engine.fault.sites.paused = true;
            var r: LeasedDecode = undefined;
            LeaseProbe.base = q.at_prefill;
            try r.begin(q.ld, q.dir, q.long);
            defer r.end();
            LeaseProbe.base = q.at_decode;
            LeaseProbe.mark = true;
            defer LeaseProbe.mark = false;
            LeaseProbe.marked = 0;
            r.tick();
            try testing.expect(LeaseProbe.marked >= 2);
        }
    };
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(a);
    const points = try contract.firstAsks(a, &seen, D, Probe{ .ld = &ld, .dir = dir, .long = &long, .at_prefill = at_prefill, .at_decode = at_decode }, Probe.go);
    defer a.free(points);
    try testing.expect(points.len > 0);
    // Each distinct site is refused at its first ask: the layer stays released with the union workspace, and the request
    // decodes through it to the same tokens.
    for (points, 0..) |pt, k| {
        var r: LeasedDecode = undefined;
        LeaseProbe.base = at_prefill;
        try r.begin(&ld, dir, &long);
        defer r.end();
        LeaseProbe.base = at_decode;
        LeaseProbe.arm_pt = pt;
        defer LeaseProbe.arm_pt = null;
        r.tick();
        try testing.expect(LeaseProbe.arm_pt == null);
        try testing.expect(!mlx.engine.fault.armed() or !pt.strict);
        mlx.engine.fault.disarm();
        while (r.slot.joinsTick()) r.tick();
        errdefer std.debug.print("site {d} of the read-back's {d} refused: {?s}\n", .{ k, points.len, r.slot.error_code });
        try testing.expect(r.slot.error_code == null);
        try testing.expectEqualSlices(u32, want.items, r.slot.legacy_gen.?.generated_ids.items);
    }
}

/// A box with room for every forward. At a request's first read, after its first forward installed its cap, it records
/// the room that cap leaves, the need it was installed for, and whether a stranded layer was healed by then.
const HealProbe = struct {
    var engine: ?*@import("expert_stream.zig").Engine = null;
    var read: bool = false;
    var room: u64 = 0;
    var need: u64 = 0;
    var healed: bool = false;

    fn headroom(_: *const model_mod.ModelConfig) @import("billing/policy.zig").Headroom {
        if (!read) {
            read = true;
            room = (mlx.engine.poolLimit() orelse std.math.maxInt(u64)) -| (mlx.engine.poolTotal() - mlx.engine.poolFree());
            need = @import("dsv41/dsv41_borrow.zig").forward_need;
            healed = engine.?.grouped_union.len != 0;
        }
        return .{ .live = 1 << 40 };
    }
};

test "cooler contract: a DeepSeek layer left released with no union workspace is healed under the resting cap a request's end leaves, before the next forward installs its cap, which keeps the forward's whole bill" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const a = testing.allocator;
    const ids = try D.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.openLight(D, dir, true);
    defer _ = ld.close();
    const borrow = @import("dsv41/dsv41_borrow.zig");
    const engine = arch_handle.trunk(ld.h).expert_stream.?;
    var sv: Served = undefined;
    try sv.init(&ld, dir);
    defer sv.deinit();
    var prompt: [80]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = ids[(i * 5 + 2) % ids.len];
    var restored: u32 = 0;
    // A request's end leaves its resting cap in force: the cap the next request's heal runs under.
    var first = try sv.request(&prompt, 4, &restored);
    first.deinit(a);

    // Every host allocation from the swept one on fails, so a release whose workspace fails cannot take its pool back.
    const last: u16 = @intCast(engine.layers.len - 1);
    const gpa = engine.allocator;
    defer engine.allocator = gpa;
    var fail_index: usize = 0;
    // What a refused borrow makes keeps this allocator and is freed through it later: it outlives the loop.
    var failing: testing.FailingAllocator = undefined;
    while (!engine.isBorrowed(last) or engine.grouped_union.len != 0) : (fail_index += 1) {
        if (engine.isBorrowed(last)) try engine.restoreLayer(last);
        failing = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        engine.allocator = failing.allocator();
        _ = engine.borrowLayer(last) catch 0;
        engine.allocator = gpa;
        try testing.expect(fail_index < 10_000);
    }

    HealProbe.engine = engine;
    HealProbe.read = false;
    defer HealProbe.engine = null;
    borrow.headroom_fn = &HealProbe.headroom;
    defer borrow.headroom_fn = null;
    prompt[0] = ids[1];
    var second = try sv.request(&prompt, 4, &restored);
    second.deinit(a);
    try testing.expect(HealProbe.read and HealProbe.healed);
    try testing.expect(!engine.isBorrowed(last));
    // The heal's lasting buffers are in use before the forward's cap goes in, so the cap's room is its need, whole.
    try testing.expectEqual(HealProbe.need, HealProbe.room);
}

/// `LeaseProbe` that also records, at a decode forward's reads (one before each read-back), the pool's bytes in use and
/// the room its cap leaves.
const ReadBackProbe = struct {
    var on: bool = false;
    var reads: usize = 0;
    var in_use: [64]u64 = @splat(0);
    var room: u64 = 0;

    fn headroom(c: *const model_mod.ModelConfig) @import("billing/policy.zig").Headroom {
        if (on and reads < in_use.len) {
            const used = mlx.engine.poolTotal() - mlx.engine.poolFree();
            if (reads == 0) room = (mlx.engine.poolLimit() orelse std.math.maxInt(u64)) -| used;
            in_use[reads] = used;
            reads += 1;
        }
        return LeaseProbe.headroom(c);
    }
};

test "cooler contract: a DeepSeek decode forward reads back every pool its prefill released under its own cap, each read-back keeping only its bank's meta table and resident map in the engine's pool" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const a = testing.allocator;
    const ids = try D.prompt(a, dir);
    defer a.free(ids);
    var ld: Load = undefined;
    try ld.openLight(D, dir, true);
    defer _ = ld.close();
    const borrow = @import("dsv41/dsv41_borrow.zig");
    const pool_class = @import("tensor/pool_class.zig");
    const xfm = arch_handle.trunk(ld.h);
    const engine = xfm.expert_stream.?;
    const m = @import("dsv41/dsv41_state.zig").modelOf(xfm).?;
    ld.config.pinned_prefill_chunk = 2048;
    var long: [2048]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
    const wide = leasedPrefillRows(&ld.config, &long);
    const need = borrow.prefillNeed(&m.cfg, @import("cooler_side.zig").onEngine(&ld.config), wide, wide);
    LeaseProbe.engine = engine;
    defer LeaseProbe.engine = null;
    LeaseProbe.base = need - engine.poolBytes(@intCast(engine.layers.len - 1)) / 2;
    borrow.headroom_fn = &ReadBackProbe.headroom;
    defer borrow.headroom_fn = null;
    var r: LeasedDecode = undefined;
    try r.begin(&ld, dir, &long);
    defer r.end();
    // Once the prefill's working set is free again, the decode has its own cap and the union workspace beside the pools.
    LeaseProbe.base = @max(LeaseProbe.base, m.cfg.forwardCap(1, long.len + 1) + engine.unionBytes());
    var released: std.ArrayList(u16) = .empty;
    defer released.deinit(a);
    for (engine.borrow_from..engine.layers.len) |li| if (engine.isBorrowed(@intCast(li))) try released.append(a, @intCast(li));
    try testing.expect(released.items.len >= 2);
    ReadBackProbe.on = true;
    ReadBackProbe.reads = 0;
    r.tick();
    ReadBackProbe.on = false;
    try testing.expect(r.slot.error_code == null);
    for (released.items) |li| try testing.expect(!engine.isBorrowed(li));
    try testing.expectEqual(released.items.len, ReadBackProbe.reads);
    // The read-backs ran under the decode forward's cap: a one-row forward ending a token past the prompt.
    try testing.expectEqual(m.cfg.forwardCap(1, long.len + 1), ReadBackProbe.room);
    // Read-back i lies between reads i and i + 1; the last one also drops the union workspace, so it is not counted.
    // Its pool's slabs are host pages the engine wraps, outside the cap: only the meta table and the map stay in use.
    for (released.items[0 .. released.items.len - 1], 0..) |li, i| {
        const layer = &engine.layers[li];
        const meta = layer.grouped.?.cache_ragged.meta;
        const map = layer.resident_map;
        var kept = pool_class.poolBytes(mlx.mlx_array_size(meta) * mlx.mlx_array_itemsize(meta));
        if (map.ctx != null) kept += pool_class.poolBytes(mlx.mlx_array_size(map) * mlx.mlx_array_itemsize(map));
        const grew = ReadBackProbe.in_use[i + 1] -| ReadBackProbe.in_use[i];
        errdefer std.debug.print("layer {d}: the read-back kept {d} B in the engine's pool; its meta table and map take {d} B\n", .{ li, grew, kept });
        try testing.expect(grew <= kept);
    }
}

test "cooler contract: a DeepSeek request admitted while an earlier borrower's pools stay lent has its margin moved by the pools once: held off, and not taken out of the lendable too" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const bills_machine = @import("billing/machine.zig");
    const borrow = @import("dsv41/dsv41_borrow.zig");
    var lease: LentLease = undefined;
    try lease.open(dir, true);
    defer lease.close();
    const engine = lease.engine;
    const config = &lease.ld.config;
    const m = @import("dsv41/dsv41_state.zig").modelOf(arch_handle.trunk(lease.ld.h)).?;
    const ceil_was = bills_machine.staticCeilingOverride().*;
    defer bills_machine.staticCeilingOverride().* = ceil_was;
    bills_machine.staticCeilingOverride().* = 256 << 30;
    if (engine.layers.len - engine.borrow_from < 3) return error.SkipZigTest;
    const last: u16 = @intCast(engine.layers.len - 1);
    // The union workspace made before the reading at rest, as `lentHeldOff` does: only the pools move the readings.
    _ = try engine.borrowLayer(last - 2);
    defer engine.restoreLayer(last - 2) catch {};
    // A prompt whose prefill working set passes what the pools lend at rest, so the prefill term binds the bill.
    const on = @import("cooler_side.zig").onEngine(config);
    var seq: u64 = 2048;
    var chunk: u64 = 2048;
    const mt: u32 = 8;
    const borrowable_rest = bills_policy.borrowableBytes(config);
    while (m.cfg.forwardCapOn(on, bills_ledger.requestForwardRows(config, seq, chunk, 0), seq) -| borrowable_rest <= m.cfg.forwardCap(borrow.verify_rows, seq + mt + borrow.verify_rows) + (64 << 20)) {
        if (seq >= 1 << 20) return error.SkipZigTest;
        seq *= 2;
        chunk = @min(seq, 8192);
    }
    const need_rest = bills_mlx.prefillNeededAtChunk(config, seq, mt, 8, chunk, .{});
    const avail_rest = bills.admissionAvailableNow(config);
    const own_rest = @import("dsv41/dsv41_bill.zig").dsv41Headroom(config).bound();
    var lent = try engine.borrowLayer(last);
    lent += engine.borrowLayer(last - 1) catch |e| {
        try engine.restoreLayer(last);
        return e;
    };
    const need_lent = bills_mlx.prefillNeededAtChunk(config, seq, mt, 8, chunk, .{});
    const avail_lent = bills.admissionAvailableNow(config);
    const own_lent = @import("dsv41/dsv41_bill.zig").dsv41Headroom(config).bound();
    const borrowable_lent = bills_policy.borrowableBytes(config);
    try engine.restoreLayer(last - 1);
    try engine.restoreLayer(last);
    const margin_rest: i64 = @as(i64, @intCast(avail_rest)) - @as(i64, @intCast(need_rest));
    const margin_lent: i64 = @as(i64, @intCast(avail_lent)) - @as(i64, @intCast(need_lent));
    errdefer std.debug.print("double hold: seq {d} chunk {d}: lent {d} B; borrowable {d} -> {d}; need {d} -> {d} (+{d}); available {d} -> {d} (-{d}); margin {d} -> {d} (moved {d}); lessee's own headroom {d} -> {d}\n", .{
        seq, chunk, lent, borrowable_rest, borrowable_lent, need_rest, need_lent, need_lent -| need_rest, avail_rest, avail_lent, avail_rest -| avail_lent, margin_rest, margin_lent, margin_rest - margin_lent, own_rest, own_lent,
    });
    try testing.expect(lent > 0);
    // The verdict on a box whose free RAM binds the live ceiling: the request fits at rest by half the lent bytes; with
    // the pools lent, the RAM they left is free again (the reclaimable pages rise by what the footprint fell).
    {
        const gm = @import("gpu_mem.zig");
        const status = @import("status.zig");
        const avail_was = status.shared().available_mem_override;
        defer status.shared().available_mem_override = avail_was;
        // No declared wired limit, so the free RAM the override names is the live ceiling on every box.
        const mb_was = @import("billing/machine.zig").wiredLimitMbOverride().*;
        defer @import("billing/machine.zig").wiredLimitMbOverride().* = mb_was;
        @import("billing/machine.zig").wiredLimitMbOverride().* = 0;
        const r0: u64 = 4 << 30;
        status.shared().available_mem_override = r0;
        const a0 = bills.admissionAvailableNow(config);
        const n0 = bills_mlx.prefillNeededAtChunk(config, seq, mt, 8, chunk, .{});
        const fp_rest = gm.activeBytes() + gm.cacheBytes();
        const r_rest: u64 = r0 + n0 + lent / 2 - a0;
        status.shared().available_mem_override = r_rest;
        const fits_rest = bills_mlx.prefillNeededAtChunk(config, seq, mt, 8, chunk, .{}) <= bills.admissionAvailableNow(config);
        const at_rest = bills.admissionAvailableNow(config);
        _ = try engine.borrowLayer(last);
        _ = try engine.borrowLayer(last - 1);
        const fp_lent = gm.activeBytes() + gm.cacheBytes();
        status.shared().available_mem_override = r_rest + (fp_rest -| fp_lent);
        const need_v = bills_mlx.prefillNeededAtChunk(config, seq, mt, 8, chunk, .{});
        const at_lent = bills.admissionAvailableNow(config);
        const fits_lent = need_v <= at_lent;
        const lessee_room = @import("dsv41/dsv41_bill.zig").dsv41Headroom(config).bound();
        try engine.restoreLayer(last - 1);
        try engine.restoreLayer(last);
        errdefer std.debug.print("double hold verdict: footprint {d} -> {d}; at rest available {d}, need {d}, fits {}; with the pools lent available {d}, need {d}, fits {}; the lessee's own headroom then {d} B (its prefill working set {d} B, the lendable left {d} B)\n", .{ fp_rest, fp_lent, at_rest, n0, fits_rest, at_lent, need_v, fits_lent, lessee_room, m.cfg.forwardCapOn(on, bills_ledger.requestForwardRows(config, seq, chunk, 0), seq), borrowable_lent });
        try testing.expect(fits_rest);
        try testing.expect(fits_lent);
    }
    // Held off once (`lentHeldOff`: "a reading that credits no free buffer falls by those the release parked, none by
    // the pools again"): the request's prefill runs over the released pools as their lessee (`leaseHolderHeadroomNow`
    // counts them free), so its verdict may not move by the pools a second time through the lendable term.
    try testing.expect(margin_rest - margin_lent < @as(i64, @intCast(lent / 2)));
}

test "cooler contract: a DeepSeek prefill's chunk width holds where it held before its own pools were left lent: the pools move its verdict once" {
    try mlx.requireGpu();
    const D = ContractOf("dsv41");
    if (comptime !@hasDecl(D, "prompt")) return error.SkipZigTest;
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest);
    try requirePoolCapDir(D, dir);
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const bills_machine = @import("billing/machine.zig");
    var lease: LentLease = undefined;
    try lease.open(dir, true);
    defer lease.close();
    const engine = lease.engine;
    const config = &lease.ld.config;
    // The working set is the ceiling the width reads, whatever wired limit the box declares.
    const ceil_was = bills_machine.staticCeilingOverride().*;
    const wired_was = bills_machine.wiredLimitMbOverride().*;
    defer bills_machine.staticCeilingOverride().* = ceil_was;
    defer bills_machine.wiredLimitMbOverride().* = wired_was;
    bills_machine.wiredLimitMbOverride().* = 0;
    if (engine.layers.len - engine.borrow_from < 3) return error.SkipZigTest;
    try testing.expect(bills_ledger.adaptivePrefillChunkEnabled(config));
    const last: u16 = @intCast(engine.layers.len - 1);
    _ = try engine.borrowLayer(last - 2);
    defer engine.restoreLayer(last - 2) catch {};
    const chunk: u32 = 2048;
    const Pick = struct {
        fn at(c: *const model_mod.ModelConfig, ceiling: u64) u32 {
            @import("billing/machine.zig").staticCeilingOverride().* = ceiling;
            var st: @import("mtp_plan.zig").AdaptiveWidthState = .{};
            return @import("billing/root.zig").adaptivePrefillWidthNow(c, 8, 0, chunk, chunk, &st, 0);
        }
    };
    // The ceiling at which the width just holds at rest: the pools still to release are what its chunk takes from.
    var lo: u64 = 0;
    var hi: u64 = 256 << 30;
    try testing.expectEqual(chunk, Pick.at(config, hi));
    try testing.expect(Pick.at(config, lo) < chunk);
    while (hi - lo > 1 << 10) {
        const mid = lo + (hi - lo) / 2;
        if (Pick.at(config, mid) == chunk) hi = mid else lo = mid;
    }
    const edge = hi;
    const borrowable_rest = bills_policy.borrowableBytes(config);
    var lent = try engine.borrowLayer(last);
    lent += engine.borrowLayer(last - 1) catch |e| {
        try engine.restoreLayer(last);
        return e;
    };
    // Lent pools are held off in the reading and netted out of the cost: the ceiling that held the width holds it still.
    const picked = Pick.at(config, edge + lent / 4);
    const borrowable_lent = bills_policy.borrowableBytes(config);
    try engine.restoreLayer(last - 1);
    try engine.restoreLayer(last);
    errdefer std.debug.print("lent width: {d} B lent, borrowable {d} -> {d}; the width held at {d} at rest under a {d} B ceiling, with the pools lent under {d} B: {d}\n", .{ lent, borrowable_rest, borrowable_lent, chunk, edge, edge + lent / 4, picked });
    try testing.expect(lent > 0);
    try testing.expectEqual(chunk, picked);
}

test "cooler contract: a pool refusal in one request of a mixed tick fails that request alone by its name and leaves the others their solo tokens" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try contract.heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var b: [3][64]u32 = undefined;
            var p: [3][]u32 = undefined;
            for (&b, 0..) |*x, i| {
                p[i] = x[0 .. 21 + 9 * i];
                for (p[i], 0..) |*t, k| t.* = ids[(k * (7 + 2 * i) + i + 2) % ids.len];
            }
            const seeded: SamplingParams = .{ .temperature = 0.8, .top_k = 20, .seed = 5 };
            const penalised: SamplingParams = .{ .temperature = 0.0, .presence_penalty = 0.5 };
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(testing.allocator);
            // A penalised request decodes serially and two speculative ones run their own rounds: three forwards a tick.
            try MixedTick.faultSweep(Q, &sv, &.{ .{ .prompt = p[0], .n = 4, .sampling = penalised }, .{ .prompt = p[1], .n = 4, .mtp = true }, .{ .prompt = p[2], .n = 4, .mtp = true, .sampling = seeded } }, &seen);
            // One of them leaves after two ticks: the sites its commit and drain between the others' ticks add.
            try MixedTick.faultSweep(Q, &sv, &.{ .{ .prompt = p[0], .n = 4, .sampling = penalised }, .{ .prompt = p[1], .n = 4, .mtp = true, .cancel_at = 2 }, .{ .prompt = p[2], .n = 4, .mtp = true, .sampling = seeded } }, &seen);
        }
    }.run);
}

test "cooler contract: a served request, plain or speculative, solo or joined, short or past a chunk, holds no more in use than the exact part of its bill" {
    try eachQwenServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const bills_policy = @import("billing/policy.zig");
            const bills_mlx = @import("billing/legacy_mlx.zig");
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.shared().active;
            defer depth_bounds.shared().active = saved;
            const ld = try contract.heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const c = &ld.config;
            const kv = bills_policy.configuredKvQuantFor(c);
            const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
            const chunk: u64 = c.prefillStartWidth();
            // The unnamed small tensors of a request: well under one recurrent state set.
            const small: u64 = 4 << 20;
            const long = try a.alloc(u32, chunk + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[(i * 7) % ids.len];
            var other: [9]u32 = undefined;
            for (&other, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            var over: usize = 0;
            const Ask = struct { sv: *Served, prompts: []const []const u32, n: u32, mtp: bool };
            // Depth 1 verifies two rows (the fold), depth 6 seven (the replay).
            for ([_]?u32{ null, 1, 6 }) |depth| for ([_][]const u32{ ids[0..@min(ids.len, 9)], long }) |p| for ([_]usize{ 1, 2 }) |rows| {
                if (rows == 2 and p.len > 9) continue;
                const mtp = depth != null;
                const n: u32 = if (depth) |d| (if (d >= 6) 7 else 3) else 3;
                if (depth) |d| depth_bounds.shared().active = .{ .min = d, .max = d };
                defer depth_bounds.shared().active = saved;
                const prompts = [2][]const u32{ p, &other };
                var exact: u64 = 0;
                for (prompts[0..rows]) |q| exact += bills_mlx.requestHeldBytes(c, q.len, n, kv_bits, chunk, .{ .mtp_on = mtp });
                const asked = try inUsePeak(Ask{ .sv = &sv, .prompts = prompts[0..rows], .n = n, .mtp = mtp }, struct {
                    fn go(q: Ask) !void {
                        if (q.prompts.len == 1) {
                            var f: u32 = 0;
                            var got = try q.sv.requestWith(q.prompts[0], q.n, .{ .temperature = 0.0 }, q.mtp, &f);
                            got.deinit(testing.allocator);
                        } else {
                            var o: [2]std.ArrayList(u32) = undefined;
                            try servedRows(q.sv, q.prompts[0..2].*, q.n, q.mtp, &o);
                            for (&o) |*x| x.deinit(testing.allocator);
                        }
                    }
                }.go);
                if (asked > exact + small) {
                    over += 1;
                    std.debug.print("cooler contract: {s}: {d} row(s) of a {d}-token prompt + {d}, depth {?d}: {d} KB in use at the peak, {d} KB past the exact bill ({d} KB)\n", .{ dir, rows, p.len, n, depth, asked >> 10, (asked - exact) >> 10, exact >> 10 });
                }
            };
            try testing.expectEqual(@as(usize, 0), over);
        }
    }.run);
}

test "cooler contract: a long reserved request, plain or speculative, holds no more than its admission bill, prefill and decode" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "prompt") or !@hasDecl(Q, "specOptions")) return error.SkipZigTest;
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    var ran = false;
    for ([_][:0]const u8{ "QWEN4_STQ_TINY", "QWEN4_TEST_MODEL" }) |env| {
        if (!fixtureChosen(selection(), env)) continue;
        const dir = std.mem.span(std.c.getenv(env) orelse continue);
        if (try requestWithinBillOn(Q, dir)) ran = true;
    }
    if (!ran) return error.SkipZigTest;
}

/// A greedy request's slot, submitted and prefilled as the inference loop runs it (`failPrefill` on a failure).
/// `refuse`: every pool buffer its prefill asks for is refused, as when it meets a full pool.
fn servedAdmit(sv: *Served, prompt: []const u32, n: u32, refuse: bool) !*Served.scheduler.Slot {
    const scheduler = Served.scheduler;
    const sch = &sv.sch;
    const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = n });
    for (sch.pending.items, 0..) |p, k| if (p == slot) {
        _ = sch.pending.orderedRemove(k);
        break;
    };
    const prefilled = blk: {
        if (refuse) mlx.engine.fault.armEvery();
        defer mlx.engine.fault.disarm();
        break :blk scheduler.runPrefill(sch, slot);
    };
    prefilled catch |e| scheduler.failPrefill(slot, e);
    if (!scheduler.postPrefillTerminal(sch, slot)) try sch.decoding.append(testing.allocator, slot);
    return slot;
}

/// One decode tick of the scheduler's decoding slots, as the inference loop runs it (`failTick` on a failure).
fn servedTick(sv: *Served) void {
    const scheduler = Served.scheduler;
    var act: [4]*scheduler.Slot = undefined;
    var k: usize = 0;
    for (sv.sch.decoding.items) |s| if (s.joinsTick() and k < act.len) {
        act[k] = s;
        k += 1;
    };
    if (k > 0) scheduler.runDecodeTick(&sv.sch, act[0..k]) catch |e| scheduler.failTick(act[0..k], e, "[scheduler]");
    scheduler.cullDecoding(&sv.sch);
}

test "cooler contract: a served request whose prefill meets a full pool fails alone as TransientCapExceeded; the request after it and one decoding beside it say their solo tokens" {
    const Body = struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(C, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var other: [27]u32 = undefined;
            for (&other, 0..) |*t, i| t.* = ids[(i * 7 + 3) % ids.len];
            var refused: [19]u32 = undefined;
            for (&refused, 0..) |*t, i| t.* = ids[(i * 5 + 1) % ids.len];
            var f: u32 = 0;
            var solo = try sv.request(&other, 6, &f);
            defer solo.deinit(a);
            // The refused request arrives before the other one is admitted, then after it has decoded two tokens.
            for ([_]u32{ 0, 2 }) |ticks_before| {
                errdefer std.debug.print("cooler contract: the refused request arrived after {d} ticks of the other\n", .{ticks_before});
                var slots: [2]*Served.scheduler.Slot = undefined;
                var made: usize = 0;
                defer {
                    for (slots[0..made]) |s| sv.sch.complete(s);
                    sv.sch.deinitCleanupQueueForTest();
                }
                const other_first = ticks_before > 0;
                if (other_first) {
                    slots[made] = try servedAdmit(&sv, &other, 6, false);
                    made += 1;
                    for (0..ticks_before) |_| servedTick(&sv);
                }
                slots[made] = try servedAdmit(&sv, &refused, 6, true);
                const r = slots[made];
                made += 1;
                if (!other_first) {
                    slots[made] = try servedAdmit(&sv, &other, 6, false);
                    made += 1;
                }
                const o = if (other_first) slots[0] else slots[1];
                while (o.joinsTick()) servedTick(&sv);
                try testing.expectEqualStrings("TransientCapExceeded", r.error_code orelse "served");
                try testing.expect(o.error_code == null);
                try testing.expectEqualSlices(u32, solo.items, o.legacy_gen.?.generated_ids.items);
                try testing.expect(!mlx.errorPending());
            }
        }
    };
    var ran = false;
    inline for (.{ .{ "qwen4", "QWEN4_STQ_TINY" }, .{ "dsv41", "DSV41_STQ_TINY" } }) |arm| {
        if (servedOn(arm[0], &.{arm[1]}, Body.run)) |_| {
            ran = true;
        } else |e| if (e != error.SkipZigTest) return e;
    }
    if (!ran) return error.SkipZigTest;
}

test "cooler contract: a DeepSeek chunk's cache growth is billed from the rows its stores hold at the chunk's boundary, as its stores grow" {
    try servedOn("dsv41", &.{"DSV41_STQ_TINY"}, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const bills_policy = @import("billing/policy.zig");
            const ld = try contract.heldLoad(D, dir);
            // Stores no request has bound grow by the policy: a sixteenth in some chunks, the rows asked in others.
            const prompt = try a.alloc(u32, 1536);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
            var run_: D.UnboundChunks = .{};
            defer run_.deinit(a);
            try D.unboundChunks(a, ld.xfm, prompt, 64, &run_);
            const bits = bills_policy.defaultKvBits(&ld.config);
            var wrong: usize = 0;
            var grew: usize = 0;
            var stayed: usize = 0;
            for (0..run_.at.items.len - 1) |k| {
                var room: @import("kv_cache.zig").Room = .{};
                room.rows = run_.stores.items[k].rows;
                const rows = run_.at.items[k + 1] - run_.at.items[k];
                const billed = bills_policy.chunkGrowthBytes(&ld.config, bits, rows, run_.at.items[k], room);
                // Equal, not at most: a bill under what the stores take is a cap a forward exceeds, one over it a refusal
                // of a request that fits.
                const took = run_.stores.items[k].madeBy(&run_.stores.items[k + 1]);
                if (took > 0) grew += 1 else stayed += 1;
                if (billed != took) {
                    wrong += 1;
                    if (wrong <= 6) std.debug.print("cooler contract: the {d}-row chunk at {d}: billed {d} B of growth, its stores took {d} B\n", .{ rows, run_.at.items[k], billed, took });
                }
            }
            // The prompt reaches both: chunks that regrow the stores and chunks that fit the rows they hold.
            try testing.expect(grew > 0 and stayed > 0);
            try testing.expectEqual(@as(usize, 0), wrong);
        }
    }.run);
}

test "cooler contract: a DeepSeek request's row stores are made at its last row before its first chunk, and no chunk grows one" {
    try servedOn("dsv41", &.{"DSV41_STQ_TINY"}, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            // Span at least two prefill chunk boundaries even on high-memory static-bill loads (e.g. 8192-row chunk).
            const static_chunk: usize = ld.config.static_prefill_chunk;
            const prompt_len: usize = @max(@as(usize, 3000), static_chunk * 2 + 128);
            const prompt = try a.alloc(u32, prompt_len);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
            const Log = BoundaryLog(D);
            var log: Log = .{ .xfm = ld.xfm };
            var got = try contract.serialPricingWidth(ld, prompt, 1, .{ .temperature = 0.0 }, .{ .pinned_prefill_chunk = 64 }, .{ .ctx = &log, .call = Log.call, .confirm = Log.confirm });
            got.deinit(a);
            if (log.failed) |e| return e;
            try testing.expect(log.n >= 2);
            const end = try D.rowStores(ld.xfm);
            var grown: usize = 0;
            for (log.stores[0..log.n]) |boundary| {
                if (!std.mem.eql(u32, &boundary.rows, &end.rows)) grown += 1;
            }
            // The bill's own term for them: what a request ending at its last row holds, at pool size classes.
            const request_end = log.room[0].hold.end;
            try testing.expect(request_end >= prompt.len and request_end != @import("kv_cache.zig").Room.unbound_end);
            const DsvOwn = @import("arch/registry.zig").Mod(.dsv41).OwnConfig;
            const reserved = ld.config.ownConfig(DsvOwn).?.stateReservedBytes(true, request_end);
            if (end.total() != reserved) std.debug.print("cooler contract: the stores hold {d} B when the request ends, its bill's state term is {d} B\n", .{ end.total(), reserved });
            try testing.expectEqual(reserved, end.total());
            if (grown > 0) std.debug.print("cooler contract: the stores hold {d} B when the request ends; {d} of {d} chunk boundaries found them at other row counts, the first at {d} B\n", .{ end.total(), grown, log.n, log.stores[0].total() });
            try testing.expectEqual(@as(usize, 0), grown);
            // So no chunk it runs from its first boundary on is billed a growth.
            const bills_policy = @import("billing/policy.zig");
            const bits = bills_policy.defaultKvBits(&ld.config);
            for (0..log.n - 1) |k| try testing.expectEqual(@as(u64, 0), bills_policy.chunkGrowthBytes(&ld.config, bits, log.pos[k + 1] - log.pos[k], log.pos[k], log.room[k]));
        }
    }.run);
}

test "cooler contract: a DeepSeek request whose row stores are made at its last row gives the tokens of one whose stores grow by the policy" {
    try servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            // Long enough that the policy regrows the stores several times; the model's own state, no request having bound its stores.
            const prompt = try a.alloc(u32, 900);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
            var bound = try greedy(ld, prompt, 4);
            defer bound.deinit(a);
            var grown = blk: {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                break :blk try D.greedyUnbound(a, ld.xfm, prompt, 4);
            };
            defer grown.deinit(a);
            try testing.expectEqualSlices(u32, grown.items, bound.items);
        }
    }.run);
}

test "cooler contract: a DeepSeek request restored from a tier makes no store grow, from the SSD or RAM, after a prompt or after a reply" {
    try servedOn("dsv41", &.{ "DSV41_TINY", "DSV41_STQ_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            const first = try a.alloc(u32, 600);
            defer a.free(first);
            for (first, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            for ([_]u64{ 0, 64 << 20 }) |ram| {
                var sv: Served = undefined;
                try sv.initTiers(ld, dir, ram);
                defer sv.deinit();
                var f: u32 = 0;
                var said = try sv.request(first, 4, &f);
                defer said.deinit(a);
                // Check `after_reply = true` first while the live/tier entry holds `first + said`, then `after_reply = false`
                // (prefix of `first`), sharing one cold 600-token prefill per tier instead of four 1300-token prefills.
                for ([_]bool{ true, false }) |after_reply| {
                    errdefer std.debug.print("cooler contract: the second request, RAM tier {d} B, after a reply {}\n", .{ ram, after_reply });
                    var next: std.ArrayList(u32) = .empty;
                    defer next.deinit(a);
                    try next.appendSlice(a, first);
                    if (after_reply) try next.appendSlice(a, said.items);
                    for (0..40) |i| try next.append(a, ids[(i * 5 + 2 + @as(usize, @intFromBool(after_reply))) % ids.len]);
                    const grows = D.storeGrows();
                    var again = try sv.request(next.items, 4, &f);
                    again.deinit(a);
                    // The restore took rows from a tier or the live state, and the request ran on stores made whole.
                    try testing.expect(sv.reused > 0);
                    try testing.expectEqual(grows, D.storeGrows());
                }
            }
        }
    }.run);
}

test "cooler contract: DeepSeek requests decoding together keep their stores whole and say their solo tokens" {
    try servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            // A load of one row has no decode of requests together to check.
            if (arch_sched.coolerRows(&ld.config).rows <= 1) return;
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var long: [70]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[(i * 7 + 3) % ids.len];
            var short: [41]u32 = undefined;
            for (&short, 0..) |*t, i| t.* = ids[(i * 5 + 1) % ids.len];
            const prompts = [_][]const u32{ &long, &short };
            var solo: [2]std.ArrayList(u32) = .{ .empty, .empty };
            defer for (&solo) |*o| o.deinit(a);
            var f: u32 = 0;
            for (prompts, &solo) |p, *o| o.* = try sv.request(p, 6, &f);
            var together: [2]std.ArrayList(u32) = .{ .empty, .empty };
            defer for (&together) |*o| o.deinit(a);
            const grows = D.storeGrows();
            try sv.concurrentInto(&prompts, 6, .{ .temperature = 0.0 }, false, &together);
            try testing.expectEqual(grows, D.storeGrows());
            for (solo, together) |want, got| try testing.expectEqualSlices(u32, want.items, got.items);
        }
    }.run);
}

test "cooler contract: a DeepSeek request cancelled well before its last row gives back the stores it was made for" {
    try servedOn("dsv41", &.{ "DSV41_TINY", "DSV41_STQ_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var prompt: [64]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = ids[(i * 7 + 3) % ids.len];
            // Asked for 3000 tokens, cancelled after three ticks: the stores were made for the 3000.
            var said = try sv.requestCancelled(&prompt, 3000, 3);
            defer said.deinit(a);
            try testing.expect(said.items.len > 0 and said.items.len < 100);
            // What stays parked on the model, or none where the slot's state went with it, is the rows the request used.
            const left = try D.rowStores(ld.xfm);
            const DsvOwn = @import("arch/registry.zig").Mod(.dsv41).OwnConfig;
            const c = ld.config.ownConfig(DsvOwn).?;
            errdefer std.debug.print("cooler contract: {d} B of stores stay at position {d}, its used rows keep {d} B, its 3000-token reservation {d} B\n", .{ left.total(), left.n, c.keptStoreBytes(left.n), c.stateReservedBytes(true, prompt.len + 3000) });
            try testing.expectEqual(c.keptStoreBytes(left.n), left.total());
        }
    }.run);
}

test "cooler contract: a DeepSeek request restored from a point makes its stores once, at its last row" {
    try servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            const prompt = try a.alloc(u32, 640);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            const end: usize = 640 + 64;
            const made = try D.restoredPeak(a, ld.xfm, prompt, 544, end);
            const DsvOwn = @import("arch/registry.zig").Mod(.dsv41).OwnConfig;
            const reserved = ld.config.ownConfig(DsvOwn).?.stateReservedBytes(true, end);
            errdefer std.debug.print("cooler contract: the restore and the bind took {d} B of the pool at their fullest, the stores at the request's last row are {d} B and the fixed rings {d} B\n", .{ made.made, reserved, made.rings });
            // Each store is made once, at its last row: no copy of the restored rows waits beside it.
            try testing.expectEqual(reserved + made.rings, made.made);
        }
    }.run);
}

test "cooler contract: a DeepSeek request's first forward finds its whole state made: the stores and the window rings" {
    try servedOn("dsv41", &.{ "DSV41_TINY", "DSV41_STQ_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            _ = ids;
            const ld = try contract.heldLoad(D, dir);
            const end: usize = 1300 + 64;
            const bound = try D.bindMade(ld.xfm, end);
            const DsvOwn = @import("arch/registry.zig").Mod(.dsv41).OwnConfig;
            const stores = ld.config.ownConfig(DsvOwn).?.stateReservedBytes(true, end);
            errdefer std.debug.print("cooler contract: the bind made {d} B, the stores are {d} B and the window rings {d} B\n", .{ bound.made, stores, bound.rings });
            // The rings are zeros a pass would otherwise make inside its first forward, past the shapes its cap prices.
            try testing.expectEqual(stores + bound.rings, bound.made);
        }
    }.run);
}

test "cooler contract: a DeepSeek wide forward's pool growth, the buffers its pass pins included, stays within its cap" {
    try servedOn("dsv41", &.{ "DSV41_STQ_TINY", "DSV41_TINY" }, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(D, dir);
            const DsvOwn = @import("arch/registry.zig").Mod(.dsv41).OwnConfig;
            const c = ld.config.ownConfig(DsvOwn).?;
            for ([_]usize{ 64, 512, 2048 }) |w| {
                const prompt = try a.alloc(u32, w);
                defer a.free(prompt);
                for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
                const grew = try D.forwardHeld(a, ld.xfm, prompt, w + 1);
                const cap = c.forwardCap(w, w);
                const shape = cap - @import("billing/policy.zig").BILL_MARGIN_BYTES;
                errdefer std.debug.print("cooler contract: {d} rows: in use {d} B, held {d} B, shape sum {d} B, cap {d} B\n", .{ w, grew.in_use, grew.held, shape, cap });
                try testing.expect(grew.in_use <= shape);
                // The pool counts the buffers a pass frees and keeps pinned until it ends: past the shape sum, inside the margin.
                try testing.expect(grew.held <= cap);
            }
        }
    }.run);
}

test "cooler contract: a DeepSeek prefill holds no more than the needed and the lendable its admission bill names" {
    try servedOn("dsv41", &.{"DSV41_STQ_TINY"}, struct {
        fn run(comptime D: type, dir: []const u8, ids: []const u32) !void {
            try requirePoolCapDir(D, dir);
            const a = testing.allocator;
            const bills = @import("billing/root.zig");
            const bills_policy = @import("billing/policy.zig");
            var ld: Load = undefined;
            try ld.openLight(D, dir, true);
            defer _ = ld.close();
            // Wide enough that the prefill's cap, not the decode forward's, is the term the bill nets the lendable from.
            const rows: usize = 8192;
            const prompt = try a.alloc(u32, rows);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
            const bill = bills.prefillAdmissionBill(&ld.config, null, rows, 1, null, false, null, .{});
            // A forward the headroom holds takes its whole cap from the pool; the bill nets out only what the pools lend.
            mlx.engine.close();
            mlx.engine.trim();
            const grew = try D.forwardHeld(a, ld.xfm, prompt, rows + 1);
            errdefer std.debug.print("cooler contract: a {d}-row prefill held {d} B; its bill needs {d} B and names {d} B lendable (the load lends {d} B)\n", .{ rows, grew.footprint, bill.needed, bill.lendable, bills_policy.lendableBytes(&ld.config) });
            try testing.expect(bill.lendable > 0);
            try testing.expectEqual(bills_policy.lendableBytes(&ld.config), bill.lendable);
            try testing.expect(grew.footprint <= bill.needed +| bill.lendable);
        }
    }.run);
}

fn requestWithinBillOn(comptime Q: type, dir: []const u8) !bool {
    const a = testing.allocator;
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    // Past the threshold, so the cache reserves the prompt and the whole reply up front.
    const len: usize = @intCast(@import("kv_cache.zig").KVCache.RESERVE_MIN_TOKENS + 1);
    const n: u32 = 1024;
    // Static-ledger loads size their D97 arena to the model's reach (bounded by its context window); skip tiny
    // fixtures whose window cannot hold `RESERVE_MIN_TOKENS + 1024 + n` before loading weights (avoiding a
    // throwaway load of `QWEN4_STQ_TINY` that `heldLoad(QWEN4_TEST_MODEL)` would immediately evict), while
    // still covering `QWEN4_TEST_MODEL`.
    {
        var cfg = try contract.prepareConfig(Q, dir, true);
        defer cfg.deinit(a);
        if (bills_ledger.ledgerArch(&cfg) and len + n > bills_ledger.ledgerWindow(&cfg)) return false;
    }
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try contract.heldLoad(Q, dir);
    const c = &ld.config;
    if (bills_ledger.ledgerArch(c) and len + n > bills_mlx.getEffectiveContextLength(c)) return false;
    const long = try a.alloc(u32, len);
    defer a.free(long);
    for (long, 0..) |*t, i| t.* = ids[i % ids.len];
    const kv = bills_policy.configuredKvQuantFor(c);
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const chunk = @import("prefill_plan.zig").requestPrefillChunk(c.prefillScoreHeadDim(), c.num_attention_heads, len, c.has_sliding_window, c.isMoe(), c.longCtxGated(), 0, bills_ledger.checkpointStrideBase(c), bills_ledger.chunkBoundsOf(c).max_given);
    for ([_]bool{ false, true }) |spec| {
        // The pool parks free buffers up to the cap of the load's sizing, which prices the head where the load runs it: a request's
        // held bytes are under the bill of the request as the load sizes it.
        const bill = bills_mlx.prefillNeededAtChunk(c, len, n, kv_bits, chunk, .{ .mtp_on = spec or bills_policy.mtpHeadDefaultOn(c) });
        const turn = arch_handle.turnFor(ld.h, c);
        defer turn.end();
        defer arch_sched.endRequest(c);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try resetQwenHeld(ld);
        mlx.engine.close();
        mlx.engine.trim();
        const held0 = mlx.engine.poolTotal();
        mlx.engine.resetPoolPeak(.process);
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long, n, .{ .temperature = 0.0 }, &.{}, if (spec) Q.specOptions(ld.xfm, 0) else .{});
        defer gen.deinit(a);
        var emitted: u32 = 0;
        if (spec) {
            while (try mtp_round.nextMtp(&gen, a)) |r| {
                emitted += @intCast(r.tokens.len);
                a.free(r.tokens);
                if (emitted >= 2) break;
            }
        } else while (try gen.next(a)) |_| {
            emitted += 1;
            if (emitted >= 2) break;
        }
        mlx.engine.close();
        const held = mlx.engine.poolHeldPeak(.process) -| held0;
        if (held > bill) std.debug.print("cooler contract: {s}: a {d}-token request with {d} new tokens (MTP {}) held {d} KB over its {d} KB bill\n", .{ dir, len, n, spec, (held - bill) >> 10, bill >> 10 });
        try testing.expect(held <= bill);
    }
    return true;
}

test "cooler contract: a Cooler request's bill is its larger phase, the prefill's or the decode's, the pool holds each in use under its bill and in all within the load's sized bill and the margin, its cache reserves its last row before its first chunk writes and grows no buffer in decode, and the dearest regrow of the load's own cache is the term, plain and speculative" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "specOptions")) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!fixtureChosen(selection(), "QWEN4_STQ_TINY")) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try contract.heldLoad(Q, dir);
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const KV = @import("kv_cache.zig").KVCache;
    const pool_class = @import("tensor/pool_class.zig");
    const s = mlx.engine.stream();
    const c = &ld.config;
    const kv = bills_policy.configuredKvQuantFor(c);
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    // The last layer that caches rows: the four small buffers it has not yet grown are what a rebuild's peak leaves.
    var last_kv: u32 = 0;
    for (0..c.num_hidden_layers) |li| if (c.isKvPerTokenLayer(@intCast(li))) {
        last_kv = @intCast(li);
    };
    var over: usize = 0;
    // A request of each mode first, so that every shape below is measured as a request after the load's first: the size classes
    // and tables a process's first request makes once are made here, and the pool is emptied of what they leave free.
    for ([_]bool{ false, true }) |spec| {
        const prompt = try a.alloc(u32, 40);
        defer a.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
        const turn = arch_handle.turnFor(ld.h, c);
        defer turn.end();
        defer arch_sched.endRequest(c);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try resetQwenHeld(ld);
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, 2, .{ .temperature = 0.0 }, &.{}, if (spec) Q.specOptions(ld.xfm, 0) else .{});
        defer gen.deinit(a);
        if (spec) {
            while (try mtp_round.nextMtp(&gen, a)) |r| a.free(r.tokens);
        } else while (try gen.next(a) != null) {}
    }
    // A reply that regrows the cache from a prompt under the reservation, a short prompt, a long one with a short reply, and one so
    // long that the MTP head's attention layer, under its selection's mask, is the pool's fullest moment.
    for ([_]bool{ false, true }) |spec| for ([_]struct { len: usize, n: u32 }{ .{ .len = 40, .n = 16 }, .{ .len = 2032, .n = 32 }, .{ .len = 3000, .n = 4 }, .{ .len = 6000, .n = 4 } }) |req| {
        const prompt = try a.alloc(u32, req.len);
        defer a.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
        const chunk = prefill_plan.requestPrefillChunk(c.prefillScoreHeadDim(), c.num_attention_heads, req.len, c.has_sliding_window, c.isMoe(), c.longCtxGated(), 0, bills_ledger.checkpointStrideBase(c), bills_ledger.chunkBoundsOf(c).max_given);
        const warm: bills_policy.WarmPrefix = .{ .mtp_on = spec };
        const phases = bills_mlx.requestPhasesFor(c, req.len, req.n, kv_bits, chunk, warm);
        const terms = bills.prefillRequestTerms(c, req.len, req.n, kv_bits, chunk, warm);
        const billed_rows = bills_policy.cacheCapacityTokens(c, req.len, req.n, chunk, bills_mlx.getEffectiveContextLength(c), bills_policy.speculativeRowsPastEnd(c, warm), kv_bits);
        try testing.expectEqual(phases.peak(), bills_mlx.requestHeldBytes(c, req.len, req.n, kv_bits, chunk, warm));
        const turn = arch_handle.turnFor(ld.h, c);
        defer turn.end();
        defer arch_sched.endRequest(c);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try resetQwenHeld(ld);
        mlx.engine.close();
        mlx.engine.trim();
        const held0 = mlx.engine.poolTotal();
        mlx.engine.resetPoolPeak(.process);
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, req.n, .{ .temperature = 0.0 }, &.{}, if (spec) Q.specOptions(ld.xfm, 0) else .{});
        defer gen.deinit(a);
        mlx.engine.close();
        const prefill_peak = mlx.engine.poolHeldPeak(.process) -| held0;
        const prefill_inuse = mlx.engine.poolPeak(.process) -| held0;
        const held_rows = ld.xfm.cache.residentCapacityTokens();
        const head_held: usize = if (spec) Q.headCacheTokens(ld.xfm) else 0;
        const grows = KV.kvCapBufGrows().*;
        const state_held = Q.stateHeldBytes(ld.xfm);
        mlx.engine.resetPoolPeak(.process);
        // The decode: a plain request regrows its cache ahead of each step as the forward does (`growAhead`), here beforehand so
        // that the regrow's peak past the grown cache is read alone, beside what the step's own forward holds.
        var dearest: u64 = 0;
        var events: usize = 0;
        var later_most: u64 = 0;
        var decode_peak: u64 = 0;
        var decode_inuse: u64 = 0;
        if (spec) {
            while (try mtp_round.nextMtp(&gen, a)) |r| a.free(r.tokens);
            mlx.engine.close();
            decode_peak = mlx.engine.poolHeldPeak(.process) -| held0;
            decode_inuse = mlx.engine.poolPeak(.process) -| held0;
        } else while (true) {
            const cache = &ld.xfm.cache;
            const entry = &cache.entries[last_kv];
            const old_rows = KV.bufferCapacity(entry.keys.array);
            const full = entry.offset + 1 > old_rows;
            mlx.engine.close();
            const before = mlx.engine.poolHeldPeak(.process);
            decode_peak = @max(decode_peak, before -| held0);
            decode_inuse = @max(decode_inuse, mlx.engine.poolPeak(.process) -| held0);
            if (full) {
                mlx.engine.trim();
                mlx.engine.resetPoolPeak(.process);
                try cache.growAhead(1, s);
                mlx.engine.close();
                const peak = mlx.engine.poolPeak(.process);
                mlx.engine.trim();
                dearest = @max(dearest, peak -| (mlx.engine.poolTotal() - mlx.engine.poolFree()));
                var later: u64 = 0;
                for ([_]mlx.mlx_array{ entry.keys_scales.array, entry.keys_biases.array, entry.values_scales.array, entry.values_biases.array }) |buf| {
                    const row = mlx.mlx_array_size(buf) * mlx.mlx_array_itemsize(buf) / KV.bufferCapacity(buf);
                    later += pool_class.poolBytes(KV.bufferCapacity(buf) * row) - pool_class.poolBytes(old_rows * row);
                }
                later_most = @max(later_most, later);
                events += 1;
            }
            if (try gen.next(a) == null) break;
        }
        mlx.engine.close();
        decode_peak = @max(decode_peak, mlx.engine.poolHeldPeak(.process) -| held0);
        decode_inuse = @max(decode_inuse, mlx.engine.poolPeak(.process) -| held0);
        const head_after: usize = if (spec) Q.headCacheTokens(ld.xfm) else 0;
        if (held_rows != billed_rows or ld.xfm.cache.residentCapacityTokens() != held_rows or head_after != head_held or KV.kvCapBufGrows().* != grows or Q.stateHeldBytes(ld.xfm) > state_held or terms.decode_regrow_bytes != 0) {
            over += 1;
            std.debug.print("cooler contract: a {d}-token prompt + {d} (MTP {}): {d} rows after its prefill against {d} billed, {d} after its decode, {d} buffer grows in the decode, the head {d} -> {d}, the history and head state {d} -> {d} B, regrow billed {d} B\n", .{ req.len, req.n, spec, held_rows, billed_rows, ld.xfm.cache.residentCapacityTokens(), KV.kvCapBufGrows().* - grows, head_held, head_after, state_held, Q.stateHeldBytes(ld.xfm), terms.decode_regrow_bytes });
        }
        // Each phase's peak in use is under its own bill. The pool holds the buffers it has freed beside them up to the cap of the
        // load's sizing (`arch/cooler.forwardCap`: the sizer's reserve, which prices the head where the load runs it, and the one
        // margin), so the whole is held under the bill of the request as the load sizes it, the head on where the load runs it.
        const sized = bills_mlx.requestPhasesFor(c, req.len, req.n, kv_bits, chunk, .{ .mtp_on = spec or bills_policy.mtpHeadDefaultOn(c) });
        if (prefill_inuse > phases.prefill or decode_inuse > phases.decode or prefill_peak > sized.prefill + bills_policy.BILL_MARGIN_BYTES or decode_peak > sized.decode + bills_policy.BILL_MARGIN_BYTES) {
            over += 1;
            std.debug.print("cooler contract: a {d}-token prompt + {d} (MTP {}): the pool had {d} B in use ({d} B held) in the prefill against {d} B, {d} B in use ({d} B held) in the decode against {d} B\n", .{ req.len, req.n, spec, prefill_inuse, prefill_peak, phases.prefill, decode_inuse, decode_peak, phases.decode });
        }
        // The dearest regrow the load's own cache makes is the term, to the buffers a rebuild has not yet grown and the size-class sixteenth.
        if (!spec and (((events > 0) != (terms.decode_regrow_bytes > 0)) or dearest > terms.decode_regrow_bytes or terms.decode_regrow_bytes > dearest + later_most + terms.decode_regrow_bytes / 16)) {
            over += 1;
            std.debug.print("cooler contract: a {d}-token prompt + {d}: {d} regrows, the dearest holds {d} B past the grown cache, billed {d} B\n", .{ req.len, req.n, events, dearest, terms.decode_regrow_bytes });
        }
    };
    try testing.expectEqual(@as(usize, 0), over);
}

test "cooler contract: a commit hands its checkpoint the QSA history's own rows, the copy it holds is what the bill prices, and the slot's reservation is not pinned" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "specOptions")) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!fixtureChosen(selection(), "QWEN4_STQ_TINY")) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try contract.heldLoad(Q, dir);
    const bills = @import("billing/root.zig");
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const qsa_state = @import("qwen4/qwen4_qsa_state.zig");
    const c = &ld.config;
    const kv = bills_policy.configuredKvQuantFor(c);
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    for ([_]bool{ false, true }) |spec| for ([_]struct { len: usize, n: u32 }{ .{ .len = 1000, .n = 6000 }, .{ .len = 3000, .n = 64 } }) |req| {
        const prompt = try a.alloc(u32, req.len);
        defer a.free(prompt);
        for (prompt, 0..) |*t, i| t.* = ids[i % ids.len];
        const warm: bills_policy.WarmPrefix = .{ .mtp_on = spec };
        const chunk = prefill_plan.requestPrefillChunk(c.prefillScoreHeadDim(), c.num_attention_heads, req.len, c.has_sliding_window, c.isMoe(), c.longCtxGated(), 0, bills_ledger.checkpointStrideBase(c), bills_ledger.chunkBoundsOf(c).max_given);
        var wide = c.*;
        wide.pinned_context = 1 << 20;
        const turn = arch_handle.turnFor(ld.h, c);
        defer turn.end();
        defer arch_sched.endRequest(c);
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try resetQwenHeld(ld);
        var opts = if (spec) Q.specOptions(ld.xfm, 0) else Generator.InitOptions{};
        opts.ssm_checkpoint_stride = 256;
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, req.n, .{ .temperature = 0.0 }, &.{}, opts);
        defer gen.deinit(a);
        try testing.expect(gen.ssm_checkpoints.items.len > 0);
        const cp = &gen.ssm_checkpoints.items[gen.ssm_checkpoints.items.len - 1];
        const live = gen.ctx.ssm_entries.?;
        mlx.engine.close();
        mlx.engine.trim();
        const before = mlx.engine.poolTotal() - mlx.engine.poolFree();
        mlx.engine.resetPoolPeak(.process);
        try qsa_state.commitQsaHistoryToLatest(gen.ssm_checkpoints.items, live, ld.xfm.s);
        mlx.engine.close();
        const copied = mlx.engine.poolPeak(.process) -| before;
        const priced = bills_policy.commitQsaCopyBytes(&wide, cp.pos);
        const terms = bills.prefillRequestTerms(&wide, req.len, req.n, kv_bits, chunk, warm);
        errdefer std.debug.print("cooler contract: a {d}-token prompt + {d} (MTP {}): the handoff at {d} rows held {d} B past the slot, priced {d} B, the commit term {d} B\n", .{ req.len, req.n, spec, cp.pos, copied, priced, terms.commit_trim_bytes });
        try testing.expect(priced > 0);
        // The bill prices each bank at its size class's sixteenth over its bytes, which a page-rounded buffer stays under.
        try testing.expect(copied <= priced and priced - copied <= copied / 16);
        try testing.expect(copied <= terms.commit_trim_bytes);
        // What the checkpoint keeps is those buffers alone: the slot's reservation goes with the slot.
        const kept = mlx.engine.poolTotal() - mlx.engine.poolFree() -| before;
        try testing.expectEqual(copied, kept);
    };
}

/// One served request that stops on `stop` after its prompt, asked for `n` tokens: it reserved its whole reply and used
/// none of it. Its entry is committed to the RAM tier, the SSD record flushed.
fn stoppedAfterPrompt(sv: *Served, prompt: []const u32, n: u32, stop: u32, mtp: bool) !void {
    const sch = &sv.sch;
    const scheduler = Served.scheduler;
    const head = if (mtp) @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
    const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{stop}, .max_tokens = n, .enable_mtp = mtp, .mtp = head });
    defer {
        sch.complete(slot);
        sch.drainCleanupQueue();
    }
    _ = sch.pending.orderedRemove(0);
    try scheduler.runPrefill(sch, slot);
    if (!scheduler.postPrefillTerminal(sch, slot)) {
        try sch.decoding.append(testing.allocator, slot);
        var one = [_]*scheduler.Slot{slot};
        while (slot.joinsTick()) try scheduler.runDecodeTick(sch, &one);
        scheduler.cullDecoding(sch);
    }
    if (slot.error_code) |e| {
        std.debug.print("cooler contract: the served request failed ({s})\n", .{e});
        return error.RequestFailed;
    }
    const hc = &sv.entry.prefix_cache.?;
    hc.flushPendingDisk(arch_handle.trunk(sv.entry.handle.?).s);
    hc.disk.?.drainWriter();
}

test "cooler contract: a request that stops far short of its reserved reply commits the rows it holds, so its RAM entry keeps those rows' bytes whatever it reserved and the pool takes the reservation back, plain and speculative" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(Q, dir);
            const KV = @import("kv_cache.zig").KVCache;
            const prefix_cache = @import("prefix_cache.zig");
            const prompt = try a.alloc(u32, 1000);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            // The token the model says after this prompt stops the request at once.
            var stop: u32 = 0;
            {
                var probe: Served = undefined;
                try probe.init(ld, dir);
                defer probe.deinit();
                var f: u32 = 0;
                var said = try probe.requestWith(prompt, 1, .{ .temperature = 0.0 }, true, &f);
                defer said.deinit(a);
                stop = said.items[0];
            }
            for ([_]bool{ false, true }) |mtp| {
                // The same request asking for 16 tokens and for 6,000: the entry it commits is the same.
                var kept: [2]u64 = undefined;
                var bytes: [2]u64 = undefined;
                for ([_]u32{ 16, 6000 }, 0..) |n, k| {
                    var sv: Served = undefined;
                    try sv.initTiers(ld, dir, 1 << 30);
                    defer sv.deinit();
                    mlx.engine.close();
                    mlx.engine.trim();
                    const before = mlx.engine.poolTotal() - mlx.engine.poolFree();
                    try stoppedAfterPrompt(&sv, prompt, n, stop, mtp);
                    mlx.engine.close();
                    mlx.engine.trim();
                    kept[k] = mlx.engine.poolTotal() - mlx.engine.poolFree() -| before;
                    const hc = &sv.entry.prefix_cache.?;
                    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
                    const e = &hc.entries.items[0];
                    bytes[k] = hc.residentBytes();
                    // Every buffer of the entry holds the rows it used, and no more.
                    var slack: usize = 0;
                    for (e.snapshot.entries) |*l| {
                        if (l.initialized and !l.ringed and KV.bufferCapacity(l.keys.array) != l.offset) slack += 1;
                    }
                    if (e.mtp) |*m| for (m.snapshot.entries) |*l| {
                        if (l.initialized and !l.ringed and KV.bufferCapacity(l.keys.array) != l.offset) slack += 1;
                    };
                    errdefer std.debug.print("cooler contract: MTP {} asking {d} tokens: {d} buffers of the entry hold more than their rows; its KV is {d} B, the entry bills {d} B, the pool holds {d} B beyond the load\n", .{ mtp, n, slack, prefix_cache.HotPrefixCache.snapshotBytes(&e.snapshot), bytes[k], kept[k] });
                    try testing.expectEqual(@as(usize, 0), slack);
                }
                // The pool holds the entry and no more whatever the request asked: the QSA history a checkpoint keeps is its
                // rows' own copy, not a view that pins the slot's reservation.
                errdefer std.debug.print("cooler contract: MTP {}: asking 16 tokens the entry bills {d} B and the pool holds {d} B, asking 6,000 {d} B and {d} B\n", .{ mtp, bytes[0], kept[0], bytes[1], kept[1] });
                try testing.expectEqual(bytes[0], bytes[1]);
                try testing.expectEqual(kept[0], kept[1]);
            }
        }
    }.run);
}

test "cooler contract: a prefill cancelled between two chunks commits the rows it forwarded and no reservation, as a finished request does" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try contract.heldLoad(Q, dir);
            const KV = @import("kv_cache.zig").KVCache;
            const prompt = try a.alloc(u32, 20000);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            var sv: Served = undefined;
            try sv.initTiers(ld, dir, 1 << 30);
            defer sv.deinit();
            const scheduler = Served.scheduler;
            const sch = &sv.sch;
            const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 6000 });
            defer {
                sch.complete(slot);
                sch.deinitCleanupQueueForTest();
            }
            _ = sch.pending.orderedRemove(0);
            // Past the first restore point: the load's 4096-row chunks checkpoint on the 8192 grid, and rows under it
            // are no entry a request could restore.
            sch.setCancelAfterChunksForTest(2);
            defer sch.setCancelAfterChunksForTest(null);
            try expectError(error.Cancelled, scheduler.runPrefill(sch, slot));
            scheduler.commitCancelledAtCleanup(sch, slot, scheduler.commitSlotIfApplicable);
            const hc = &sv.entry.prefix_cache.?;
            hc.flushPendingDisk(arch_handle.trunk(sv.entry.handle.?).s);
            hc.disk.?.drainWriter();
            try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
            const e = &hc.entries.items[0];
            var rows: usize = 0;
            var slack: usize = 0;
            for (e.snapshot.entries) |*l| {
                if (!l.initialized or l.ringed) continue;
                rows = @max(rows, @as(usize, @intCast(l.offset)));
                if (KV.bufferCapacity(l.keys.array) != l.offset) slack += 1;
            }
            errdefer std.debug.print("cooler contract: the entry a prefill cancelled after {d} of 20000 rows committed holds {d} rows, {d} of its buffers hold more than their rows\n", .{ slot.prefill_computed, rows, slack });
            try testing.expect(rows > 0 and rows < prompt.len);
            try testing.expectEqual(@as(usize, slot.prefill_computed), rows);
            try testing.expectEqual(@as(usize, 0), slack);
        }
    }.run);
}

test "cooler contract: a speculative request whose reply ends at a cache step grows its KV and its draft head's KV no further than the rows its bill prices" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "specOptions")) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!fixtureChosen(selection(), "QWEN4_STQ_TINY")) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try contract.heldLoad(Q, dir);
    const bills_policy = @import("billing/policy.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const depth_bounds = @import("mtp_depth_bounds.zig");
    const saved = depth_bounds.shared().active;
    defer depth_bounds.shared().active = saved;
    depth_bounds.shared().active = .{ .min = 6, .max = 6 };
    var buf: [1280]u32 = undefined;
    for (&buf, 0..) |*t, i| t.* = ids[i % ids.len];
    const ctx: u64 = bills_mlx.getEffectiveContextLength(&ld.config);
    var over: usize = 0;
    // A reply that ends at, or a draft block short of, a 256-row step and a +25% step.
    for ([_]u32{ 256, 1280 }) |end| {
        const prompt = buf[0 .. end - 14];
        for ([_]u32{ 0, 1, 6 }) |less| {
            const n: u32 = 14 - less;
            const billed = bills_policy.cacheCapacityTokens(&ld.config, prompt.len, n, ld.config.prefillStartWidth(), ctx, bills_policy.speculativeRowsPastEnd(&ld.config, .{ .mtp_on = true }), bills_policy.defaultKvBits(&ld.config));
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try resetQwenHeld(ld);
            var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0 }, &.{}, Q.specOptions(ld.xfm, 6));
            defer gen.deinit(a);
            var head: usize = 0;
            while (try mtp_round.nextMtp(&gen, a)) |r| {
                a.free(r.tokens);
                if (gen.mtp_cache) |*mc| mc.activate();
                head = @max(head, Q.headCacheTokens(ld.xfm));
            }
            const trunk_rows = ld.xfm.cache.residentCapacityTokens();
            if (head > billed or trunk_rows > billed) {
                over += 1;
                std.debug.print("cooler contract: prompt {d} + max_tokens {d}: KV capacity {d} rows, the head's {d}, past the {d} its bill prices\n", .{ prompt.len, n, trunk_rows, head, billed });
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), over);
}

test "cooler contract: a speculative request's growth commit, less its resident KV as admission reads it, never drops below what its KV, histories and draft head still grow" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "stateHeldBytes")) return error.SkipZigTest;
    try mlx.requireGpu();
    if (!fixtureChosen(selection(), "QWEN4_STQ_TINY")) return error.SkipZigTest;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try contract.heldLoad(Q, dir);
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const outstandingGrowth = @import("slot_admission.zig").outstandingGrowth;
    const depth_bounds = @import("mtp_depth_bounds.zig");
    const saved = depth_bounds.shared().active;
    defer depth_bounds.shared().active = saved;
    depth_bounds.shared().active = .{ .min = 6, .max = 6 };
    var buf: [1280]u32 = undefined;
    for (&buf, 0..) |*t, i| t.* = ids[i % ids.len];
    const kv = ld.xfm.cache.config;
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    var under: usize = 0;
    // Cross each cache growth boundary (256-row step and +25% steps at 1024 and 1280), ending at and a draft block short of each.
    for ([_]u32{ 256, 1024, 1280 }) |end| {
        const prompt = buf[0 .. end - 14];
        for ([_]u32{ 0, 6 }) |less| {
            const n: u32 = 14 - less;
            const commit = bills_mlx.admissionCommitBytes(&ld.config, prompt.len, n, kv_bits, ld.config.prefillStartWidth(), .{ .mtp_on = true });
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            try resetQwenHeld(ld);
            var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0 }, &.{}, Q.specOptions(ld.xfm, 6));
            defer gen.deinit(a);
            // At each round's end: what admission holds outstanding (the slot side reads the trunk's KV as resident), and
            // everything the request's storage holds.
            var points: std.ArrayList([2]u64) = .empty;
            defer points.deinit(a);
            while (true) {
                if (gen.mtp_cache) |*mc| mc.activate();
                const trunk_kv = ld.xfm.cache.residentBytes();
                try points.append(a, .{ outstandingGrowth(commit, trunk_kv), trunk_kv + Q.stateHeldBytes(ld.xfm) });
                const r = try mtp_round.nextMtp(&gen, a) orelse break;
                a.free(r.tokens);
            }
            var peak: u64 = 0;
            var i = points.items.len;
            while (i > 0) {
                i -= 1;
                const p = points.items[i];
                peak = @max(peak, p[1]);
                if (p[0] < peak - p[1]) {
                    under += 1;
                    std.debug.print("cooler contract: prompt {d} + max_tokens {d}, round {d}: {d} B outstanding, {d} B still to grow\n", .{ prompt.len, n, i, p[0], peak - p[1] });
                    break;
                }
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), under);
}

/// A request whose prompt reaches `generate` as one token: a full hot-cache match leaves `full_prompt[hot_matched..]`
/// one token long, and its cache must be bound at the request's end like any other.
fn oneTokenRequestHeld(comptime Q: type, cooler: bool) !void {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = cooler;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    var own_ld: Load = undefined;
    const ld: *Load = if (cooler) try contract.heldLoad(Q, dir) else blk: {
        try own_ld.openLight(Q, dir, false);
        break :blk &own_ld;
    };
    defer if (!cooler) {
        _ = own_ld.close();
    };
    const bills_policy = @import("billing/policy.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const c = &ld.config;
    const kv = bills_policy.configuredKvQuantFor(c);
    const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
    const chunk: u64 = c.prefillStartWidth();
    const n: u32 = 260;
    const one = [_]u32{ids[0]};
    const turn = arch_handle.turnFor(ld.h, c);
    defer turn.end();
    defer arch_sched.endRequest(c);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try resetQwenHeld(ld);
    var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, &one, n, .{ .temperature = 0.0 }, &.{}, .{});
    defer gen.deinit(a);
    var steps: usize = 0;
    while (try gen.next(a)) |_| steps += 1;
    var held: usize = 0;
    for (ld.xfm.cache.entries) |entry| if (entry.initialized) {
        held = @max(held, @import("kv_cache.zig").KVCache.bufferCapacity(entry.keys.array));
    };
    const st = bills_mlx.cacheStorage(c, 1, n, kv_bits, chunk, .{});
    if (held > st.rows) std.debug.print("cooler contract: cooler {}: a 1-token prompt, {d} decoded, end_tokens {d}: the cache holds {d} rows, the bill prices {d}\n", .{ cooler, steps, ld.xfm.cache.end_tokens, held, st.rows });
    try testing.expect(ld.xfm.cache.end_tokens >= 1 + n);
    try testing.expect(held <= st.rows);
}

test "cooler contract: a Qwen request reaching generate as one token holds no more cache rows than its bill, on Cooler" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "prompt")) return error.SkipZigTest;
    try oneTokenRequestHeld(Q, true);
}

test "cooler contract: a speculative commit peak across trunk KV, MTP head KV, head QSA, and trunk QSA handoff stays within commitTrimBytes" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const bills_policy = @import("billing/policy.zig");
            const bills_ledger = @import("billing/ledger_plan.zig");
            const bills_mlx = @import("billing/legacy_mlx.zig");
            const trunk = @import("trunk.zig");
            const mtp_depth_bounds = @import("mtp_depth_bounds.zig");
            const qsa_state = @import("qwen4/qwen4_qsa_state.zig");
            const scheduler = Served.scheduler;
            const saved_head = trunk.Trunk.mtp_head_kv_quant_override;
            const saved_depth = mtp_depth_bounds.shared().active;
            defer {
                trunk.Trunk.mtp_head_kv_quant_override = saved_head;
                mtp_depth_bounds.shared().active = saved_depth;
            }
            mtp_depth_bounds.shared().active = .{ .min = 2, .max = 2 };

            const prompt = try a.alloc(u32, 3000);
            defer a.free(prompt);
            for (prompt, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            const n: u32 = 8;
            // Placed last among Qwen tests so releasing the held ledger load of `dir` does not trigger a reload.
            contract.unloadHeldDir(dir);

            for ([_]bool{ false, true }) |head_quant| {
                trunk.Trunk.mtp_head_kv_quant_override = head_quant;
                var ld: Load = undefined;
                try ld.openLight(Q, dir, true);
                defer _ = ld.close();
                const kv = bills_policy.kvCacheForLaunch(&ld.config, null).config;
                try @import("arch/handle.zig").applyHeadKvQuant(ld.xfm, kv);

                var sv: Served = undefined;
                try sv.initTiers(&ld, dir, 1 << 30);
                defer sv.deinit();

                const sch = &sv.sch;
                const head = @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null);
                const slot = try sch.submit(.{
                    .model = sv.entry,
                    .prompt_ids = prompt,
                    .sampling = .{ .temperature = 0.0 },
                    .eos_token_ids = &.{},
                    .max_tokens = n,
                    .enable_mtp = true,
                    .mtp = head,
                });
                defer {
                    slot.finished = true;
                    scheduler.cullDecoding(sch);
                    sch.complete(slot);
                    sch.drainCleanupQueue();
                }
                _ = sch.pending.orderedRemove(0);
                try scheduler.runPrefill(sch, slot);
                try testing.expect(!scheduler.postPrefillTerminal(sch, slot));
                try sch.decoding.append(a, slot);
                var one = [_]*scheduler.Slot{slot};
                while (slot.joinsTick() and slot.legacy_gen.?.generated_ids.items.len + 3 < n) {
                    try scheduler.runDecodeTick(sch, &one);
                }
                if (slot.error_code) |e| {
                    std.debug.print("cooler contract: speculative commit test failed before commit ({s})\n", .{e});
                    return error.RequestFailed;
                }
                try testing.expect(slot.joinsTick());
                const gen_len = slot.legacy_gen.?.generated_ids.items.len;
                try testing.expect(gen_len >= 2);

                mlx.engine.close();
                mlx.engine.trim();
                const before = mlx.engine.poolTotal() - mlx.engine.poolFree();
                mlx.engine.resetPoolPeak(.process);
                scheduler.commitSlotIfApplicable(sch, slot);
                mlx.engine.close();
                const peak = mlx.engine.poolPeak(.process) -| before;

                const hc = &sv.entry.prefix_cache.?;
                try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
                const e = &hc.entries.items[0];
                try testing.expect(e.mtp != null);
                try testing.expectEqual(head_quant, e.mtp.?.snapshot.config.isQuant());
                try testing.expect(e.mtp.?.head_aux != null and e.mtp.?.head_aux.?.qsa_pooled.ctx != null);
                const cps = e.ssm_checkpoints orelse return error.MissingCheckpoints;
                try testing.expect(cps.len > 0 and qsa_state.checkpointHasQsaPooled(&cps[cps.len - 1]));

                const c = &ld.config;
                const kv_bits: u64 = if (kv.scheme == .off) 16 else kv.bits;
                const chunk = prefill_plan.requestPrefillChunk(c.prefillScoreHeadDim(), c.num_attention_heads, prompt.len, c.has_sliding_window, c.isMoe(), c.longCtxGated(), 0, bills_ledger.checkpointStrideBase(c), bills_ledger.chunkBoundsOf(c).max_given);
                var wide = c.*;
                wide.pinned_context = 1 << 20;
                const billed = bills_mlx.commitTrimBytes(&wide, prompt.len, n, kv_bits, chunk, .{ .mtp_on = true });
                errdefer std.debug.print("cooler contract: speculative commit (head_quant={}) at {d}+{d} tokens peaked {d} B past slot against {d} B billed\n", .{ head_quant, prompt.len, gen_len, peak, billed });
                try testing.expect(peak <= billed);
            }
        }
    }.run);
}
