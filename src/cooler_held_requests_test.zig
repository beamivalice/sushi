//! The Sushi Cooler contract's request-level cells on a held load (`contract.heldLoad`): one served load per fixture
//! for the step, read back at rest after every test, and that read's own test. The runner and the shared helpers are in
//! `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const mlx = @import("mlx.zig");
const arch_handle = @import("arch/handle.zig");
const test_support = @import("test_support.zig");
const arch_sched = @import("arch/sched.zig");
const io = std.Io.Threaded.global_single_threaded.io();
const contract = @import("cooler_contract_test.zig");
const heldLoad = contract.heldLoad;
const Load = contract.Load;
const Served = contract.Served;
const Sheet = contract.Sheet;
const eachArch = contract.eachArch;
const eachFixture = contract.eachFixture;
const eachLayout = contract.eachLayout;
const onTheCut = contract.onTheCut;
const firstAsks = contract.firstAsks;
const greedy = contract.greedy;
const Generator = @import("generate.zig").Generator;
const mtp_round = @import("mtp_round.zig");
const prefill_job = @import("prefill_job.zig");
const expectError = @import("test_expect.zig").expectError;
const Tokenizer = @import("text/tokenizer.zig").Tokenizer;
const SamplingParams = @import("sampler.zig").SamplingParams;
const ContractOf = contract.ContractOf;
const qwenTinyServed = contract.qwenTinyServed;
const eachDraftingArch = contract.eachDraftingArch;
const servedOn = contract.servedOn;
const serial = contract.serial;
const heldRest = contract.heldRest;
const Group = @import("cooler_requests_test.zig").Group;
const capInForce = @import("cooler_requests_test.zig").capInForce;
const poolInUse = @import("cooler_requests_test.zig").poolInUse;

test "cooler contract: a wide forward that reads out every row's logits, as `sushi kld` runs one, runs under its cap" {
    try eachFixture(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            {
                var cfg = try contract.prepareConfig(C, dir, true);
                defer cfg.deinit(testing.allocator);
                // On the ledger a wide forward runs in the region its load measured (`hy4 plan: a prefill chunk of every
                // width ... runs in the region its load measured`); a `sushi kld` load is off the ledger and uncapped.
                try contract.requirePoolCap(&cfg);
            }
            const ld = try heldLoad(C, dir);
            const a = testing.allocator;
            for ([_]usize{ 418, 2048 }) |width| {
                const wide = try a.alloc(u32, width);
                defer a.free(wide);
                for (wide, 0..) |*t, i| t.* = ids[i % ids.len];
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                try ld.xfm.resetCache();
                ld.xfm.bindOwnRows(width);
                const arr = mlx.mlx_array_new_data(@ptrCast(wide.ptr), &[_]c_int{ 1, @intCast(width) }, 2, .int32);
                defer _ = mlx.mlx_array_free(arr);
                var ctx = ld.xfm.defaultCtx();
                errdefer std.debug.print("cooler contract: a {d}-row forward reading out every row\n", .{width});
                const logits = try @import("model_handle.zig").forwardWith(ld.xfm, &ctx, arr);
                defer _ = mlx.mlx_array_free(logits);
                try mlx.check(mlx.mlx_array_eval(logits));
                const read: usize = if (@hasDecl(C, "reads_out_last_row_only")) 1 else width;
                try testing.expectEqual(@as(c_int, @intCast(read)), mlx.getShape(logits)[1]);
            }
        }
    }.run);
}

test "cooler contract: a decode after a long Cooler prefill grows the engine's pool by no more than its forward's cap" {
    try eachFixture(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const cooler = try heldLoad(C, dir);
            const a = testing.allocator;
            const len: usize = 4097;
            const long = try a.alloc(u32, len);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];
            const Body = struct {
                fn decode(ld: *Load, gen: *Generator) anyerror!void {
                    // From what the prefill left in use: each step's scratch, within a one-row forward's cap.
                    mlx.engine.close();
                    const in0 = Sheet.now().in_use;
                    mlx.engine.resetPoolPeak(.process);
                    var steps: usize = 0;
                    while (try gen.next(testing.allocator)) |_| steps += 1;
                    mlx.engine.close();
                    const grew = mlx.engine.poolHeldPeak(.process) -| in0;
                    const is_ledger = @import("billing/ledger_plan.zig").ledgerArch(&ld.config);
                    const cap = if (is_ledger)
                        @import("arch/handle.zig").restCap(&ld.config)
                    else blk: {
                        const bp = @import("billing/policy.zig");
                        const step_scratch: u64 = if (bp.billingOf(&ld.config).request_bill) |f| sblk: {
                            const kv_bits = bp.defaultKvBits(&ld.config);
                            const warm = bp.WarmPrefix{ .matched_tokens = len };
                            const with_step = f(&ld.config, len, @intCast(steps), kv_bits, 1, warm) orelse break :sblk 0;
                            const state_only = f(&ld.config, len, @intCast(steps), kv_bits, 0, warm) orelse break :sblk 0;
                            break :sblk with_step -| state_only;
                        } else 0;
                        break :blk bp.BILL_MARGIN_BYTES +| step_scratch;
                    };
                    if (!is_ledger) try testing.expect(Sheet.now().in_use <= in0);
                    if (grew > cap) std.debug.print("cooler contract: {d} decode steps after a {d}-token prefill grew the pool {d} KB over its {d} KB {s}\n", .{ steps, len, grew >> 10, cap >> 10, if (is_ledger) "resting cap" else "decode cap" });
                    try testing.expect(grew <= cap);
                }
            };
            try withPrefilled(cooler, long, 4, 4096, cooler, Body.decode);
        }
    }.run);
}

test "cooler contract: a served cold prefill past the reservation floor, whose first chunk grows the request's whole reserved cache, runs under its chunks' caps" {
    try eachFixture(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            // The owner's agent turn, 40,388 tokens cold at 4,096 a chunk. A cut's one attention layer reserves the
            // context's whole rest to outgrow its first chunk's cap, as the real pack's twelve do at 256,000.
            const len: usize = 40388;
            const max_tokens: u32 = 1_000_000;
            {
                var cfg = try contract.prepareConfig(C, dir, true);
                defer cfg.deinit(a);
                if (!cfg.reservesKvCapacity() or cfg.max_position_embeddings < len + max_tokens) return error.SkipZigTest;
            }
            const ld = try heldLoad(C, dir);
            const long = try a.alloc(u32, len);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];
            const Body = struct {
                fn reserved(l: *Load, _: *Generator) anyerror!void {
                    try testing.expect(l.xfm.cache.reserve_tokens >= len + max_tokens);
                }
            };
            errdefer std.debug.print("cooler contract: a cold {d}-token prefill at 4096 rows a chunk reserving {d} more\n", .{ len, max_tokens });
            try withPrefilled(ld, long, max_tokens, 4096, ld, Body.reserved);
        }
    }.run);
}

test "cooler contract: a Cooler request refused at any pool buffer site fails as TransientCapExceeded once the scheduler settles it, leaving no latch, and every later request on the same load says the same tokens" {
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(testing.allocator);
    const S = struct {
        var sites: *std.AutoHashMapUnmanaged(u64, void) = undefined;
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            defer mlx.engine.fault.disarm();
            const ld = try heldLoad(C, dir);
            // A speculative round's plan follows measured costs and live sync times, so its draft count, and the asks
            // with it, change from request to request; pinned (as --mtp-min-depth 3 --mtp-max-depth 3) every request
            // makes the same asks and the sweep proves each one.
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const bounds = depth_bounds.active;
            defer depth_bounds.active = bounds;
            depth_bounds.active = .{ .min = 3, .max = 3 };
            for ([_]usize{ 1, 9 }) |plen| for ([_]bool{ false, true }) |spec| {
                if (spec and !@hasDecl(C, "specTokens")) continue;
                const prompt = ids[0..@min(ids.len, plen)];
                var want = try requestOf(C, ld, prompt, 4, spec);
                defer want.deinit(a);
                const Req = struct {
                    ld: *Load,
                    prompt: []const u32,
                    spec: bool,
                    fn go(q: @This()) anyerror!void {
                        var got = try requestOf(C, q.ld, q.prompt, 4, q.spec);
                        got.deinit(testing.allocator);
                    }
                };
                // One clean request records every pool buffer's site; each is refused at its first ask, on the first arm
                // and fixture of the arch that reaches it. A speculative request's asks do not come in the same order
                // every time, so a point is a site's n-th ask.
                const points = try firstAsks(a, sites, C, Req{ .ld = ld, .prompt = prompt, .spec = spec }, Req.go);
                defer a.free(points);
                const base = Sheet.now();
                for (points, 0..) |pt, at| {
                    errdefer std.debug.print("cooler contract: a {s} request of {d} tokens refused at point {d} (a site's ask {d})\n", .{ if (spec) "speculative" else "plain", prompt.len, at, pt.n });
                    mlx.engine.fault.armAt(pt);
                    const r = requestOf(C, ld, prompt, 4, spec);
                    const fired = !mlx.engine.fault.armed();
                    mlx.engine.fault.disarm();
                    if (r) |got| {
                        var g = got;
                        g.deinit(a);
                    } else |e| try testing.expectEqualStrings("TransientCapExceeded", mlx.settledErrorName(e));
                    try testing.expect(!mlx.errorPending());
                    if (!fired and pt.strict) {
                        std.debug.print("cooler contract: a {s} request never made ask {d} of a site its recording made\n", .{ if (spec) "speculative" else "plain", pt.n });
                        return error.TestUnexpectedResult;
                    }
                    var after = try requestOf(C, ld, prompt, 4, spec);
                    defer after.deinit(a);
                    try testing.expectEqualSlices(u32, want.items, after.items);
                    try testing.expectEqual(base, Sheet.now());
                }
            };
        }
    };
    S.sites = &seen;
    try eachLayout(S.run);
}

test "cooler contract: a Cooler prefill hands each chunk's free buffers back, so a long prompt holds no more free than one chunk" {
    const Q = ContractOf("qwen4");
    if (comptime @hasDecl(Q, "prompt")) return prefillHandsChunksBack(Q);
    return error.SkipZigTest;
}

test "cooler contract: a cache cut to its rows at a request's end holds one buffer's copy past itself, as its bill prices, and gives the reservation back" {
    const Q = ContractOf("qwen4");
    if (comptime @hasDecl(Q, "prompt")) return commitCutHoldsOneBuffer(Q);
    return error.SkipZigTest;
}

test "cooler contract: a served speculative request refused at any pool buffer site its plain request lacks leaves no dispatch open, leaves the pool as it was, and the next says its tokens" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            depth_bounds.active = .{ .min = 3, .max = 3 };
            var p: [40]u32 = undefined;
            for (&p, 0..) |*t, i| t.* = ids[(i * 5 + 1) % ids.len];
            var from: u32 = 0;
            var want = try sv.requestWith(&p, 6, .{ .temperature = 0 }, true, &from);
            defer want.deinit(a);
            const Req = struct {
                sv: *Served,
                p: []const u32,
                mtp: bool,
                fn go(q: @This()) anyerror!void {
                    _ = try q.sv.requestToCleanup(q.p, 6, q.mtp);
                }
            };
            // A round's verify holds what its rollback needs on the request's own state, and its forward asks at
            // the sites a prefill chunk does: eight frames tell the two apart, whose unwinding differs above it.
            const sites = &mlx.engine.fault.sites;
            defer sites.* = .{};
            sites.* = .{ .lasts = false, .frames = 8 };
            const plain = try mlx.sweepSites(a, sites, Req{ .sv = &sv, .p = &p, .mtp = false }, Req.go);
            defer a.free(plain);
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            for (plain) |pt| try seen.put(a, pt.site, {});
            const all = try mlx.sweepSites(a, sites, Req{ .sv = &sv, .p = &p, .mtp = true }, Req.go);
            defer a.free(all);
            const base = Sheet.now();
            for (all, 0..) |pt, at| {
                if (seen.contains(pt.site)) continue;
                errdefer std.debug.print("cooler contract: a speculative request refused at pool point {d} of {d} (ask {d} of its site)\n", .{ at, all.len, pt.n });
                mlx.engine.fault.armAt(pt);
                const open = try sv.requestToCleanup(&p, 6, true);
                const fired = !mlx.engine.fault.armed();
                mlx.engine.fault.disarm();
                try testing.expect(!mlx.errorPending());
                try testing.expect(fired or !pt.strict);
                try testing.expectEqual(@as(u32, 0), open);
                try testing.expect(Sheet.now().in_use <= base.in_use);
                var got = try sv.requestWith(&p, 6, .{ .temperature = 0 }, true, &from);
                defer got.deinit(a);
                try testing.expectEqualSlices(u32, want.items, got.items);
                const now = Sheet.now();
                try testing.expectEqual(base.in_use, now.in_use);
                try testing.expectEqual(@as(u32, 0), now.open);
            }
        }
    }.run);
}

test "cooler contract: a prompt token id outside the model's vocabulary is refused before any forward reads past the embedding" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const cooler = try heldLoad(C, dir);
            const past: u32 = @intCast(cooler.config.vocab_size);
            try expectError(error.PromptTokenOutOfVocab, greedy(cooler, &.{ ids[0], past }, 1));
        }
    }.run);
}

test "cooler contract held loads: a held load on the ledger holds its whole budget, so the next held load of any fixture opens once it is unloaded" {
    const H = ContractOf("hy4flash");
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(H, "prompt") or !@hasDecl(Q, "prompt")) return error.SkipZigTest;
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const envs = [_][:0]const u8{ "HY4_BF16_TINY", "HY4_STQ_TINY", "QWEN4_STQ_TINY" };
    var dirs: [envs.len][]const u8 = undefined;
    for (envs, &dirs) |env, *dir| {
        if (!contract.fixtureChosen(contract.selection(), env)) return error.SkipZigTest;
        dir.* = std.mem.span(std.c.getenv(env) orelse return error.SkipZigTest);
    }
    // Each opens beside the one before and, once the ledger's has gone, serves a request.
    const Open = struct {
        fn serves(comptime C: type, dir: []const u8) !void {
            const ids = try C.prompt(testing.allocator, dir);
            defer testing.allocator.free(ids);
            const ld = heldLoad(C, dir) catch |e| {
                std.debug.print("cooler contract: the held load of {s} beside the held loads before it: {s}\n", .{ std.fs.path.basename(dir), @errorName(e) });
                return e;
            };
            var got = try greedy(ld, ids[0..9], 3);
            got.deinit(testing.allocator);
        }
    };
    try Open.serves(H, dirs[0]);
    try Open.serves(H, dirs[1]);
    try Open.serves(Q, dirs[2]);
}

test "cooler contract held loads: 3-model co-residence donor cede, rollback, NarrowArena suspend/resume, and staggered unload/reload preserve bit-exact tokens and zero leaks" {
    const arch_reg = @import("arch/registry.zig");
    if (comptime !@hasField(arch_reg.Tag, "hy4flash") or !@hasField(arch_reg.Tag, "qwen4") or !@hasField(arch_reg.Tag, "dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const envs = [_][:0]const u8{ "HY4_STQ_TINY", "QWEN4_STQ_TINY", "DSV41_STQ_TINY" };
    var dirs: [envs.len][]const u8 = undefined;
    for (envs, &dirs) |env, *dir| {
        if (!contract.fixtureChosen(contract.selection(), env)) return error.SkipZigTest;
        dir.* = std.mem.span(std.c.getenv(env) orelse return error.SkipZigTest);
    }

    const gpu_mem = @import("gpu_mem.zig");
    const ledger_mod = @import("billing/ledger.zig");
    const registry_mod = @import("model_registry.zig");
    const scheduler = @import("scheduler.zig");
    const static_bill = @import("billing/static_bill.zig");
    const expert_io = @import("expert_io.zig");
    const Hy4C = arch_reg.Mod(.hy4flash).cooler_contract;
    const QwenC = arch_reg.Mod(.qwen4).cooler_contract;
    const DsC = arch_reg.Mod(.dsv41).cooler_contract;

    contract.unloadHeldOnLedger();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);

    const a = testing.allocator;
    const base_narrow = mlx.engine.narrowArenaTotal();
    const base_wide = mlx.engine.wideArenaTotal();
    const base_arena = gpu_mem.engineHeld().arena;
    const base_unseen = ledger_mod.unseenBeside(null);

    const hy4_ids = try Hy4C.prompt(a, dirs[0]);
    defer a.free(hy4_ids);
    const qwen_ids = try QwenC.prompt(a, dirs[1]);
    defer a.free(qwen_ids);
    const ds_ids = try DsC.prompt(a, dirs[2]);
    defer a.free(ds_ids);

    const hy4_prompt = hy4_ids[0..@min(hy4_ids.len, 24)];
    const qwen_prompt = qwen_ids[0..@min(qwen_ids.len, 16)];
    const ds_prompt = ds_ids[0..@min(ds_ids.len, 20)];
    const hy4_max: u32 = 6;
    const qwen_max: u32 = 12;
    const ds_max: u32 = 6;

    // ── Phase 1: Unbudgeted streamed Model A (takes full machine ceiling) + preview + cede/rollback parity.
    var mod_a: Load = undefined;
    try mod_a.prepare(Hy4C, dirs[0], true);
    mod_a.config.stream_mtp_head = false;
    mod_a.config.expert_cache_bytes = 200_000;
    mod_a.config.expert_memory_budget_tenths = 0; // unbudgeted donor holding full ceiling
    try mod_a.loadLight(dirs[0]);
    var a_open = true;
    defer if (a_open) {
        _ = mod_a.close();
    };

    const a_eng = mod_a.xfm.expert_stream orelse return error.TestExpectedExpertStream;
    try testing.expect(!a_eng.allResident());
    const a_ledger = mod_a.config.static_ledger orelse return error.TestUnexpectedResult;
    const narrow_a = mod_a.xfm.arch_state.hy4flash.model.?.plans.?.host.narrowBytes();
    try testing.expect(narrow_a > 0);
    try testing.expectEqual(base_narrow + narrow_a, mlx.engine.narrowArenaTotal());

    // Capture solo baseline for Model A.
    var a_want = try greedy(&mod_a, hy4_prompt, hy4_max);
    defer a_want.deinit(a);

    // Wire ModelRegistry with 3 slots under auto-cap + static ceiling matching A's unbudgeted ceiling.
    const a_budget_init = a_ledger.budget();
    const a_floor = a_ledger.floorBytes();
    const a_bill = a_ledger.snapshot().modelBill();
    try testing.expect(a_budget_init > a_floor);
    try testing.expect(a_ledger.cedableAfterParked() > 0);

    const reg = try registry_mod.ModelRegistry.init(a, io, null, 3, a_budget_init * 4 / 5, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = a_budget_init;

    const entry_a = try reg.registerStub("model-a", dirs[0], a_bill);
    const entry_b = try reg.registerStub("model-b", dirs[1], 2 << 30);
    const entry_c = try reg.registerStub("model-c", dirs[2], 2 << 30);
    var tok_a = Tokenizer.initEmpty(a);
    defer tok_a.deinit();
    var tok_b = Tokenizer.initEmpty(a);
    defer tok_b.deinit();
    var tok_c = Tokenizer.initEmpty(a);
    defer tok_c.deinit();

    entry_a.config = &mod_a.config;
    entry_a.handle = mod_a.h;
    entry_a.tokenizer = &tok_a;
    defer {
        entry_a.config = null;
        entry_a.handle = null;
        entry_a.tokenizer = null;
        entry_b.config = null;
        entry_b.handle = null;
        entry_b.tokenizer = null;
        entry_c.config = null;
        entry_c.handle = null;
        entry_c.tokenizer = null;
    }
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(entry_a, a_bill);
    {
        // Pre-load preview for loading Model B (2 GiB) beside unbudgeted Model A: 0 unloads, donor A cedes 2 GiB!
        var un_buf: [4]*registry_mod.LoadedModel = undefined;
        var cd_buf: [4]registry_mod.ModelRegistry.PreviewDonor = undefined;
        var pn_buf: [4]*registry_mod.LoadedModel = undefined;
        const pv = reg.previewLoadLocked(entry_b, 2 << 30, true, 0, &un_buf, &cd_buf, &pn_buf);
        try testing.expect(pv.fits);
        try testing.expectEqual(@as(usize, 0), pv.unload_len);
        try testing.expectEqual(@as(usize, 1), pv.cede_len);
        try testing.expectEqualStrings("model-a", cd_buf[0].entry.id);
        try testing.expectEqual(@as(u64, 2 << 30), cd_buf[0].total_bytes);
    }
    reg.mutex.unlock(io);

    // Donor cede + rollback round-trip: budget, served context, and unseenBeside restore bit-exactly.
    const ctx_init = a_ledger.context.load(.acquire);
    const unseen_init = ledger_mod.unseenBeside(null);
    const half_cede = a_ledger.cedableNow() / 2;
    try testing.expect(half_cede > 0);
    const given_rb = a_ledger.cede(half_cede);
    try testing.expectEqual(half_cede, given_rb);
    try testing.expectEqual(a_budget_init - given_rb, a_ledger.budget());
    try testing.expect(a_ledger.budget() >= a_floor);
    try testing.expect(a_ledger.context.load(.acquire) >= a_ledger.served_context.load(.acquire));
    a_ledger.restoreCeded(given_rb);
    try testing.expectEqual(a_budget_init, a_ledger.budget());
    try testing.expectEqual(ctx_init, a_ledger.context.load(.acquire));
    try testing.expectEqual(unseen_init, ledger_mod.unseenBeside(null));
    var a_after_rb = try greedy(&mod_a, hy4_prompt, hy4_max);
    defer a_after_rb.deinit(a);
    try testing.expectEqualSlices(u32, a_want.items, a_after_rb.items);

    // ── Phase 2: Cede unbudgeted Model A down to seal floor (exercising static_bill.cedeFromDonor) and co-load B + C.
    const want_room = a_ledger.cedableAfterParked();
    const cede_res = static_bill.cedeFromDonor(entry_a, want_room, &.{});
    try testing.expect(cede_res.given > 0);
    try testing.expect(a_ledger.budget() >= a_floor);
    try testing.expect(a_ledger.context.load(.acquire) >= a_ledger.served_context.load(.acquire));

    var mod_b: Load = undefined;
    try mod_b.prepare(QwenC, dirs[1], true);
    mod_b.config.overrides.mtp = false;
    mod_b.config.expert_memory_budget_tenths = 20;
    mod_b.config.max_concurrent = 2;
    try mod_b.loadLight(dirs[1]);
    var b_open = true;
    defer if (b_open) {
        _ = mod_b.close();
    };

    var mod_c: Load = undefined;
    try mod_c.prepare(DsC, dirs[2], true);
    mod_c.config.stream_mtp_head = false;
    mod_c.config.expert_memory_budget_tenths = 20;
    try mod_c.loadLight(dirs[2]);
    var c_open = true;
    defer if (c_open) {
        _ = mod_c.close();
    };

    const narrow_b = mod_b.xfm.arch_state.qwen4.plans.?.host.narrowBytes();
    const narrow_c = mod_c.xfm.arch_state.dsv41.model.?.plans.?.host.narrowBytes();
    try testing.expect(narrow_b > 0 and narrow_c > 0);
    try testing.expectEqual(base_narrow + narrow_a + narrow_b + narrow_c, mlx.engine.narrowArenaTotal());
    try testing.expectEqual(mlx.engine.wideArenaTotal() + mlx.engine.narrowArenaTotal(), gpu_mem.engineHeld().arena);

    var b_want = try greedy(&mod_b, qwen_prompt, qwen_max);
    defer b_want.deinit(a);
    var c_want = try greedy(&mod_c, ds_prompt, ds_max);
    defer c_want.deinit(a);

    entry_b.config = &mod_b.config;
    entry_b.handle = mod_b.h;
    entry_b.tokenizer = &tok_b;
    entry_c.config = &mod_c.config;
    entry_c.handle = mod_c.h;
    entry_c.tokenizer = &tok_c;
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(entry_b, mod_b.config.static_ledger.?.snapshot().modelBill());
    reg.markReadyLocked(entry_c, mod_c.config.static_ledger.?.snapshot().modelBill());
    reg.mutex.unlock(io);

    // ── Phase 3: 2-round 3-model concurrent interleaved stress + NarrowArena suspend/resume hosting.
    var sch = scheduler.submitTestScheduler(a, 6);
    sch.kv_quant = null;
    sch.metrics = null;
    sch.inflight_prefill_tokens = .init(0);
    sch.inflight_prefill_expected = .init(0);
    sch.resident_live_kv_bytes = .init(0);
    sch.live_session_count = 0;
    sch.registry = reg;
    sch.digest_mu = .init;
    sch.tiers_declined = .init(0);
    sch.force_batched = false;
    defer {
        sch.pending.deinit(a);
        sch.prefilling.deinit(a);
        sch.decoding.deinit(a);
    }

    const Hold = struct {
        var eng: ?*@import("expert_stream.zig").Engine = null;
        var target_ticks: std.atomic.Value(u64) = .init(0);
        fn jobHook(_: *expert_io.FillPool, idx: usize) void {
            if (idx != 0) return;
            const e = eng orelse return;
            const goal = target_ticks.load(.acquire);
            if (goal == 0) return;
            var spins: usize = 0;
            while (e.hosted_ticks_total.load(.acquire) < goal and spins < 200) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    };
    Hold.eng = a_eng;
    Hold.target_ticks.store(0, .release);
    a_eng.io_pool.?.job_hook = Hold.jobHook;
    defer {
        if (a_open) a_eng.io_pool.?.job_hook = null;
        Hold.eng = null;
    }

    const late_before = mlx.engine.latePipelines();
    mlx.engine.late_names.clear();
    var total_hosted: u64 = 0;

    for (0..2) |round| {
        var loop: scheduler.LoopState = .{};
        defer loop.active.deinit(a);
        var slots: [3]?*scheduler.Slot = .{ null, null, null };
        defer {
            scheduler.endPrefilling(&sch);
            for (slots) |s| if (s) |x| sch.complete(x);
            sch.drainCleanupQueue();
        }

        // Prefill Model B and Model C first so both are actively decoding when streamed Model A starts fill waits.
        slots[1] = try sch.submit(.{ .model = entry_b, .prompt_ids = qwen_prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = qwen_max, .enable_mtp = false });
        var iters: usize = 0;
        while (slots[1].?.state == .pending_prefill and iters < 64) : (iters += 1) {
            _ = scheduler.admitPending(&sch);
            if (!scheduler.loopUnit(&sch, &loop)) break;
        }
        loop.share = .{};
        slots[2] = try sch.submit(.{ .model = entry_c, .prompt_ids = ds_prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = ds_max, .enable_mtp = false });
        iters = 0;
        while (slots[2].?.state == .pending_prefill and iters < 64) : (iters += 1) {
            _ = scheduler.admitPending(&sch);
            if (!scheduler.loopUnit(&sch, &loop)) break;
        }
        loop.share = .{};
        try testing.expect(slots[1].?.state == .decoding and slots[2].?.state == .decoding);

        // Submit streamed Model A and arm fill-wait hosting so B and C run hosted NarrowArena ticks while A suspends.
        const hosted_start = a_eng.hosted_ticks_total.load(.acquire);
        Hold.target_ticks.store(hosted_start + 2, .release);
        slots[0] = try sch.submit(.{ .model = entry_a, .prompt_ids = hy4_prompt, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = hy4_max, .enable_mtp = false });
        iters = 0;
        while (((slots[0].?.state == .pending_prefill or slots[0].?.joinsTick()) or
            slots[1].?.joinsTick() or slots[2].?.joinsTick()) and iters < 4096) : (iters += 1)
        {
            _ = scheduler.admitPending(&sch);
            if (!scheduler.loopUnit(&sch, &loop)) break;
        }
        Hold.target_ticks.store(0, .release);

        const round_hosted = a_eng.hosted_ticks_total.load(.acquire) - hosted_start;
        errdefer std.debug.print("3-model stress round {d}: a={s}/{?s} b={s}/{?s} c={s}/{?s} hosted={d}\n", .{
            round,
            @tagName(slots[0].?.state),
            slots[0].?.error_code,
            @tagName(slots[1].?.state),
            slots[1].?.error_code,
            @tagName(slots[2].?.state),
            slots[2].?.error_code,
            round_hosted,
        });
        try testing.expect(round_hosted >= 2);
        total_hosted += round_hosted;
        for (slots) |s| {
            try testing.expectEqual(@as(?[]const u8, null), s.?.error_code);
            try testing.expect(s.?.finished);
        }
        try testing.expectEqualSlices(u32, a_want.items, slots[0].?.legacy_gen.?.generated_ids.items);
        try testing.expectEqualSlices(u32, b_want.items, slots[1].?.legacy_gen.?.generated_ids.items);
        try testing.expectEqualSlices(u32, c_want.items, slots[2].?.legacy_gen.?.generated_ids.items);
    }
    try testing.expect(total_hosted >= 4);
    try testing.expectEqual(late_before, mlx.engine.latePipelines());

    // ── Phase 4: Staggered unload of middle Model B -> surviving A+C stay bit-exact -> reload B -> unload all -> 0 leak.
    entry_b.config = null;
    entry_b.handle = null;
    entry_b.tokenizer = null;
    _ = mod_b.close();
    b_open = false;
    try testing.expectEqual(base_narrow + narrow_a + narrow_c, mlx.engine.narrowArenaTotal());

    var a_surv = try greedy(&mod_a, hy4_prompt, hy4_max);
    defer a_surv.deinit(a);
    try testing.expectEqualSlices(u32, a_want.items, a_surv.items);
    var c_surv = try greedy(&mod_c, ds_prompt, ds_max);
    defer c_surv.deinit(a);
    try testing.expectEqualSlices(u32, c_want.items, c_surv.items);

    // Reload Model B beside surviving A and C.
    try mod_b.prepare(QwenC, dirs[1], true);
    mod_b.config.overrides.mtp = false;
    mod_b.config.expert_memory_budget_tenths = 20;
    try mod_b.loadLight(dirs[1]);
    b_open = true;
    try testing.expectEqual(base_narrow + narrow_a + narrow_b + narrow_c, mlx.engine.narrowArenaTotal());
    var b_reloaded = try greedy(&mod_b, qwen_prompt, qwen_max);
    defer b_reloaded.deinit(a);
    try testing.expectEqualSlices(u32, b_want.items, b_reloaded.items);

    // Teardown all 3 models cleanly and verify zero arena or ledger leaks.
    a_eng.io_pool.?.job_hook = null;
    Hold.eng = null;
    entry_a.config = null;
    entry_a.handle = null;
    entry_a.tokenizer = null;
    entry_c.config = null;
    entry_c.handle = null;
    entry_c.tokenizer = null;
    _ = mod_b.close();
    b_open = false;
    _ = mod_c.close();
    c_open = false;
    _ = mod_a.close();
    a_open = false;
    mlx.engine.close();
    mlx.engine.trim();

    try testing.expectEqual(base_narrow, mlx.engine.narrowArenaTotal());
    try testing.expectEqual(base_wide, mlx.engine.wideArenaTotal());
    try testing.expectEqual(base_arena, gpu_mem.engineHeld().arena);
    try testing.expectEqual(base_unseen, ledger_mod.unseenBeside(null));
}

test "cooler contract: a Cooler image request refused at any pool buffer site a text request lacks frees what it made, the embedding its rows splice into too" {
    try servedOn("qwen4", &.{"QWEN4_BF16_TINY"}, struct {
        const Req = struct {
            ld: *Load,
            prompt: []const u32,
            fn go(q: @This()) anyerror!void {
                var got = try greedy(q.ld, q.prompt, 2);
                got.deinit(testing.allocator);
            }
        };

        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            defer mlx.engine.fault.disarm();
            // A cut fixture's vocabulary may end before its image placeholder: no prompt can carry one.
            {
                var cfg = try contract.prepareConfig(Q, dir, true);
                defer cfg.deinit(a);
                if (cfg.image_token_id == 0 or cfg.image_token_id >= cfg.vocab_size) return error.SkipZigTest;
            }
            const ld = try heldLoad(Q, dir);
            var prompt: [12]u32 = undefined;
            for (&prompt, 0..) |*t, i| t.* = if (i >= 3 and i < 7) ld.config.image_token_id else ids[i % ids.len];
            {
                // The rows are the cell's own, not a served request's state (the tower's encode writes them).
                const turn = test_support.openTurn(ld.h, &ld.config);
                defer turn.end();
                const scope = mlx.engine.enter(ld.xfm.s);
                defer scope.end();
                var rows = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(rows);
                try mlx.check(mlx.mlx_zeros(&rows, &[_]c_int{ 1, 4, @intCast(ld.config.hidden_size) }, 3, .bfloat16, ld.xfm.s));
                try mlx.check(mlx.mlx_array_eval(rows));
                ld.xfm.vision_embeddings = rows;
            }
            defer {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                _ = mlx.mlx_array_free(ld.xfm.vision_embeddings.?);
                ld.xfm.vision_embeddings = null;
            }
            // A text request's sites are the request sweep's; this one refuses those the image's rows add.
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            var text: [12]u32 = undefined;
            for (&text, 0..) |*t, i| t.* = ids[i % ids.len];
            a.free(try firstAsks(a, &seen, Q, Req{ .ld = ld, .prompt = &text }, Req.go));
            const points = try firstAsks(a, &seen, Q, Req{ .ld = ld, .prompt = &prompt }, Req.go);
            defer a.free(points);
            if (points.len == 0) {
                @import("test_note.zig").notePartSkipped("an image request with no pool buffer site of its own");
                return error.SkipZigTest;
            }
            const base = Sheet.now();
            var msg: [300]u8 = undefined;
            for (points, 0..) |pt, at| {
                mlx.engine.fault.armAt(pt);
                const r = Req.go(.{ .ld = ld, .prompt = &prompt });
                const fired = !mlx.engine.fault.armed();
                mlx.engine.fault.disarm();
                if (r) |_| try testing.expect(!mlx.errorPending()) else |_| _ = mlx.takeError(&msg);
                errdefer std.debug.print("cooler contract: an image request refused at point {d} of {d} left {any} -> {any}\n", .{ at, points.len, base, Sheet.now() });
                try testing.expect(fired or !pt.strict);
                // A request leaves the load's caches as it found them only once one runs whole after the refusal.
                try Req.go(.{ .ld = ld, .prompt = &prompt });
                try testing.expectEqual(base, Sheet.now());
            }
        }
    }.run);
}

test "cooler contract: a Cooler load's /props names Sushi Cooler as the engine its forwards run on" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            _ = ids;
            const ld = try heldLoad(C, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            try testing.expectEqualStrings("sushi-cooler", @import("models_api.zig").propsSettingsFor(sv.entry).engine);
        }
    }.run);
}

test "cooler contract: two unseeded sampled requests under one sampler decoded at once serve, plain and speculative, each row drawn under its own request's key (#106)" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var long: [120]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
            // Rows that sample alike with no seed draw as one: the issue's sampler, temperature alone, and min-p.
            for ([_]SamplingParams{ .{ .temperature = 0.6, .top_p = 0.95, .top_k = 20 }, .{ .temperature = 0.8 }, .{ .temperature = 0.7, .min_p = 0.05 } }) |sp| {
                for ([_]bool{ false, true }) |mtp| try sv.concurrent(&.{ long[0..40], long[0..101] }, 12, sp, mtp);
            }
        }
    }.run);
}

test "cooler contract: a grouped tick after another request's prefill chunk runs under no cap that chunk installed, and both requests serve, plain (#106)" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var long: [300]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            try groupedAfterPrefill(&sv, &long, false);
        }
    }.run);
}

test "cooler contract: four requests, three speculative and one plain, the last prefilled beside three decoding, tick under no cap a prefill chunk installed, at every tick and every turn of the model after it, and all serve (#106)" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            sv.sch.queue_cap = 4;
            var long: [101]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            // The issue's widths: every speculative row at depth 2. The plain row's tick joins the speculative rounds.
            try joinedAfterPrefill(&sv, &.{ long[0..40], long[0..60], long[0..80], long[0..101] }, &.{ true, true, true, false }, 12);
        }
    }.run);
}

test "cooler contract: three speculative requests, one restored from its last turn and prefilled beside two decoding, tick under no cap that prefill installed, at every tick and every turn of the model after it, and all serve (#112)" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            sv.sch.queue_cap = 3;
            const a = testing.allocator;
            var conv: std.ArrayList(u32) = .empty;
            defer conv.deinit(a);
            for (0..1500) |i| try conv.append(a, ids[(i * 7 + i / ids.len) % ids.len]);
            var f: u32 = 0;
            var reply = try sv.request(conv.items, 16, &f);
            defer reply.deinit(a);
            try conv.appendSlice(a, reply.items);
            for (0..200) |i| try conv.append(a, ids[(i * 13 + 101) % ids.len]);
            // Rows of like lengths, as the issue's long sessions: the planner groups them only within its pad waste.
            var other: [1600]u32 = undefined;
            for (&other, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            try joinedAfterPrefill(&sv, &.{ other[0..1500], other[0..1600], conv.items }, &.{ true, true, true }, 24);
            try testing.expect(sv.reused > 0);
        }
    }.run);
}

test "cooler contract: a Cooler load's sampled speculative requests, seeded or not, serve and ask nothing of MLX" {
    try eachDraftingArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (comptime !@hasDecl(C, "specTokensWith")) return error.SkipZigTest;
            const a = testing.allocator;
            const cooler = try heldLoad(C, dir);
            const cases = [_]SamplingParams{
                .{ .temperature = 0.8, .top_p = 0.95 },
                .{ .temperature = 0.8, .top_p = 0.95, .seed = 7 },
                .{ .temperature = 1.0, .top_k = 20 },
            };
            // The sampler's draw follows no prompt length: each length's forward is the greedy cell's.
            const prompt = ids[0..@min(ids.len, 9)];
            for (cases) |sampling| {
                const turn = arch_handle.turnFor(cooler.h, &cooler.config);
                defer turn.end();
                defer arch_sched.endRequest(&cooler.config);
                const calls = mlx.engine.mlxCalls();
                // A fixture with no drafter skips, which is no failure to name.
                var skipped = false;
                errdefer if (!skipped) std.debug.print("cooler contract: sampled speculative request over {d} tokens, seed {?d}, top_k {d}\n", .{ prompt.len, sampling.seed, sampling.top_k });
                var got = C.specTokensWith(a, cooler.xfm, prompt, 12, sampling) catch |e| {
                    skipped = e == error.SkipZigTest;
                    return e;
                };
                defer got.deinit(a);
                try testing.expectEqual(@as(usize, 12), got.items.len);
                try testing.expectEqual(calls, mlx.engine.mlxCalls());
            }
        }
    }.run);
}

test "cooler contract: a seeded sampled speculative request says the seeded serial request's tokens, again after another request and at every pinned depth" {
    try eachDraftingArch(struct {
        fn spec(ld: *Load, comptime C: type, prompt: []const u32, n: u32, sampling: SamplingParams, depth: u32) !std.ArrayList(u32) {
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            return C.specTokensAt(testing.allocator, ld.xfm, prompt, n, sampling, depth);
        }

        fn differs(what: []const u8, depth: u32, sampling: SamplingParams, len: usize, want: []const u32, got: []const u32) bool {
            const at = std.mem.indexOfDiff(u32, want, got) orelse return false;
            std.debug.print("cooler contract: seed {?d} over {d} tokens: {s} (pinned depth {d}) differs from token {d}\n", .{ sampling.seed, len, what, depth, at });
            return true;
        }

        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (comptime !@hasDecl(C, "specTokensAt") or !@hasDecl(C, "specIsGreedy")) return error.SkipZigTest;
            const a = testing.allocator;
            // Verify rows another plan computes at each row count give no position one token.
            {
                var cfg = try contract.prepareConfig(C, dir, true);
                defer cfg.deinit(a);
                if (!C.specIsGreedy(&cfg)) return error.SkipZigTest;
            }
            const ld = try heldLoad(C, dir);
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            var long: [128]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            const cases = [_]SamplingParams{
                .{ .temperature = 0.8, .top_k = 20, .seed = 42 },
                .{ .temperature = 1.0, .top_p = 0.95, .top_k = 40, .min_p = 0.05, .seed = 11 },
            };
            var bad: u32 = 0;
            const len = long.len;
            const prompt: []const u32 = &long;
            for (cases, 0..) |sampling, ci| {
                var want = try serial(ld, prompt, 20, sampling);
                defer want.deinit(a);
                var first = try spec(ld, C, prompt, 20, sampling, 0);
                defer first.deinit(a);
                if (differs("the speculative request against the serial one", 0, sampling, len, want.items, first.items)) bad += 1;
                if (ci > 0) continue;
                // Another request between publishes the acceptance the next one plans from.
                {
                    var other = try spec(ld, C, long[0..64], 20, .{ .temperature = 0 }, 0);
                    other.deinit(a);
                    var again = try spec(ld, C, prompt, 20, sampling, 0);
                    defer again.deinit(a);
                    if (differs("the speculative request after another against the first", 0, sampling, len, first.items, again.items)) bad += 1;
                }
                for ([_]u32{ 1, 3, 6 }) |depth| {
                    depth_bounds.active = .{ .min = depth, .max = depth };
                    defer depth_bounds.active = saved;
                    var pinned = try spec(ld, C, prompt, 20, sampling, depth);
                    defer pinned.deinit(a);
                    if (differs("the speculative request against the first", depth, sampling, len, first.items, pinned.items)) bad += 1;
                }
            }
            try testing.expectEqual(@as(u32, 0), bad);
        }
    }.run);
}

test "cooler contract: a greedy request's thought closed by its budget says the serial request's tokens, whether the close lands on a serial tick or a speculative round's exit" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (comptime !@hasDecl(C, "specOptions") or !@hasDecl(C, "specIsGreedy")) return error.SkipZigTest;
            const a = testing.allocator;
            {
                var cfg = try contract.prepareConfig(C, dir, true);
                defer cfg.deinit(a);
                if (!C.specIsGreedy(&cfg)) return error.SkipZigTest;
            }
            const ld = try heldLoad(C, dir);
            const depth_bounds = @import("mtp_depth_bounds.zig");
            const saved = depth_bounds.active;
            defer depth_bounds.active = saved;
            // As wide as a served close (an early-stop line, the closer, a separator), past the verify rows.
            var forced: [24]u32 = undefined;
            for (&forced, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];
            forced[forced.len - 2] = @intCast(ld.config.vocab_size - 1);
            var bad: u32 = 0;
            for ([_]u32{ 3, 10 }) |budget| {
                const n = budget + 28;
                var want = try BoundRun.run(ld, C, ids, n, budget, &forced, .serial);
                defer want.deinit(a);
                try testing.expect(!want.at_exit);
                const modes = [_]BoundRun.Mode{ .drained, .{ .mtp = 1 }, .{ .mtp = 3 }, .{ .mtp = 6 } };
                for (modes) |mode| {
                    if (mode == .mtp) depth_bounds.active = .{ .min = mode.mtp, .max = mode.mtp };
                    defer depth_bounds.active = saved;
                    var got = try BoundRun.run(ld, C, ids, n, budget, &forced, mode);
                    defer got.deinit(a);
                    if (mode == .drained) try testing.expect(got.at_exit);
                    const tokens_at = std.mem.indexOfDiff(u32, want.tokens.items, got.tokens.items);
                    const logits_same = std.mem.eql(u8, std.mem.sliceAsBytes(want.logits), std.mem.sliceAsBytes(got.logits));
                    if (tokens_at == null and logits_same) continue;
                    bad += 1;
                    const depth = if (mode == .mtp) mode.mtp else 0;
                    const flight = if (got.at_exit) "no token in flight" else "a token in flight";
                    const logits = if (logits_same) "equal" else "differ";
                    std.debug.print("cooler contract: budget {d}, {s} depth {d}, closed with {s}: tokens differ from {?d}, logits after the close {s}\n", .{ budget, @tagName(mode), depth, flight, tokens_at, logits });
                }
            }
            try testing.expectEqual(@as(u32, 0), bad);
        }
    }.run);
}

test "cooler contract: commitForcedTokens past verify_max releases final_span_logits_fixed before a concurrent wide prefill finishes" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(Q, dir);
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            sv.sch.queue_cap = 3;
            const scheduler = Served.scheduler;
            const sch = &sv.sch;
            defer sch.deinitCleanupQueueForTest();

            var prompt_a: [40]u32 = undefined;
            var prompt_b: [31]u32 = undefined;
            var forced: [24]u32 = undefined;
            for (&prompt_a, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            for (&prompt_b, 0..) |*t, i| t.* = ids[(i * 7 + 2) % ids.len];
            for (&forced, 0..) |*t, i| t.* = ids[(i * 5 + 3) % ids.len];

            const slot_a = try sch.submit(.{ .model = sv.entry, .prompt_ids = &prompt_a, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 48 });
            defer sch.complete(slot_a);
            _ = sch.pending.orderedRemove(0);
            try scheduler.runPrefill(sch, slot_a);
            try testing.expect(slot_a.error_code == null);
            try sch.decoding.append(a, slot_a);
            var active = [_]*scheduler.Slot{slot_a};
            try scheduler.runDecodeTick(sch, &active);

            // Request A fires a 24-token forced close (> verify_max, <= logits_rows) and leaves `pending.logits` alive.
            const gen_a = slot_a.decodeState() orelse return error.MissingDecodeState;
            const r = try gen_a.commitForcedTokens(a, &forced);
            defer a.free(r.emitted);
            try testing.expect(!r.stopped);
            try testing.expect(gen_a.pending != null);
            const p = ld.xfm.arch_state.qwen4.plans orelse return error.MissingPlans;
            const fs = p.final_span_logits_fixed orelse return error.MissingFinalSpanLogitsFixed;
            try testing.expect(try mlx.engine.sole(fs));

            // While `slot_a`'s pending logits are STILL live, two concurrent 31-token wide prefills finish cleanly
            // (reproducing the req=94 forced close -> req=105 PlanEscape -> req=106 escaped-store panic sequence).
            for (0..2) |_| {
                const slot_w = try sch.submit(.{ .model = sv.entry, .prompt_ids = &prompt_b, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 8 });
                defer sch.complete(slot_w);
                _ = sch.pending.orderedRemove(0);
                try scheduler.runPrefill(sch, slot_w);
                try testing.expect(slot_w.error_code == null);
                try testing.expect(slot_w.hasDecodeState());
            }

            // Request A still consumes its glued pending logits cleanly on its next decode step.
            const tok = try gen_a.next(a);
            try testing.expect(tok != null);
        }
    }.run);
}

test "cooler contract: an exact Cooler speculative request says its greedy tokens, over one row, past the verify edge and a chunk" {
    try eachLayout(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (comptime !@hasDecl(C, "specIsGreedy")) return error.SkipZigTest;
            const a = testing.allocator;
            {
                var cfg = try contract.prepareConfig(C, dir, true);
                defer cfg.deinit(a);
                if (!C.specIsGreedy(&cfg)) return error.SkipZigTest;
            }
            const ld = try heldLoad(C, dir);
            for ([_]usize{ 1, 9, 40 }) |len| {
                const prompt = ids[0..@min(ids.len, len)];
                errdefer std.debug.print("cooler contract: a prompt of {d} tokens\n", .{prompt.len});
                var g = try greedy(ld, prompt, 12);
                defer g.deinit(a);
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var sp = try C.specTokens(a, ld.xfm, prompt, 12);
                defer sp.deinit(a);
                try testing.expectEqualSlices(u32, g.items, sp.items);
            }
        }
    }.run);
}

/// Process-local cache of the shared plain solo baselines `(bufs[0][0..23], bufs[1][0..37])` used by both Qwen4
/// planner tests below so they do not decode the same 208 solo tokens twice while remaining standalone under `-Dtest-filter`.
const PlannerSoloCache = struct {
    var dir_key: ?[]u8 = null;
    var solo0: ?[]u32 = null;
    var solo1: ?[]u32 = null;

    fn get(ld: *Load, dir: []const u8, p0: []const u32, p1: []const u32, max: u32) !struct { s0: []const u32, s1: []const u32 } {
        if (dir_key) |k| if (std.mem.eql(u8, k, dir)) return .{ .s0 = solo0.?, .s1 = solo1.? };
        const a = std.heap.smp_allocator;
        var g0 = try Group.solo(ld, dir, .{ .prompt = p0, .max = max, .mtp = false });
        defer g0.deinit(testing.allocator);
        var g1 = try Group.solo(ld, dir, .{ .prompt = p1, .max = max, .mtp = false });
        defer g1.deinit(testing.allocator);
        dir_key = try a.dupe(u8, dir);
        solo0 = try a.dupe(u32, g0.items);
        solo1 = try a.dupe(u32, g1.items);
        return .{ .s0 = solo0.?, .s1 = solo1.? };
    }
};

test "cooler contract: a plain request, or one near its token budget, beside long speculative rows leaves them the planner's speculation" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var bufs: [3][120]u32 = undefined;
            for (&bufs, 0..) |*b, r| for (b, 0..) |*t, i| {
                t.* = ids[(i * (r + 3) + 5 * r + 1) % ids.len];
            };
            const long_max: u32 = 104;
            const solos = try PlannerSoloCache.get(ld, dir, bufs[0][0..23], bufs[1][0..37], long_max);
            var solo2 = try Group.solo(ld, dir, .{ .prompt = bufs[2][0..51], .max = long_max, .mtp = false });
            defer solo2.deinit(testing.allocator);
            // A speculative third row is the control: the long rows speculate beside it. A plain third row cannot
            // speculate, and a short-budget one is always under the 96 tokens a calibration round needs.
            const thirds = [_]Group.Req{
                .{ .prompt = bufs[2][0..51], .max = long_max },
                .{ .prompt = bufs[2][0..51], .max = long_max, .mtp = false },
            };
            for (thirds, 0..) |third, ti| {
                var sv: Served = undefined;
                try sv.init(ld, dir);
                defer sv.deinit();
                const set = [_]Group.Req{ .{ .prompt = bufs[0][0..23], .max = long_max }, .{ .prompt = bufs[1][0..37], .max = long_max }, third };
                var got = try Group.run(&sv, &set);
                defer got.deinit();
                errdefer std.debug.print("cooler contract: third row {s}: planner plain/prime/spec {any}\n", .{ if (ti == 0) "speculative" else "plain", got.planner[0..3] });
                try testing.expect(got.planner[0][2] > 0);
                try testing.expect(got.planner[1][2] > 0);
                try expectCachedSoloSlices(solos.s0, solos.s1, &got);
                if (got.failed[2]) |e| {
                    std.debug.print("cooler contract: row 2 failed ({s})\n", .{e});
                    return error.RequestFailed;
                }
                if (std.mem.indexOfDiff(u32, solo2.items, got.published[2].items)) |at| {
                    std.debug.print("cooler contract: row 2 differs from its solo tokens at {d}\n", .{at});
                    return error.RowDiffersFromSolo;
                }
            }
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            var shorts: [5]Group.Req = undefined;
            shorts[0] = .{ .prompt = bufs[0][0..23], .max = long_max };
            shorts[1] = .{ .prompt = bufs[1][0..37], .max = long_max };
            for (shorts[2..], 0..) |*r, k| r.* = .{ .prompt = bufs[2][k .. 40 + k], .max = 40, .at_tick = @intCast(k * 35) };
            var got = try Group.run(&sv, &shorts);
            defer got.deinit();
            errdefer std.debug.print("cooler contract: short-budget rows beside: planner plain/prime/spec {any}\n", .{got.planner[0..2]});
            try testing.expect(got.planner[0][2] > 0);
            try testing.expect(got.planner[1][2] > 0);
            try expectCachedSoloSlices(solos.s0, solos.s1, &got);
        }
    }.run);
}

test "cooler contract: a request that cannot join the planner's tick leaves the rows that can their speculation" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var bufs: [3][700]u32 = undefined;
            for (&bufs, 0..) |*b, r| for (b, 0..) |*t, i| {
                t.* = ids[(i * (r + 3) + 5 * r + 1) % ids.len];
            };
            const long_max: u32 = 104;
            const solos = try PlannerSoloCache.get(ld, dir, bufs[0][0..23], bufs[1][0..37], long_max);
            // Each third row has a reason of its own to decode outside the planner: a penalty its plain tick does not
            // sample, a position table it does not read, a context so much longer than
            // its neighbours' that padding them to it wastes the verify.
            const thirds = [_]struct { name: []const u8, req: Group.Req }{
                .{ .name = "penalty", .req = .{ .prompt = bufs[2][0..51], .max = 16, .sampling = .{ .temperature = 0, .presence_penalty = 0.5 } } },
                .{ .name = "mrope", .req = .{ .prompt = bufs[2][0..51], .max = 16, .mrope = true } },
                .{ .name = "pad waste", .req = .{ .prompt = bufs[2][0..650], .max = 16 } },
            };
            var bad: u32 = 0;
            for (thirds) |third| {
                var sv: Served = undefined;
                try sv.init(ld, dir);
                defer sv.deinit();
                const set = [_]Group.Req{ .{ .prompt = bufs[0][0..23], .max = long_max }, .{ .prompt = bufs[1][0..37], .max = long_max }, third.req };
                var got = try Group.run(&sv, &set);
                defer got.deinit();
                // Every row says its solo tokens: the two that group, and the third that decodes in the regular path.
                if (got.planner[0][2] == 0 or got.planner[1][2] == 0) {
                    std.debug.print("cooler contract: a {s} row beside: planner plain/prime/spec {any}\n", .{ third.name, got.planner[0..3] });
                    bad += 1;
                }
                expectCachedSoloSlices(solos.s0, solos.s1, &got) catch |e| {
                    std.debug.print("cooler contract: a {s} row beside: {s}\n", .{ third.name, @errorName(e) });
                    bad += 1;
                };
                const tgot = Group.Out{ .published = .{ got.published[2], .empty, .empty, .empty, .empty, .empty, .empty, .empty }, .failed = .{ got.failed[2], null, null, null, null, null, null, null } };
                Group.expectSolo(ld, dir, set[2..3], &tgot) catch |e| {
                    std.debug.print("cooler contract: a {s} row beside: {s}\n", .{ third.name, @errorName(e) });
                    bad += 1;
                };
            }
            try testing.expectEqual(@as(u32, 0), bad);
        }
    }.run);
}

test "cooler contract: a served request on a load that holds its drafter drafts, greedy and seeded" {
    try eachDraftingArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(C, dir);
            // A load with no drafter has nothing to draft with.
            const head = @import("generate.zig").MtpHeadRef.fromModel(ld.xfm, true, null) orelse return error.SkipZigTest;
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            for ([_]SamplingParams{ .{ .temperature = 0 }, .{ .temperature = 0.8, .top_k = 20, .seed = 42 } }) |sp| {
                var drafted: u64 = 0;
                var got = try contract.servedDrafts(&sv, ids[0..@min(ids.len, 30)], 16, sp, head, &drafted);
                defer got.deinit(a);
                errdefer std.debug.print("cooler contract: a served request at temperature {d} drafted nothing over {d} tokens\n", .{ sp.temperature, got.items.len });
                try testing.expect(drafted > 0);
            }
        }
    }.run);
}

test "cooler contract: the decode meter's prefill, whose chunks nobody reads, runs on Sushi Cooler as a served prefill does" {
    try onTheCut(struct {
        fn run(comptime C: type, dir: []const u8, _: []const u32) !void {
            const ld = try heldLoad(C, dir);
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            const tokens: usize = 4096;
            try ld.xfm.resetCache();
            ld.xfm.bindOwnRows(tokens + 1);
            var ctx = ld.xfm.defaultCtx();
            mlx.engine.close();
            const in0 = Sheet.now().in_use;
            mlx.engine.resetPoolPeak(.process);
            try testing.expectEqual(tokens, try @import("model_load/warmup.zig").meterPrefill(testing.allocator, ld.xfm, &ctx, tokens));
            mlx.engine.close();
            // A served chunk reads out no logits and runs inside the planned arena: the pool holds only resting buffers.
            const cap = @import("arch/handle.zig").restCap(&ld.config);
            const committed = Sheet.now().in_use -| in0;
            const scratch = mlx.engine.poolHeldPeak(.process) -| in0 -| committed;
            if (scratch > cap) std.debug.print("cooler contract: the decode meter's {d}-token prefill held {d} KB of scratch over its {d} KB resting cap\n", .{ tokens, scratch >> 10, cap >> 10 });
            try testing.expect(scratch <= cap);
        }
    }.run);
}

test "cooler contract: on real text, joined decode rows say their solo rows' tokens for a long chunked prompt beside a short one (cut)" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "prompt")) return error.SkipZigTest;
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    errdefer {
        var msg: [512]u8 = undefined;
        std.debug.print("cooler contract: fixture {s}: {s}\n", .{ dir, mlx.takeError(&msg) orelse "no MLX or engine error latched" });
    }
    const a = testing.allocator;
    const ids = try realTextIds(a, dir, 4200);
    defer a.free(ids);
    const ld = try heldLoad(Q, dir);
    // A long chunked row past the two-pass context beside a short one; three short rows are the tiny's.
    const sets = [_][]const usize{&.{ 4097, 17 }};
    for (sets) |lens| {
        var prompts: [8][]const u32 = undefined;
        for (lens, 0..) |l, i| prompts[i] = ids[i * 7 .. i * 7 + l];
        const got = blk: {
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            break :blk try Q.greedyRows(ld.a, ld.xfm, prompts[0..lens.len], 16);
        };
        defer {
            for (got) |*g| g.deinit(ld.a);
            ld.a.free(got);
        }
        for (prompts[0..lens.len], got) |p, row| {
            const one = blk: {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                break :blk try Q.greedyRows(ld.a, ld.xfm, &.{p}, 16);
            };
            defer {
                for (one) |*g| g.deinit(ld.a);
                ld.a.free(one);
            }
            errdefer std.debug.print("cooler contract: rows {any}: the row of {d} tokens differs from its solo run at {?d}\n", .{ lens, p.len, std.mem.indexOfDiff(u32, one[0].items, row.items) });
            try testing.expectEqualSlices(u32, one[0].items, row.items);
        }
    }
}

test "cooler contract: on real text, greedy speculative at depths 1, 3 and 6 says greedy's tokens, short and past the two-pass context (cut)" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "prompt")) return error.SkipZigTest;
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    errdefer {
        var msg: [512]u8 = undefined;
        std.debug.print("cooler contract: fixture {s}: {s}\n", .{ dir, mlx.takeError(&msg) orelse "no MLX or engine error latched" });
    }
    const a = testing.allocator;
    const ids = try realTextIds(a, dir, 4097);
    defer a.free(ids);
    const ld = try heldLoad(Q, dir);
    // Below and past the 2048 context where verify takes the two-pass kernel, the second a chunked prefill; the short
    // prompt arms are the tiny's.
    for ([_]usize{ 17, 4097 }) |len| {
        var greedy_said = try greedyOn(ld, ids[0..len], 8);
        defer greedy_said.deinit(a);
        const depths: []const u32 = if (len == 17) &.{ 1, 6 } else &.{ 1, 3, 6 };
        // The shallowest and deepest round and one between: each depth re-prefills the prompt.
        for (depths) |depth| {
            var spec = blk: {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                break :blk try Q.specTokensAt(a, ld.xfm, ids[0..len], 8, .{ .temperature = 0.0 }, depth);
            };
            defer spec.deinit(a);
            errdefer std.debug.print("cooler contract: real text of {d} tokens at depth {d}: speculative differs from greedy at {?d}\n", .{ len, depth, std.mem.indexOfDiff(u32, greedy_said.items, spec.items) });
            try testing.expectEqualSlices(u32, greedy_said.items, spec.items);
        }
    }
}

test "cooler contract: a cold prompt admitted at its 512-row bill holds no more than that bill through its prefill, under the served width hook" {
    const Q = ContractOf("qwen4");
    if (comptime !@hasDecl(Q, "prompt")) return error.SkipZigTest;
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("QWEN4_TEST_MODEL") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const bills_policy = @import("billing/policy.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try heldLoad(Q, dir);
    // Long enough that the request's reservation outgrows the cache's floor.
    const len: usize = @intCast(@import("kv_cache.zig").KVCache.RESERVE_MIN_TOKENS + 1);
    const n: u32 = 16;
    const long = try a.alloc(u32, len);
    defer a.free(long);
    for (long, 0..) |*t, i| t.* = ids[i % ids.len];
    const c = &ld.config;
    const bits = bills_policy.defaultKvBits(c);
    // Admission at the edge: the memory it reads is the 512-row bill, and the width it picks there.
    const bill = bills_mlx.prefillNeededAtChunk(c, len, n, bits, 512, .{});
    const picked = bills_mlx.chooseRequestPrefillChunk(c, len, n, bits, bill, 0, .{});
    const turn = arch_handle.turnFor(ld.h, c);
    defer turn.end();
    defer arch_sched.endRequest(c);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    mlx.engine.close();
    mlx.engine.trim();
    const held0 = mlx.engine.poolTotal();
    var box: AdmittedBox = .{ .cfg = c, .bits = bits, .avail = bill, .in0 = mlx.engine.poolTotal() - mlx.engine.poolFree() };
    mlx.engine.resetPoolPeak(.process);
    var gen = try prefill_job.initPricingWidth(io, a, ld.xfm, &tok, long, n, .{ .temperature = 0.0 }, &.{}, .{
        .pinned_prefill_chunk = picked,
        .adaptive_chunk_width = true,
    }, .{ .ctx = &box, .call = AdmittedBox.call, .confirm = AdmittedBox.confirm });
    defer gen.deinit(a);
    _ = try gen.next(a);
    mlx.engine.close();
    const held = mlx.engine.poolHeldPeak(.process) -| held0;
    errdefer std.debug.print("a cold {d}-token prompt admitted at its {d} MB bill (width {d}), the hook's widths {any}, {d} widens confirmed: {d} MB held at the peak\n", .{ len, bill >> 20, picked, box.widths[0..@min(box.n, box.widths.len)], box.widened, held >> 20 });
    try testing.expect(held <= bill);
}

test "cooler contract: requests that arrive while a long one prefills are admitted between its chunks and answer first, each frees its slot as it ends, and all say their solo tokens" {
    try contract.eachResidency(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(C, dir);
            const scheduler = Served.scheduler;
            // Room for all three, one tick of the streams decoding per prefill unit, and a long prompt of eight of the
            // load's chunks beside two short ones of a chunk. Every chunk keeps the load's width: where a load's bytes
            // follow the chunk width (the BF16 Qwen tiny), a request capped beside a stream says other tokens than alone.
            const was = .{ ld.config.max_concurrent, scheduler.prefill_decode_share, ld.config.interleave_prefill_chunk };
            ld.config.max_concurrent = 4;
            scheduler.prefill_decode_share = 0;
            ld.config.interleave_prefill_chunk = 0;
            defer {
                ld.config.max_concurrent = was[0];
                scheduler.prefill_decode_share = was[1];
                ld.config.interleave_prefill_chunk = was[2];
            }
            const width = @import("prefill_plan.zig").prefillWidth(&ld.xfm.config, 0, ld.config.pinned_prefill_chunk);
            const long = try a.alloc(u32, 8 * width + 97);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            var short: [120]u32 = undefined;
            for (&short, 0..) |*t, i| t.* = ids[(i * 3 + 1) % ids.len];
            var third: [90]u32 = undefined;
            for (&third, 0..) |*t, i| t.* = ids[(i * 5 + 2) % ids.len];
            const prompts = [_][]const u32{ long, &short, &third };
            const replies = [_]u32{ 8, 5, 3 };
            // Each request alone on the scheduler, its prefill run whole: what it says whoever shares the loop with it.
            var alone: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty };
            defer for (&alone) |*l| l.deinit(a);
            for (&alone, prompts, replies) |*l, prompt, n| {
                var solo: Served = undefined;
                try solo.init(ld, dir);
                defer solo.deinit();
                var restored: u32 = 0;
                l.* = try solo.request(prompt, n, &restored);
            }
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const sch = &sv.sch;
            sch.queue_cap = 4;
            var loop: scheduler.LoopState = .{};
            defer loop.active.deinit(sch.allocator);
            var slots: [3]?*scheduler.Slot = .{ null, null, null };
            defer {
                scheduler.endPrefilling(sch);
                for (slots) |s| if (s) |x| sch.complete(x);
                sch.drainCleanupQueue();
            }
            const first = try sch.submit(.{ .model = sv.entry, .prompt_ids = long, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = replies[0] });
            slots[0] = first;
            var passes: usize = 0;
            errdefer std.debug.print("cooler contract: after {d} passes the long request has {d} of {d} rows in ({s}prefilling, {s}), the second is {s}; {d} prefilling, {d} decoding\n", .{
                passes,                                                 slots[0].?.prefill_computed, long.len,
                if (slots[0].?.prefillDriver() != null) "" else "not ", @tagName(slots[0].?.state),  if (slots[1]) |x| @tagName(x.state) else "not submitted",
                sch.prefilling.items.len,                               sch.decoding.items.len,
            });
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            // Its first unit restores, admits and forwards a chunk at the load's own width, and moves the loop's epoch.
            const epoch = sch.work_epoch;
            try testing.expect(scheduler.loopUnit(sch, &loop));
            try testing.expect(sch.work_epoch != epoch);
            try testing.expect(first.prefillDriver() != null);
            try testing.expectEqual(@as(u32, @intCast(width)), first.prefill_computed);

            const second = try sch.submit(.{ .model = sv.entry, .prompt_ids = &short, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = replies[1] });
            slots[1] = second;
            if (@import("slot_admission.zig").slotExclusiveDecode(first)) {
                // A load that serves one request at a time holds the second while the first still prefills.
                try testing.expectEqual(@as(usize, 0), scheduler.admitPending(sch));
                try testing.expect(scheduler.loopUnit(sch, &loop));
                try testing.expectEqual(@as(usize, 0), scheduler.admitPending(sch));
                return;
            }
            // Admitted between two chunks of the long prefill, not after it; the one after it waits only until the
            // second has started, since a request takes its memory in its first unit.
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            try testing.expectEqual(@as(usize, 2), sch.prefilling.items.len);
            const last = try sch.submit(.{ .model = sv.entry, .prompt_ids = &third, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = replies[2] });
            slots[2] = last;
            try testing.expectEqual(@as(usize, 0), scheduler.admitPending(sch));
            // A request not started yet runs next: the short one decodes while the long one still prefills.
            try testing.expect(scheduler.loopUnit(sch, &loop));
            try testing.expect(second.state == .decoding and first.prefillDriver() != null);
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            // The streams tick between the long prefill's chunks; a pass that only ticks leaves the epoch where it
            // was; and the pass in which a stream ends takes it out of `decoding`.
            const rows_then = first.prefill_computed;
            while ((second.joinsTick() or last.joinsTick() or last.prefillDriver() != null or last.state == .pending_prefill) and passes < 4096) : (passes += 1) {
                const before = .{ sch.work_epoch, second.completion_tokens + last.completion_tokens, second.joinsTick(), last.joinsTick() };
                _ = scheduler.loopUnit(sch, &loop);
                const ticked = second.completion_tokens + last.completion_tokens != before[1];
                if (ticked and second.joinsTick() == before[2] and last.joinsTick() == before[3]) try testing.expectEqual(before[0], sch.work_epoch);
                for ([_]*scheduler.Slot{ second, last }) |s| if (s.state == .finished) {
                    for (sch.decoding.items) |d| try testing.expect(d != s);
                };
            }
            try testing.expect(!second.joinsTick() and second.error_code == null and !last.joinsTick() and last.error_code == null);
            try testing.expectEqual(@as(usize, 0), sch.decoding.items.len);
            try testing.expect(first.prefillDriver() != null and first.prefill_computed > rows_then and first.prefill_computed < long.len);
            while (first.error_code == null and (first.prefillDriver() != null or first.joinsTick()) and passes < 8192) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
            try testing.expect(first.error_code == null and !first.joinsTick());
            for (slots, alone) |slot, want| try testing.expectEqualSlices(u32, want.items, slot.?.legacy_gen.?.generated_ids.items);
        }
    }.run);
}

fn expectModelsUnbound(xfm: anytype) !void {
    const registry = @import("arch/registry.zig");
    inline for (std.enums.values(registry.Tag)) |t| {
        const st = @field(xfm.arch_state, @tagName(t));
        const T = @TypeOf(st);
        if (comptime @typeInfo(T) == .@"struct" and @hasField(T, "model")) {
            if (st.model) |m| if (comptime @hasField(@TypeOf(m.*), "bound")) {
                try testing.expect(m.bound == null);
            };
        }
    }
}

test "cooler contract: a turn restored from the SSD tier beside a decoding request says what it says restored alone; where the restore reads in units the request decodes between them, the byte budget leaves its entry, and a turn cancelled between two leaves the tier as it was" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(C, dir);
            const scheduler = Served.scheduler;
            const was = .{ ld.config.max_concurrent, scheduler.prefill_decode_share };
            ld.config.max_concurrent = 4;
            scheduler.prefill_decode_share = 0;
            defer {
                ld.config.max_concurrent = was[0];
                scheduler.prefill_decode_share = was[1];
            }
            var first: [1500]u32 = undefined;
            for (&first, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            var other: [300]u32 = undefined;
            for (&other, 0..) |*t, i| t.* = ids[(i * 3 + 401) % ids.len];
            var next: std.ArrayList(u32) = .empty;
            defer next.deinit(a);
            // Alone: the conversation's first turn, its state sent to the tier, its next turn restored there, and
            // that turn once more.
            var reply: std.ArrayList(u32) = .empty;
            defer reply.deinit(a);
            var want: [2]std.ArrayList(u32) = .{ .empty, .empty };
            defer for (&want) |*w| w.deinit(a);
            var want_cold: std.ArrayList(u32) = .empty;
            defer want_cold.deinit(a);
            // What each of the two takes from the tier or from a point the tier holds in RAM.
            var reused: [2]u32 = .{ 0, 0 };
            {
                var solo: Served = undefined;
                try solo.init(ld, dir);
                defer solo.deinit();
                var f: u32 = 0;
                reply = try solo.request(&first, 8, &f);
                try next.appendSlice(a, &first);
                try next.appendSlice(a, reply.items);
                try next.appendSlice(a, other[0..40]);
                for (&want, &reused) |*w, *r| {
                    solo.releaseParked();
                    w.* = try solo.request(next.items, 12, &f);
                    r.* = solo.reused;
                    try testing.expect(r.* > 0);
                }
                if (solo.entry.prefix_cache.?.disk.?.points_hold_state) {
                    solo.releaseParked();
                    solo.entry.prefix_cache.?.clearDisk();
                    want_cold = try solo.request(next.items, 12, &f);
                    try testing.expectEqual(@as(u32, 0), solo.reused);
                }
            }

            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const sch = &sv.sch;
            sch.queue_cap = 4;
            // A unit of a few blocks: the tiny point takes several.
            sch.restore_unit_bytes = 8 << 10;
            const hc = &sv.entry.prefix_cache.?;
            {
                var f: u32 = 0;
                var again = try sv.request(&first, 8, &f);
                defer again.deinit(a);
                try testing.expectEqualSlices(u32, reply.items, again.items);
            }
            var loop: scheduler.LoopState = .{};
            defer loop.active.deinit(sch.allocator);
            var slots: [6]?*scheduler.Slot = @splat(null);
            defer {
                scheduler.endPrefilling(sch);
                for (slots) |s| if (s) |x| sch.complete(x);
                sch.drainCleanupQueue();
            }
            var passes: usize = 0;
            var units: usize = 0;
            var between: usize = 0;
            errdefer std.debug.print("cooler contract: after {d} passes, {d} with the restore pending and {d} of them a tick of the other request\n", .{ passes, units, between });
            for (0..3) |arm| {
                const stepped = hc.disk.?.points_hold_state;
                if (arm == 2 and !stepped) break;
                passes = 0;
                sv.releaseParked();
                if (arm == 2) @import("kv_disk_fs.zig").testClearVerified(&hc.disk.?.fs);
                const beside = try sch.submit(.{ .model = sv.entry, .prompt_ids = &other, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 200 });
                slots[2 * arm] = beside;
                try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
                while (beside.state != .decoding and beside.error_code == null and passes < 64) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
                try testing.expect(beside.state == .decoding);
                const turn = try sch.submit(.{ .model = sv.entry, .prompt_ids = next.items, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 12 });
                slots[2 * arm + 1] = turn;
                if (scheduler.admitPending(sch) == 0) {
                    @import("test_note.zig").notePartSkipped("a load that serves one request at a time: no request decodes beside a restore");
                    return;
                }
                units = 0;
                between = 0;
                var cancelled = false;
                var rotted = false;
                var rot_id: ?u64 = null;
                while ((turn.prefillDriver() != null or turn.state == .pending_prefill) and turn.error_code == null and passes < 8192) : (passes += 1) {
                    const pending = hc.pending_restore != null;
                    const said = beside.completion_tokens;
                    // The byte budget falls under what the tier holds while the restore reads: its entry stays.
                    if (arm < 2 and pending and units == 0) {
                        const d = &hc.disk.?;
                        const cap = d.max_bytes;
                        d.max_bytes = 1;
                        d.enforceBudget();
                        d.max_bytes = cap;
                    }
                    // The second arm's client leaves once its restore is planned.
                    if (arm == 1 and pending and !cancelled) {
                        turn.cancelled.store(true, .release);
                        cancelled = true;
                    }
                    // The third arm rots a tensor block mid-restore: stepRestore fails, poisons the entry, and falls back cold.
                    if (arm == 2 and pending and !rotted) {
                        const d = &hc.disk.?;
                        const key = d.restoring.?;
                        rot_id = key.id;
                        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
                        const rpath = try std.fmt.bufPrint(&pbuf, "{s}/e{d}/s{d:0>7}.safetensors", .{ d.root, key.id, key.pos });
                        try @import("kv_disk_fs.zig").testFlipLastTensorByte(&d.fs, rpath);
                        rotted = true;
                    }
                    const asks = @import("tensor/core.zig").stats().asks;
                    _ = scheduler.loopUnit(sch, &loop);
                    if (!pending) continue;
                    // The unit that ends a left restore frees the state it readied and reserves nothing in its place.
                    if (arm == 1 and hc.pending_restore == null) try testing.expectEqual(asks, @import("tensor/core.zig").stats().asks);
                    units += 1;
                    if (beside.completion_tokens > said) between += 1;
                }
                // The tier's state points are read in place, in units; any other restore is one unit.
                try testing.expectEqual(stepped, units > 0);
                try testing.expect(hc.pending_restore == null);
                try testing.expect(hc.disk.?.restoring == null);
                try expectModelsUnbound(ld.xfm);
                const left = arm == 1 and stepped;
                if (left) {
                    try testing.expect(turn.state == .finished and turn.legacy_gen == null);
                } else if (arm == 2) {
                    try testing.expect(rotted);
                    try testing.expect(hc.disk.?.entryPoisoned(rot_id.?));
                    while (turn.error_code == null and turn.joinsTick() and passes < 8192) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
                    try testing.expect(turn.error_code == null and !turn.joinsTick());
                    try testing.expectEqual(@as(u32, 0), turn.cached_tokens);
                    try testing.expectEqualSlices(u32, want_cold.items, turn.legacy_gen.?.generated_ids.items);
                } else {
                    if (stepped) try testing.expect(between >= 2);
                    while (turn.error_code == null and turn.joinsTick() and passes < 8192) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
                    try testing.expect(turn.error_code == null and !turn.joinsTick());
                    try testing.expectEqual(reused[arm], turn.cached_tokens);
                    try testing.expectEqualSlices(u32, want[arm].items, turn.legacy_gen.?.generated_ids.items);
                }
                beside.cancelled.store(true, .release);
                while (sch.decoding.items.len > 0 and passes < 8192) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
                for (slots[2 * arm ..][0..2]) |*s| {
                    sch.complete(s.*.?);
                    s.* = null;
                }
                sch.drainCleanupQueue();
                hc.flushPendingDisk(arch_handle.trunk(sv.entry.handle.?).s);
                hc.disk.?.drainWriter();
                if (arm == 2) {
                    try testing.expect(hc.pending_restore == null);
                    try testing.expect(hc.disk.?.restoring == null);
                    try expectModelsUnbound(ld.xfm);
                }
                if (!left) continue;
                // The turn again: the tier and the model are as the restore that was left found them.
                sv.releaseParked();
                var f: u32 = 0;
                var got = try sv.request(next.items, 12, &f);
                defer got.deinit(a);
                try testing.expectEqual(reused[1], sv.reused);
                try testing.expectEqualSlices(u32, want[1].items, got.items);
            }
        }
    }.run);
}

test "cooler contract: a prefill chunk runs the load's interleave width beside a decoding request and its own width with none" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(Q, dir);
            const scheduler = Served.scheduler;
            const was = .{ ld.config.max_concurrent, scheduler.prefill_decode_share };
            ld.config.max_concurrent = 4;
            scheduler.prefill_decode_share = 0;
            defer {
                ld.config.max_concurrent = was[0];
                scheduler.prefill_decode_share = was[1];
            }
            const width = @import("prefill_plan.zig").prefillWidth(&ld.xfm.config, 0, ld.config.pinned_prefill_chunk);
            // Fixed with the load's chunk, from the arch's fact, and narrower than this load's chunk.
            const beside = ld.config.interleave_prefill_chunk;
            try testing.expectEqual(@import("sched_policy.zig").interleaveChunkAt(@import("arch/config.zig").interleaveChunk(&ld.config), true, @intCast(width)), beside);
            try testing.expect(beside != 0 and beside < width);
            const long = try a.alloc(u32, 6 * width + 97);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const sch = &sv.sch;
            sch.queue_cap = 4;
            var loop: scheduler.LoopState = .{};
            defer loop.active.deinit(sch.allocator);
            var slots: [4]?*scheduler.Slot = .{ null, null, null, null };
            defer {
                scheduler.endPrefilling(sch);
                for (slots) |s| if (s) |x| sch.complete(x);
                sch.drainCleanupQueue();
            }
            const first = try sch.submit(.{ .model = sv.entry, .prompt_ids = long, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 2 });
            slots[0] = first;
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            // Nothing decodes: its own width.
            try testing.expect(scheduler.loopUnit(sch, &loop));
            try testing.expectEqual(@as(u32, @intCast(width)), first.prefill_computed);
            const second = try sch.submit(.{ .model = sv.entry, .prompt_ids = long[0..60], .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 3 });
            slots[1] = second;
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            try testing.expect(scheduler.loopUnit(sch, &loop));
            try testing.expect(second.state == .decoding);
            // A stream decodes: the long prefill's next chunk is the interleave width.
            var rows = first.prefill_computed;
            var passes: usize = 0;
            while (first.prefill_computed == rows and passes < 16) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
            try testing.expect(second.joinsTick());
            try testing.expectEqual(@as(u32, @intCast(beside)), first.prefill_computed - rows);
            // The stream ends: back to its own width, once a chunk has ended on a restore point's row again.
            while (second.joinsTick() and passes < 64) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
            var widest: u32 = 0;
            while (first.prefillDriver() != null and passes < 96) : (passes += 1) {
                rows = first.prefill_computed;
                _ = scheduler.loopUnit(sch, &loop);
                widest = @max(widest, first.prefill_computed - rows);
            }
            try testing.expectEqual(@as(u32, @intCast(width)), widest);
            while (first.joinsTick() and passes < 128) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);

            // A client that leaves its prefill is not kept waiting for the streams' ticks: with a tick owed after
            // its last chunk, the next pass ends it and no stream moves.
            const stream = try sch.submit(.{ .model = sv.entry, .prompt_ids = long[0..60], .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 64 });
            slots[2] = stream;
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            try testing.expect(scheduler.loopUnit(sch, &loop));
            // Another prompt from its first token on: nothing of it is restored.
            const other = try a.alloc(u32, 3 * width + 97);
            defer a.free(other);
            for (other, 0..) |*t, i| t.* = ids[(i * 11 + 3) % ids.len];
            const leaver = try sch.submit(.{ .model = sv.entry, .prompt_ids = other, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 2 });
            slots[3] = leaver;
            try testing.expectEqual(@as(usize, 1), scheduler.admitPending(sch));
            while (leaver.prefill_computed == 0 and passes < 160) : (passes += 1) _ = scheduler.loopUnit(sch, &loop);
            try testing.expect(leaver.prefillDriver() != null and stream.joinsTick() and loop.share.owed(0));
            const said = stream.completion_tokens;
            leaver.cancelled.store(true, .release);
            try testing.expect(scheduler.loopUnit(sch, &loop));
            try testing.expect(leaver.prefillDriver() == null and !leaver.joinsTick());
            try testing.expectEqual(said, stream.completion_tokens);
        }
    }.run);
}

test "cooler contract: a prefill unit that fails leaves the request before its first unit, its job freed" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const ld = try heldLoad(Q, dir);
            const scheduler = Served.scheduler;
            const width = @import("prefill_plan.zig").prefillWidth(&ld.xfm.config, 0, ld.config.pinned_prefill_chunk);
            const long = try a.alloc(u32, 3 * width + 97);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[(i * 7 + i / ids.len) % ids.len];
            var sv: Served = undefined;
            try sv.init(ld, dir);
            defer sv.deinit();
            const sch = &sv.sch;
            const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = long, .sampling = .{ .temperature = 0.0 }, .eos_token_ids = &.{}, .max_tokens = 4 });
            defer {
                scheduler.closePrefill(slot);
                sch.complete(slot);
                sch.drainCleanupQueue();
            }
            _ = sch.pending.orderedRemove(0);
            try testing.expectEqual(scheduler.PrefillStep.more, try scheduler.prefillUnit(sch, slot));
            try testing.expect(slot.prefillDriver().?.job != null and slot.prefillDriver().?.phase == .chunks);
            // The client leaves between two chunks: the next unit fails, and nothing of the job is left for a retry
            // to resume over a cache it no longer matches.
            slot.cancelled.store(true, .release);
            try expectError(error.Cancelled, scheduler.prefillUnit(sch, slot));
            try testing.expect(slot.prefillDriver().?.job == null and slot.prefillDriver().?.phase == .restore);
            try testing.expectEqual(@as(u32, 0), slot.prefillDriver().?.hot_matched);
        }
    }.run);
}

test "cooler contract: a prefill its caller steps forwards one chunk a step, and its Generator says the tokens a whole prefill's does" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(C, dir);
            const a = testing.allocator;
            const prefill_plan = @import("prefill_plan.zig");
            const options: Generator.InitOptions = .{ .pinned_prefill_chunk = 512 };
            // Two full chunks plus a remainder past TAIL_MERGE_MAX, so no tail merge can collapse the third chunk
            // even on loads without a fixed static_prefill_chunk.
            const width = prefill_plan.prefillWidth(&ld.xfm.config, 0, options.pinned_prefill_chunk);
            const long = try a.alloc(u32, 2 * width + prefill_plan.TAIL_MERGE_MAX + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];
            var whole = try contract.serialWith(ld, long, 6, .{ .temperature = 0.0 }, options);
            defer whole.deinit(a);

            // Multi-chunk stepped prefill: one chunk per step, idempotent .done, matching a whole prefill.
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, options);
                defer job.deinit();
                var more: usize = 0;
                var at: usize = 0;
                errdefer std.debug.print("cooler contract: a {d}-token prefill at {d}-row chunks stood at {d} of {d} after {d} steps\n", .{ long.len, job.prefill_chunk, job.pos, job.loop_end, more });
                while (try job.step(0) == .more) : (more += 1) {
                    try testing.expect(job.pos > at and job.pos - at <= job.prefill_chunk and job.pos < job.loop_end);
                    at = job.pos;
                }
                try testing.expectEqual(job.loop_end, job.pos);
                try testing.expect(more >= 2);
                try testing.expectEqual(prefill_job.PrefillJob.Step.done, try job.step(0));
                var gen = try job.finish();
                defer gen.deinit(a);
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                while (try gen.next(a)) |t| try got.append(a, t);
                try testing.expectEqualSlices(u32, whole.items, got.items);
            }

            // Mid-prefill abort: abandon after one chunk with SSM checkpoints active, verify idempotent deinit()
            // without calling finish(), then confirm a follow-up request still matches `whole`.
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var req = try arch_sched.initRequest(a, &ld.config);
                defer if (req) |*r| r.deinit();
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var ctx = ld.xfm.defaultCtx();
                ctx.arch_ctx = @import("arch/handle.zig").ctxForSlot(if (req) |*r| r else null);
                var abort_opts = options;
                abort_opts.ctx = ctx;
                abort_opts.ssm_checkpoint_stride = @intCast(width);
                // A prefill checkpoints at the load's hold grid, which a named chunk max sets: here the chunk, so the
                // first step leaves a point.
                const max_was = ld.xfm.config.overrides.prefill_chunk_max;
                defer ld.xfm.config.overrides.prefill_chunk_max = max_was;
                ld.xfm.config.overrides.prefill_chunk_max = @intCast(width);
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, abort_opts);
                defer job.deinit();
                try testing.expectEqual(prefill_job.PrefillJob.Step.more, try job.step(0));
                try testing.expect(job.ssm_checkpoints.items.len > 0);
                job.deinit();
                job.deinit();
                try ld.xfm.resetCache();
            }
            {
                var after = try contract.serialWith(ld, long, 6, .{ .temperature = 0.0 }, options);
                defer after.deinit(a);
                try testing.expectEqualSlices(u32, whole.items, after.items);
            }

            // One-token prompt path: first step() is .done, repeating step() stays .done without re-running
            // closePrefix(), and finish() matches a whole prefill.
            {
                var whole_one = try contract.serialWith(ld, long[0..1], 6, .{ .temperature = 0.0 }, options);
                defer whole_one.deinit(a);

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long[0..1], 6, .{ .temperature = 0.0 }, &.{}, options);
                defer job.deinit();
                try testing.expectEqual(prefill_job.PrefillJob.Step.done, try job.step(0));
                try testing.expectEqual(prefill_job.PrefillJob.Step.done, try job.step(0));
                var gen = try job.finish();
                defer gen.deinit(a);
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                while (try gen.next(a)) |t| try got.append(a, t);
                try testing.expectEqualSlices(u32, whole_one.items, got.items);
            }
        }
    }.run);
}

test "cooler contract: a prefill whose first token reads no tail logits (a grammar constraint, a forced call token) returns with its passes run, so the prefill unit's clock holds its last span" {
    try servedOn("hy4flash", &.{"HY4_STQ_TINY"}, struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(C, dir);
            const a = testing.allocator;
            const prefill_plan = @import("prefill_plan.zig");
            const decode_constraints = @import("text/decode_constraints.zig");
            // The scheduler's exits: no first decode forward is queued behind the tail.
            const options: Generator.InitOptions = .{ .pinned_prefill_chunk = 512, .skip_lazy_preforward = true };
            const width = prefill_plan.prefillWidth(&ld.xfm.config, 0, options.pinned_prefill_chunk);
            const long = try a.alloc(u32, width + prefill_plan.TAIL_MERGE_MAX + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];
            // `finish` hands the constraint on without reading it.
            var con: decode_constraints.Constraint = undefined;
            var cf: decode_constraints.CallForce = .{ .forced = &.{12}, .call_at = 0, .closer_id = null, .phase = .answer, .last = long[long.len - 1] };
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);
            var tok = Tokenizer.initEmpty(a);
            defer tok.deinit();
            defer ld.xfm.resetCache() catch {};
            for ([_]SamplingParams{ .{ .temperature = 0.0, .constraint = &con }, .{ .temperature = 0.0, .call_force = &cf } }) |sampling| {
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, sampling, &.{}, options);
                defer job.deinit();
                var chunks: usize = 0;
                while (try job.step(0) == .more) chunks += 1;
                try testing.expect(chunks >= 1);
                var gen = try job.finish();
                defer gen.deinit(a);
                try testing.expect(@import("tensor/core.zig").idle());
            }
        }
    }.run);
}

test "cooler contract: PrefillJob transitions to .failed on fault-injected error in step and finish, and deinit unwinds cleanly" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(C, dir);
            const a = testing.allocator;
            const prefill_plan = @import("prefill_plan.zig");
            const options: Generator.InitOptions = .{ .pinned_prefill_chunk = 512 };
            const width = prefill_plan.prefillWidth(&ld.xfm.config, 0, options.pinned_prefill_chunk);
            const long = try a.alloc(u32, 2 * width + prefill_plan.TAIL_MERGE_MAX + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];
            var whole = try contract.serialWith(ld, long, 6, .{ .temperature = 0.0 }, options);
            defer whole.deinit(a);

            // Fault injected inside step(): transitions to .failed, unwinds cleanly on idempotent deinit().
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, options);
                defer job.deinit();
                mlx.fault.arm(1);
                defer mlx.fault.disarm();
                const step_res = job.step(0);
                const fired = mlx.fault.didFire();
                mlx.fault.disarm();
                try testing.expect(fired);
                try testing.expect(if (step_res) |_| false else |_| true);
                try testing.expect(!mlx.errorPending());
                try testing.expectEqual(.failed, job.phase);
                job.deinit();
                try testing.expectEqual(.finished, job.phase);
                job.deinit();
                try testing.expectEqual(.finished, job.phase);
                try ld.xfm.resetCache();
            }
            try testing.expectEqual(@as(u32, 0), Sheet.now().open);

            // Fault injected inside finish(): transitions from .prefix_done to .failed, unwinds cleanly on idempotent deinit().
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, options);
                defer job.deinit();
                while (try job.step(0) == .more) {}
                try testing.expectEqual(.prefix_done, job.phase);
                mlx.fault.arm(1);
                defer mlx.fault.disarm();
                const fin_res = job.finish();
                const fired = mlx.fault.didFire();
                mlx.fault.disarm();
                try testing.expect(fired);
                if (fin_res) |g| {
                    var gen = g;
                    gen.deinit(a);
                    return error.TestUnexpectedResult;
                } else |_| {}
                try testing.expect(!mlx.errorPending());
                try testing.expectEqual(.failed, job.phase);
                job.deinit();
                try testing.expectEqual(.finished, job.phase);
                job.deinit();
                try testing.expectEqual(.finished, job.phase);
                try ld.xfm.resetCache();
            }
            try testing.expectEqual(@as(u32, 0), Sheet.now().open);

            // Follow-up request still produces exact greedy tokens.
            {
                var after = try contract.serialWith(ld, long, 6, .{ .temperature = 0.0 }, options);
                defer after.deinit(a);
                try testing.expectEqualSlices(u32, whole.items, after.items);
            }
        }
    }.run);
}

test "cooler contract: PrefillJob cancel_flag salvages checkpoints into cancelled_checkpoint_sink and loop_end == 0 backoff tail matches whole prefill" {
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(C, dir);
            const a = testing.allocator;
            const prefill_plan = @import("prefill_plan.zig");
            const options: Generator.InitOptions = .{ .pinned_prefill_chunk = 512 };
            const width = prefill_plan.prefillWidth(&ld.xfm.config, 0, options.pinned_prefill_chunk);
            const long = try a.alloc(u32, 2 * width + prefill_plan.TAIL_MERGE_MAX + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];

            // cancel_flag + cancelled_checkpoint_sink: salvage captured checkpoints on mid-prefill cancel without
            // double-free on subsequent idempotent job.deinit().
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var req = try arch_sched.initRequest(a, &ld.config);
                defer if (req) |*r| r.deinit();
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var ctx = ld.xfm.defaultCtx();
                ctx.arch_ctx = @import("arch/handle.zig").ctxForSlot(if (req) |*r| r else null);
                var cancelled = std.atomic.Value(bool).init(false);
                var sink: Generator.CancelledCheckpointSink = .{};
                defer sink.deinit();
                var cancel_opts = options;
                cancel_opts.ctx = ctx;
                cancel_opts.ssm_checkpoint_stride = @intCast(width);
                // The hold grid is the chunk here (a named chunk max), so the first step leaves a point to salvage.
                const max_was = ld.xfm.config.overrides.prefill_chunk_max;
                defer ld.xfm.config.overrides.prefill_chunk_max = max_was;
                ld.xfm.config.overrides.prefill_chunk_max = @intCast(width);
                cancel_opts.cancel_flag = &cancelled;
                cancel_opts.cancelled_checkpoint_sink = &sink;
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, cancel_opts);
                defer job.deinit();
                try testing.expectEqual(prefill_job.PrefillJob.Step.more, try job.step(0));
                try testing.expect(job.ssm_checkpoints.items.len > 0);
                const forwarded = job.pos;
                const cp_count = job.ssm_checkpoints.items.len;
                const cp_pos = job.ssm_checkpoints.items[0].pos;
                cancelled.store(true, .release);
                try expectError(error.Cancelled, job.step(0));
                try testing.expectEqual(.failed, job.phase);
                try testing.expectEqual(forwarded, sink.forwarded);
                try testing.expectEqual(cp_count, sink.checkpoints.len);
                try testing.expectEqual(cp_pos, sink.checkpoints[0].pos);
                try testing.expectEqual(@as(usize, 0), job.ssm_checkpoints.items.len);
                job.deinit();
                job.deinit();
                sink.deinit();
                try ld.xfm.resetCache();
            }

            // loop_end == 0 backoff tail: a restored tail shorter than SSM_SNAPSHOT_BACKOFF sets loop_end == 0,
            // final_start == 0, returns .done on the first step() with n_chunks == 0, and matches initWithOptions.
            const prefix_n: usize = 16;
            const tail_n: usize = 8;
            const tail_opts: Generator.InitOptions = .{
                .pinned_prefill_chunk = 512,
                .ssm_checkpoint_stride = @intCast(width),
                .ssm_checkpoint_pos_offset = prefix_n,
                .skip_lazy_preforward = true,
            };
            var whole_tail: std.ArrayList(u32) = .empty;
            defer whole_tail.deinit(a);
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var seed = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long[0..prefix_n], 1, .{ .temperature = 0.0 }, &.{}, .{
                    .pinned_prefill_chunk = 512,
                    .skip_lazy_preforward = true,
                });
                seed.deinit(a);
                var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long[prefix_n .. prefix_n + tail_n], 6, .{ .temperature = 0.0 }, &.{}, tail_opts);
                defer gen.deinit(a);
                while (try gen.next(a)) |t| try whole_tail.append(a, t);
                try ld.xfm.resetCache();
            }
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var seed = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long[0..prefix_n], 1, .{ .temperature = 0.0 }, &.{}, .{
                    .pinned_prefill_chunk = 512,
                    .skip_lazy_preforward = true,
                });
                seed.deinit(a);
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long[prefix_n .. prefix_n + tail_n], 6, .{ .temperature = 0.0 }, &.{}, tail_opts);
                defer job.deinit();
                try testing.expectEqual(@as(usize, 0), job.loop_end);
                try testing.expectEqual(@as(usize, 0), job.final_start);
                try testing.expectEqual(prefill_job.PrefillJob.Step.done, try job.step(0));
                try testing.expectEqual(@as(usize, 0), job.n_chunks);
                try testing.expectEqual(.prefix_done, job.phase);
                try testing.expectEqual(prefill_job.PrefillJob.Step.done, try job.step(0));
                var gen = try job.finish();
                defer gen.deinit(a);
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                while (try gen.next(a)) |t| try got.append(a, t);
                try testing.expectEqualSlices(u32, whole_tail.items, got.items);
                try ld.xfm.resetCache();
            }
        }
    }.run);
}

test "cooler contract: PrefillJob MTP head stepping and mid-prefill abort match whole prefill" {
    try servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            const a = testing.allocator;
            const prefill_plan = @import("prefill_plan.zig");
            const drafter = @import("arch/drafter.zig");
            const mtp_head = drafter.Drafter.fromModel(ld.xfm, true, null) orelse return error.MissingMtpHead;
            const mtp_opts: Generator.InitOptions = .{
                .pinned_prefill_chunk = 512,
                .mtp = mtp_head,
                .mtp_enabled = true,
                .model_has_mtp = true,
                .mtp_depth = 3,
            };
            const width = prefill_plan.prefillWidth(&ld.xfm.config, 0, mtp_opts.pinned_prefill_chunk);
            const long = try a.alloc(u32, 2 * width + prefill_plan.TAIL_MERGE_MAX + 1);
            defer a.free(long);
            for (long, 0..) |*t, i| t.* = ids[i % ids.len];

            var whole: std.ArrayList(u32) = .empty;
            defer whole.deinit(a);
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, mtp_opts);
                defer gen.deinit(a);
                while (try mtp_round.nextMtp(&gen, a)) |r| {
                    defer a.free(r.tokens);
                    try whole.appendSlice(a, r.tokens);
                }
                try ld.xfm.resetCache();
            }

            // Full multi-chunk stepped MTP prefill matches whole MTP prefill.
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, mtp_opts);
                defer job.deinit();
                try testing.expect(job.mtp_active);
                try testing.expect(job.mtp_cache != null);
                var more: usize = 0;
                while (try job.step(0) == .more) : (more += 1) {
                    try testing.expect(job.mtp_history_started);
                    try testing.expectEqual(job.pos, job.mtp_cache.?.step());
                }
                try testing.expect(more >= 2);
                try testing.expectEqual(job.loop_end, job.mtp_cache.?.step());
                var gen = try job.finish();
                defer gen.deinit(a);
                try testing.expect(job.mtp_cache == null);
                var got: std.ArrayList(u32) = .empty;
                defer got.deinit(a);
                while (try mtp_round.nextMtp(&gen, a)) |r| {
                    defer a.free(r.tokens);
                    try got.appendSlice(a, r.tokens);
                }
                try testing.expectEqualSlices(u32, whole.items, got.items);
                try ld.xfm.resetCache();
            }

            // Mid-prefill MTP abort releases MTP cache cleanly and leaves the model healthy for the next MTP request.
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var job = try prefill_job.PrefillJob.init(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, mtp_opts);
                defer job.deinit();
                try testing.expectEqual(prefill_job.PrefillJob.Step.more, try job.step(0));
                try testing.expectEqual(job.pos, job.mtp_cache.?.step());
                job.deinit();
                try testing.expect(job.mtp_cache == null);
                try testing.expectEqual(.finished, job.phase);
                job.deinit();
                try ld.xfm.resetCache();
            }
            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);
                var tok = Tokenizer.initEmpty(a);
                defer tok.deinit();
                try ld.xfm.resetCache();
                var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long, 6, .{ .temperature = 0.0 }, &.{}, mtp_opts);
                defer gen.deinit(a);
                var after: std.ArrayList(u32) = .empty;
                defer after.deinit(a);
                while (try mtp_round.nextMtp(&gen, a)) |r| {
                    defer a.free(r.tokens);
                    try after.appendSlice(a, r.tokens);
                }
                try testing.expectEqualSlices(u32, whole.items, after.items);
                try ld.xfm.resetCache();
            }
        }
    }.run);
}

test "cooler contract held loads: the read after each test passes a held load between requests and names one whose config changed or beside which a dispatch stayed open" {
    try servedOn("qwen4", &.{"QWEN4_STQ_TINY"}, struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const ld = try heldLoad(Q, dir);
            var got = try greedy(ld, ids, 4);
            got.deinit(testing.allocator);
            var buf: [512]u8 = undefined;
            var w = std.Io.Writer.fixed(&buf);
            try testing.expect(!heldRest(&w));
            // A config the cell changed and did not put back.
            const was = ld.config.num_hidden_layers;
            ld.config.num_hidden_layers +%= 1;
            try testing.expect(heldRest(&w));
            try testing.expect(std.mem.indexOf(u8, w.buffered(), "config changed") != null);
            ld.config.num_hidden_layers = was;
            // A dispatch the cell encoded and never closed.
            w = std.Io.Writer.fixed(&buf);
            const turn = test_support.openTurn(ld.h, &ld.config);
            const id = [_]i32{ 1, 2, 3, 4 };
            const x = try @import("generate.zig").idsArray(ld.xfm, &id, &.{ 1, 4 });
            defer _ = mlx.mlx_array_free(x);
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_add(&y, x, x, ld.xfm.outStream()));
            turn.end();
            try testing.expect(mlx.engine.openDispatches() > 0);
            try testing.expect(heldRest(&w));
            try testing.expect(std.mem.indexOf(u8, w.buffered(), "dispatches open") != null);
            w = std.Io.Writer.fixed(&buf);
            try testing.expect(!heldRest(&w));
        }
    }.run);
}

/// A request of `ids` whose prefill runs at `chunk` rows, its Generator made (the prefill runs in it) and handed to `body`.
fn withPrefilled(ld: *Load, ids: []const u32, n: u32, chunk: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), *Generator) anyerror!void) !void {
    const a = testing.allocator;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, ids, n, .{ .temperature = 0.0 }, &.{}, .{ .pinned_prefill_chunk = chunk });
    defer gen.deinit(a);
    try body(ctx, &gen);
}

/// A greedy request, plain or through the arch's speculative path, on a load that stays.
fn requestOf(comptime C: type, ld: *Load, prompt: []const u32, n: u32, spec: bool) !std.ArrayList(u32) {
    if (!spec) return greedy(ld, prompt, n);
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    try ld.xfm.resetCache();
    if (comptime !@hasDecl(C, "specTokens")) return error.SkipZigTest;
    return C.specTokens(testing.allocator, ld.xfm, prompt, n);
}

fn prefillHandsChunksBack(comptime Q: type) !void {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const a = testing.allocator;
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try heldLoad(Q, dir);
    var long: [2048]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
    var free_after: [2]u64 = undefined;
    for ([_]usize{ 512, long.len }, &free_after) |len, *free| {
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        try ld.xfm.resetCache();
        mlx.engine.close();
        mlx.engine.trim();
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long[0..len], 1, .{ .temperature = 0.0 }, &.{}, .{ .pinned_prefill_chunk = 512, .skip_lazy_preforward = true });
        defer gen.deinit(a);
        mlx.engine.close();
        free.* = mlx.engine.stats().pool_free;
        arch_sched.endRequest(&ld.config);
    }
    // Beyond one chunk's, only what the whole prompt sizes may stay free: its ids, a pool class of their bytes.
    try testing.expect(free_after[1] <= free_after[0] + std.math.ceilPowerOfTwoAssert(usize, long.len * @sizeOf(u32)));
}

fn commitCutHoldsOneBuffer(comptime Q: type) !void {
    try mlx.requireGpu();
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer test_support.restoreEngine(was_enabled);
    const a = testing.allocator;
    const dir = std.mem.span(std.c.getenv("QWEN4_STQ_TINY") orelse return error.SkipZigTest);
    const ids = try Q.prompt(a, dir);
    defer a.free(ids);
    const ld = try heldLoad(Q, dir);
    const bills_policy = @import("billing/policy.zig");
    const bills_mlx = @import("billing/legacy_mlx.zig");
    const len: usize = 4097;
    const n: u32 = 3072;
    const long = try a.alloc(u32, len);
    defer a.free(long);
    for (long, 0..) |*t, i| t.* = ids[i % ids.len];
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, long, n, .{ .temperature = 0.0 }, &.{}, .{});
    defer gen.deinit(a);
    // The reply is stopped a few tokens in: the request reserved its last row (the prompt and all 3,072 asked).
    for (0..4) |_| _ = try gen.next(a);
    const KV = @import("kv_cache.zig").KVCache;
    const cache = &ld.xfm.cache;
    try testing.expect(cache.end_tokens >= len + n);
    var slack: u64 = 0;
    for (cache.entries) |entry| if (entry.initialized) {
        slack = @max(slack, KV.bufferCapacity(entry.keys.array) - entry.offset);
    };
    try testing.expect(slack > 0);
    mlx.engine.close();
    mlx.engine.trim();
    const before = mlx.engine.poolTotal() - mlx.engine.poolFree();
    mlx.engine.resetPoolPeak(.process);
    try cache.shrinkToRows(mlx.engine.stream());
    mlx.engine.close();
    const over = mlx.engine.poolPeak(.process) -| before;
    mlx.engine.trim();
    const after = mlx.engine.poolTotal() - mlx.engine.poolFree();
    // Every buffer holds its rows, and the cut held beside the cache the one widest buffer of those rows.
    var widest: u64 = 0;
    for (cache.entries) |entry| if (entry.initialized) {
        try testing.expectEqual(entry.offset, KV.bufferCapacity(entry.keys.array));
        for ([_]mlx.mlx_array{ entry.keys.array, entry.values.array, entry.keys_scales.array, entry.keys_biases.array, entry.values_scales.array, entry.values_biases.array }) |buf| {
            if (buf.ctx != null) widest = @max(widest, mlx.engine.poolBytes(mlx.mlx_array_size(buf) * mlx.mlx_array_itemsize(buf)));
        }
    };
    const freed = before -| after;
    const kv = bills_policy.configuredKvQuantFor(&ld.config);
    // Billed for the request as the engine bound it, in a context that holds it.
    var wide = ld.config;
    wide.pinned_context = 1 << 20;
    const billed = bills_mlx.commitTrimBytes(&wide, len, n, if (kv.scheme == .off) 16 else kv.bits, wide.prefillStartWidth(), .{});
    errdefer std.debug.print("cooler contract: a cache cut to its rows held {d} B past itself, its widest buffer is {d} B, billed {d} B; the cut gave {d} B back\n", .{ over, widest, billed, freed });
    try testing.expectEqual(widest, over);
    try testing.expect(over <= billed);
    try testing.expect(freed > 0);
}

/// One greedy request under a thinking bound, ticked in the scheduler's order (`loopGuardTick` before every tick,
/// `commitThoughtClose` when it fires).
const BoundRun = struct {
    /// `drained` decodes serial but leaves the pipeline before the thought's last token, as an MTP serial block's exit
    /// does, so the bound fires with no token in flight whatever the model accepts; `mtp` runs rounds at a pinned depth.
    const Mode = union(enum) { serial, drained, mtp: u32 };

    tokens: std.ArrayList(u32) = .empty,
    /// The logits the forced commit leaves for the token after it.
    logits: []f32 = &.{},
    /// The bound fired on a speculative round's exit (no pipelined token in flight).
    at_exit: bool = false,

    fn deinit(self: *BoundRun, a: std.mem.Allocator) void {
        self.tokens.deinit(a);
        a.free(self.logits);
    }

    fn run(ld: *Load, comptime C: type, prompt: []const u32, n: u32, budget: u32, forced: []const u32, mode: Mode) !BoundRun {
        const a = testing.allocator;
        const scheduler = @import("scheduler.zig");
        const turn = arch_handle.turnFor(ld.h, &ld.config);
        defer turn.end();
        defer arch_sched.endRequest(&ld.config);
        var bound = @import("text/decode_constraints.zig").ThinkBound{ .budget = budget, .opener_id = null, .closer_id = forced[forced.len - 2], .forced = forced, .in_think = true };
        var tok = Tokenizer.initEmpty(a);
        defer tok.deinit();
        try ld.xfm.resetCache();
        const options: Generator.InitOptions = if (mode == .mtp) C.specOptions(ld.xfm, mode.mtp) else .{};
        var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, prompt, n, .{ .temperature = 0.0, .think_bound = &bound }, &.{}, options);
        defer gen.deinit(a);
        var out: BoundRun = .{};
        errdefer out.deinit(a);
        while (true) {
            bound.observe(gen.generated_ids.items);
            if (bound.due()) {
                bound.fired = true;
                out.at_exit = gen.pending == null;
                const r = try gen.commitForcedTokens(a, forced);
                defer a.free(r.emitted);
                try out.tokens.appendSlice(a, r.emitted);
                if (r.stopped) break;
                out.logits = try test_support.qwen4ReadF32(a, gen.pending.?.logits, ld.xfm.s);
                if (!try mtp_round.mtpResumeAfterForced(&gen, a)) {
                    gen.spec_disabled_runtime = true;
                    gen.spec_disable_reason = .think_bound;
                }
                continue;
            }
            if (mode == .mtp and !scheduler.thinkBoundForcesPlain(&gen)) {
                gen.mtp_group_cap = 0;
                scheduler.capMtpRoundToThinkBound(&gen);
                const r = (try mtp_round.nextMtp(&gen, a)) orelse break;
                defer a.free(r.tokens);
                try out.tokens.appendSlice(a, r.tokens);
            } else if (mode == .drained and bound.room() == 1) switch (try gen.drainPipelineForSpec(a)) {
                .drained => |t| try out.tokens.append(a, t),
                .already_clean => return error.NoPipelineToDrain,
                .stopped => break,
            } else try out.tokens.append(a, (try gen.next(a)) orelse break);
        }
        if (!bound.fired) return error.BoundNeverFired;
        return out;
    }
};

fn expectCachedSoloSlices(solo0: []const u32, solo1: []const u32, got: *const Group.Out) !void {
    const wants = [2][]const u32{ solo0, solo1 };
    for (wants, 0..) |want, i| {
        if (got.failed[i]) |e| {
            std.debug.print("cooler contract: row {d} failed ({s})\n", .{ i, e });
            return error.RequestFailed;
        }
        if (std.mem.indexOfDiff(u32, want, got.published[i].items)) |at| {
            std.debug.print("cooler contract: row {d} differs from its solo tokens at {d}\n", .{ i, at });
            return error.RowDiffersFromSolo;
        }
    }
}

/// A request decodes alone; a second arrives and prefills (wide forwards, each installing its chunk's cap); then the
/// two decode as a group, to their ends.
fn groupedAfterPrefill(sv: *Served, long: []const u32, mtp: bool) !void {
    const a = testing.allocator;
    const scheduler = Served.scheduler;
    const sch = &sv.sch;
    const head = if (mtp) @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null) else null;
    var slots: [2]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer {
        for (slots[0..made]) |slot| sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    const uncapped = std.math.maxInt(u64);
    for ([_][]const u32{ long[0..40], long }) |p| {
        const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = p, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = 24, .enable_mtp = mtp, .mtp = head });
        slots[made] = slot;
        made += 1;
        _ = sch.pending.orderedRemove(0);
        try scheduler.runPrefill(sch, slot);
        if (!scheduler.postPrefillTerminal(sch, slot)) try sch.decoding.append(a, slot);
        if (made == 1) try scheduler.runDecodeTick(sch, slots[0..1]);
    }
    // The second request's last chunk left its cap in force (pool-cap archs only; ledger archs run uncapped).
    if (!@import("billing/ledger_plan.zig").ledgerArch(sv.entry.config.?)) {
        try testing.expect((mlx.engine.poolLimit() orelse uncapped) < uncapped);
    }
    var gauges = @import("metrics.zig").Metrics.init();
    sch.metrics = &gauges;
    const ticked = scheduler.runDecodeTick(sch, slots[0..2]);
    sch.metrics = null;
    try ticked;
    // Two plain rows are one joined forward, and the gauge says so from where it was dispatched.
    if (!mtp) try testing.expectEqual(@as(u64, 2), gauges.batched_group_size.load());
    // A grouped tick is a narrow forward: the prefill's cap is lifted for it, as for a one-request step.
    try testing.expectEqual(uncapped, mlx.engine.poolLimit() orelse uncapped);
    while (true) {
        var live: [2]*scheduler.Slot = undefined;
        var k: usize = 0;
        for (slots[0..made]) |slot| if (slot.joinsTick()) {
            live[k] = slot;
            k += 1;
        };
        if (k == 0) break;
        try scheduler.runDecodeTick(sch, live[0..k]);
        scheduler.cullDecoding(sch);
    }
    for (slots[0..made]) |slot| if (slot.error_code) |e| {
        std.debug.print("cooler contract: a served request failed ({s})\n", .{e});
        return error.RequestFailed;
    };
}

/// Requests arrive one at a time, each prefilled (wide forwards, each installing its chunk's cap) while those before it
/// decode, speculative rows at depth 2 where `mtp` says; then all of them tick together to their ends. After every
/// tick, and at the model's next turn, no cap is in force: a tick's forwards are narrow, and lift a chunk's cap.
fn joinedAfterPrefill(sv: *Served, prompts: []const []const u32, mtp: []const bool, max: u32) !void {
    const a = testing.allocator;
    const scheduler = Served.scheduler;
    const sch = &sv.sch;
    const depth_bounds = @import("mtp_depth_bounds.zig");
    const saved = depth_bounds.active;
    defer depth_bounds.active = saved;
    depth_bounds.active = .{ .min = 2, .max = 2 };
    const head = @import("generate.zig").MtpHeadRef.fromModel(arch_handle.trunk(sv.entry.handle.?), true, null);
    var slots: [4]*scheduler.Slot = undefined;
    var made: usize = 0;
    defer {
        for (slots[0..made]) |slot| sch.complete(slot);
        sch.deinitCleanupQueueForTest();
    }
    const refusals = mlx.engine.poolRefusals();
    var ticks: u32 = 0;
    for (prompts, mtp) |p, spec| {
        const slot = try sch.submit(.{ .model = sv.entry, .prompt_ids = p, .sampling = .{ .temperature = 0 }, .eos_token_ids = &.{}, .max_tokens = max, .enable_mtp = spec, .mtp = if (spec) head else null });
        slots[made] = slot;
        made += 1;
        _ = sch.pending.orderedRemove(0);
        try scheduler.runPrefill(sch, slot);
        sv.reused = slot.cached_tokens;
        if (!scheduler.postPrefillTerminal(sch, slot)) try sch.decoding.append(a, slot);
        if (made == prompts.len and !@import("billing/ledger_plan.zig").ledgerArch(sv.entry.config.?)) try testing.expect(capInForce() != null);
        while (true) {
            var live: [4]*scheduler.Slot = undefined;
            var k: usize = 0;
            for (slots[0..made]) |s| if (s.joinsTick()) {
                live[k] = s;
                k += 1;
            };
            if (k == 0) break;
            try scheduler.runDecodeTick(sch, live[0..k]);
            scheduler.cullDecoding(sch);
            ticks += 1;
            errdefer std.debug.print("cooler contract: after tick {d} of {d} rows a cap of {d} KB is in force over {d} KB the pool's tensors hold\n", .{ ticks, k, (capInForce() orelse 0) >> 10, poolInUse() >> 10 });
            try testing.expectEqual(@as(?u64, null), capInForce());
            {
                const turn = arch_handle.turnFor(sv.entry.handle, sv.entry.config);
                defer turn.end();
                errdefer std.debug.print("cooler contract: at the model's turn after tick {d} a cap of {d} KB is in force over {d} KB the pool's tensors hold\n", .{ ticks, (capInForce() orelse 0) >> 10, poolInUse() >> 10 });
                try testing.expectEqual(@as(?u64, null), capInForce());
            }
            // Requests before the last decode a few ticks while the next arrives; the last group ticks to its end.
            if (made < prompts.len and ticks % 3 == 0) break;
        }
    }
    try testing.expectEqual(refusals, mlx.engine.poolRefusals());
    for (slots[0..made]) |slot| if (slot.error_code) |e| {
        std.debug.print("cooler contract: a served request failed ({s})\n", .{e});
        return error.RequestFailed;
    };
}

/// `n` ids of real text: Pride and Prejudice (public domain, the bench's corpus) through the fixture's own tokenizer.
fn realTextIds(a: std.mem.Allocator, dir: []const u8, n: usize) ![]u32 {
    const prose = @embedFile("fixtures/prose_pride_and_prejudice.txt");
    var tok = try @import("text/tokenizer.zig").loadTokenizer(io, a, dir);
    defer tok.deinit();
    const text = try tok.encode(a, prose[0..@min(prose.len, n * 8)]);
    defer a.free(text);
    try testing.expect(text.len >= n);
    return a.dupe(u32, text[0..n]);
}

fn greedyOn(ld: *Load, ids: []const u32, n: u32) !std.ArrayList(u32) {
    const a = testing.allocator;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var tok = Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try prefill_job.initWithOptions(io, a, ld.xfm, &tok, ids, n, .{ .temperature = 0.0 }, &.{}, .{});
    defer gen.deinit(a);
    var got: std.ArrayList(u32) = .empty;
    errdefer got.deinit(a);
    while (try gen.next(a)) |t| try got.append(a, t);
    return got;
}

/// The served width hook (`bills.adaptivePrefillWidth`) and its widen confirmation (`adaptivePrefillWidenStillFits`'s
/// test) on a box whose free memory is what admission read, less what the request has taken from the engine's pool
/// since. Records the width each boundary chose, and the widens it confirmed.
const AdmittedBox = struct {
    cfg: *const @import("model.zig").ModelConfig,
    bits: u64,
    avail: u64,
    in0: u64,
    widths: [64]u32 = @splat(0),
    n: usize = 0,
    widened: u32 = 0,
    /// The cache's room at the boundary the hook was last asked at, which the confirmation prices a widen from.
    room: @import("kv_cache.zig").Room = .{},

    fn call(ctx: *anyopaque, pos: usize, cur: u32, cap: u32, st: *@import("mtp_plan.zig").AdaptiveWidthState) u32 {
        const box: *AdmittedBox = @ptrCast(@alignCast(ctx));
        const used = (mlx.engine.poolTotal() - mlx.engine.poolFree()) -| box.in0;
        box.room = st.room;
        const w = @import("billing/legacy_mlx.zig").adaptivePrefillWidth(box.cfg, box.bits, pos, box.avail -| used, cur, cap, st);
        if (box.n < box.widths.len) box.widths[box.n] = if (w != 0) w else cur;
        box.n += 1;
        return w;
    }
    fn confirm(ctx: *anyopaque, pos: usize, want: u32) bool {
        const box: *AdmittedBox = @ptrCast(@alignCast(ctx));
        const bills_mlx = @import("billing/legacy_mlx.zig");
        const used = (mlx.engine.poolTotal() - mlx.engine.poolFree()) -| box.in0;
        const fits = bills_mlx.prefillChunkCost(box.cfg, box.bits, want, pos, box.room) <= box.avail -| used;
        if (fits) box.widened += 1;
        return fits;
    }
};
