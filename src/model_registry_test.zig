// Unit tests extracted from src/model_registry.zig.
const std = @import("std");
const test_note = @import("test_note.zig");
const model_mod = @import("model.zig");
const tokenizer_mod = @import("text_chat.zig").tokenizer;
const tokenize_cache_mod = @import("text_chat.zig").tokenize_cache;
const model_discovery = @import("model_discovery.zig");
const model_settings = @import("model_settings.zig");
const FolderId = @import("folder_identity.zig").FolderId;
const io_util = @import("io_util.zig");
const residency_policy = @import("billing/residency.zig");
const sut = @import("model_registry.zig");
const ChatConfig = sut.ChatConfig;
const DefaultSource = sut.DefaultSource;
const DiskStats = sut.DiskStats;
const FastModelMode = sut.FastModelMode;
const LoadState = sut.LoadState;
const LoadedModel = sut.LoadedModel;
const MemoryContextRefusal = sut.MemoryContextRefusal;
const ModelConfig = sut.ModelConfig;
const ModelRegistry = sut.ModelRegistry;
const Tokenizer = sut.Tokenizer;
const ledgerUnseenOf = sut.ledgerUnseenOf;
const refusals = sut.refusals;
const rootsWithFileDir = sut.rootsWithFileDir;

test "a qwen4_exp config refusal keeps its own name in the 503 text" {
    // Load-time bound checks refuse by NAME; never rewrite them into a memory diagnosis.
    for ([_][]const u8{
        "InvalidQwen4ConfigField",
        "InvalidQwen4NgramSize",
        "InvalidQwen4NgramHeads",
        "InvalidQwen4NgramVocab",
        "InvalidQwen4Indexer",
        "InvalidQwen4PleLayer",
        "Qwen4PleNotInstalled",
        "NgramTableHeader",
        "NgramTableBits",
        "NgramTableRegion",
        "NgramTableTruncated",
    }) |name| {
        try std.testing.expectEqual(error.LoadFailed, ModelRegistry.loadErrorFromName(name));
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────
//
// Phase A tests exercise the registry's bookkeeping (state transitions,
// refcount math, LRU pick, snapshot output) without invoking the real
// mlx-allocating load path. We synthesize `.ready` entries directly to
// keep tests fast and free of GPU dependencies; the real load path is
// covered by integration tests once Phase D lands.

const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

fn makeReadyStub(reg: *ModelRegistry, id: []const u8, bytes: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, bytes);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    reg.markReadyLocked(stub, bytes);
    return stub;
}

test "ModelRegistry: init/deinit empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "ModelRegistry: registerStub + setDefault" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try testing.expectEqualStrings("foo", reg.default_id);
    try expectError(error.DuplicateId, reg.registerStub("foo", "/path/to/foo", 1024));
    try expectError(error.UnknownModelId, reg.setDefault("bar"));
}

test "ModelRegistry: registerStubWithArch keeps the discovery arch hint" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const hinted = try reg.registerStubWithArch("q4", "/path/to/q4", 64, "qwen4_exp");
    try testing.expectEqualStrings("qwen4_exp", hinted.archHint());
    // Plain registerStub keeps an empty hint (no arch known).
    const plain = try reg.registerStub("foo", "/path/to/foo", 1024);
    try testing.expectEqualStrings("", plain.archHint());
}

test "ModelRegistry: streaming discovery verdict is cached on the stub" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithMeta("q4", "/models/q4", 360, "qwen4_exp", true);
    try testing.expect(stub.streaming_index_complete);
}

test "ModelRegistry: registerByPath reuses the entry at the same folder without a probe, and never another folder's by its name" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStubWithArch("q4-x", "/models/q4-x", 64, "qwen4_exp");
    // The folder does not exist, so an answer here came from the registry alone.
    const id = try reg.registerByPath(io, "/models/q4-x/");
    try testing.expectEqual(stub.id.ptr, id.ptr);
    // Another folder of the same name is probed as its own model, not taken for this one.
    try expectError(error.ModelDirNotFound, reg.registerByPath(io, "/nonexistent/parent/q4-x/"));
}

test "ModelRegistry: peekByPath dedupes org/name discovery ids against basename registration" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    // Discovery registered this model under its org/name id (two-level scan).
    const stub = try reg.registerStubWithArch("mlx-community/q4-x", "/models/mlx-community/q4-x", 64, "qwen4_exp");
    // The --model path registration must find the SAME entry via its path
    // (basename "q4-x" doesn't match the org/name id) — otherwise the
    // same weights end up registered twice and can double-load.
    const by_path = reg.peekByPath("/models/mlx-community/q4-x");
    try testing.expect(by_path != null);
    try testing.expectEqual(stub, by_path.?);
    // Trailing slash normalizes.
    try testing.expectEqual(stub, reg.peekByPath("/models/mlx-community/q4-x/").?);
    try testing.expect(reg.peekByPath("/models/elsewhere") == null);
    // registerByPath also resolves through the path before creating a stub
    // (basename fast path misses, path match hits, no filesystem probe).
    const id = try reg.registerByPath(io, "/models/mlx-community/q4-x/");
    try testing.expectEqualStrings("mlx-community/q4-x", id);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

test "ModelRegistry: registerByPath rejects a nonexistent directory" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    try expectError(error.ModelDirNotFound, reg.registerByPath(io, "/nonexistent/parent/some-model"));
    try expectError(error.InvalidModelPath, reg.registerByPath(io, "/"));
}

test "LoadedModel: a reload frees the CPU state the previous load left behind" {
    // Bar: a reload must not orphan the previous generation (testing.allocator fails on leak).
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);

    // First load installs CPU state. `ngram_table_path` is the one allocated
    // field on ModelConfig, so it is what proves the release frees the struct's
    // contents and not just the struct.
    try attachTestTokenizer(entry, &.{ .{ 0, "a" }, .{ 1, "b" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");

    // Unload retains it by contract.
    entry.unloadResident();
    try testing.expect(entry.tokenizer != null);
    try testing.expect(entry.config != null);

    // `token_bytes` is decoded from the tokenizer's vocabulary, so order matters.
    _ = try entry.grammarTokenBytes(testing.allocator, reg.io);
    entry.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(testing.allocator, 4);
    try testing.expect(entry.token_bytes != null);

    // Reload: `.loading` is the precondition the reader contract rests on, so
    // the test claims it the way `tryBeginLoadLocked` does.
    entry.state = .loading;
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
    try testing.expect(entry.config == null);
    try testing.expect(entry.token_bytes == null);
    try testing.expect(entry.tokenize_cache == null);
    try attachTestTokenizer(entry, &.{ .{ 0, "c" }, .{ 1, "d" } });
    entry.config = try testing.allocator.create(model_mod.ModelConfig);
    entry.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    entry.config.?.ngram_table_path = try testing.allocator.dupe(u8, "/m/ngram_table.bin");
}

test "LoadedModel: releaseRetainedCpuState is safe on an entry that never loaded" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("m", "/path/to/m", 1024);
    // Bar: the first load calls this too, so a never-loaded entry is a no-op.
    entry.releaseRetainedCpuState();
    entry.releaseRetainedCpuState();
    try testing.expect(entry.tokenizer == null);
}

test "ModelRegistry: pickIdleEvictable picks past the window, ignores inside it" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);

    // Bar: a model that just finished loading is not due. An UNSTAMPED entry
    // reads 0 and is instantly due against the real clock, so assert the stamp
    // itself before asking — reading the baseline off the stamp under test
    // would hold whether or not markReadyLocked ever wrote it.
    const now = a.last_used_ms.load(.acquire);
    try testing.expect(now > 0);
    try testing.expect(reg.pickIdleEvictable(io_util.nowMsMonotonic(reg.io), 900_000) == null);
    try testing.expect(reg.pickIdleEvictable(now + 899_999, 900_000) == null);

    // One millisecond past the window it is due.
    try testing.expect(reg.pickIdleEvictable(now + 900_000, 900_000).? == a);
}

test "ModelRegistry: idleEvictable refuses a borrowed or freshly-used entry" {
    // Bar: the sweep's commit re-check asks this after dropping the mutex, so
    // a request that landed in that gap must cancel the eviction.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const used = a.last_used_ms.load(.acquire);

    try testing.expect(ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    // Borrowed right now: age must never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 10_000_000, 900_000));
    _ = a.refcount.fetchSub(1, .acq_rel);
    // Inside the window.
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 899_999, 900_000));
    // Not resident: nothing to free.
    a.state = .unloaded;
    try testing.expect(!ModelRegistry.idleEvictable(a, used + 900_000, 900_000));
    a.state = .ready;
}

test "ModelRegistry: pickIdleEvictable never picks an entry with a live request" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);
    const base = a.last_used_ms.load(.acquire);

    // A borrowed entry is being served right now. Unloading underneath it
    // frees weights an in-flight request is mid-forward through, so age must
    // never override the refcount.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(reg.pickIdleEvictable(base + 10_000_000, 900_000) == null);
    }

    // Released → due again, but `release` RESTAMPS: a model that just finished
    // serving is the newest, not the oldest. Backdate first so the restamp is
    // observable — without it `after` would equal `stale` and every assertion
    // below would hold anyway.
    const stale = a.last_used_ms.load(.acquire) - 10_000_000;
    a.last_used_ms.store(stale, .release);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const after = a.last_used_ms.load(.acquire);
        try testing.expect(after > stale);
        try testing.expect(reg.pickIdleEvictable(stale + 900_000, 900_000) == null);
        try testing.expect(reg.pickIdleEvictable(after + 900_000, 900_000).? == a);
    }
}

test "ModelRegistry: releaseStatus leaves the idle clock alone" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 1024);

    // Backdate past the window so the entry is due, then borrow it the way a
    // status poll does. Absolute, not read off the stamp under test: a
    // baseline taken from `last_used_ms` makes every assertion below vacuous.
    const stale: i64 = 1_000;
    const now: i64 = stale + 1_000_000;
    a.last_used_ms.store(stale, .release);
    _ = a.refcount.fetchAdd(1, .acq_rel);

    reg.releaseStatus(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        // The refcount still came back, so the entry is releasable...
        try testing.expectEqual(@as(u32, 0), a.refcount.load(.acquire));
        // ...and the poll did not count as use, so it is still due.
        try testing.expectEqual(stale, a.last_used_ms.load(.acquire));
        try testing.expect(reg.pickIdleEvictable(now, 900_000).? == a);
    }

    // The contrast that makes the above mean something: a real release DOES
    // restamp, and that is what pins the entry.
    _ = a.refcount.fetchAdd(1, .acq_rel);
    reg.release(a);
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        try testing.expect(a.last_used_ms.load(.acquire) > stale);
    }
}

test "ModelRegistry: pickIdleEvictable skips non-ready and takes the oldest first" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, 900);
    defer reg.deinit();
    const old_entry = try makeReadyStub(reg, "old", 1024);
    const new_entry = try makeReadyStub(reg, "new", 1024);
    // Registered but never loaded: no weights to free, must never be a victim.
    _ = try reg.registerStub("stub", "/path/to/stub", 1024);

    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    old_entry.last_used_ms.store(1_000, .release);
    new_entry.last_used_ms.store(5_000, .release);

    // Both are past the window; the older one goes first.
    try testing.expect(reg.pickIdleEvictable(1_000_000, 900_000).? == old_entry);
    // Only the older one is past it.
    try testing.expect(reg.pickIdleEvictable(901_000, 900_000).? == old_entry);
    // Neither is past the window: scan reports the earliest remaining time.
    const scan = reg.idleEvictScanLocked(100_000, 900_000);
    try testing.expect(scan.victim == null);
    try testing.expectEqual(@as(?i64, 801_000), scan.min_remaining_ms);
}

test "ModelRegistry: ensureLoaded fails on unloaded stub" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("foo", "/path/to/foo", 1024);
    try reg.setDefault("foo");
    try expectError(error.NotLoaded, reg.ensureLoaded("foo"));
    try expectError(error.UnknownModelId, reg.ensureLoaded("bar"));
}

test "ModelRegistry: ensureLoaded + release refcount math" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    const a = try reg.ensureLoaded("foo");
    try testing.expectEqual(lm, a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    const b = try reg.ensureLoaded("foo");
    try testing.expectEqual(@as(u32, 2), lm.refcount.load(.acquire));

    reg.release(a);
    try testing.expectEqual(@as(u32, 1), lm.refcount.load(.acquire));
    reg.release(b);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
}

test "unloadResident resets the prefill-chunk pin but never the context pin" {
    // The chunk is pinned from LIVE memory (server.pinPrefillChunk), so a
    // model loaded while a bigger one was resident pins narrow — and the pin
    // is idempotent, so without this reset it stays narrow for the rest of
    // the session even after the pressure is gone. Widening a RESIDENT
    // model's pin would let a prefill run wider than a bill the admission
    // guard already issued, so the re-resolve rides the reload instead:
    // eviction clears the pin and the next load re-pins from then-current
    // memory. `pinned_context` is the number clients budget against for the
    // whole session — that one stays frozen.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const cfg = try testing.allocator.create(ModelConfig);
    cfg.* = .{};
    cfg.pinned_prefill_chunk = 512;
    cfg.static_prefill_chunk = 512;
    cfg.pinned_context = 8192;
    lm.config = cfg;

    lm.unloadResident();
    try testing.expectEqual(@as(u32, 0), cfg.pinned_prefill_chunk);
    try testing.expectEqual(@as(u32, 0), cfg.static_prefill_chunk);
    try testing.expectEqual(@as(u32, 8192), cfg.pinned_context);
}

test "an entry being unloaded cannot be claimed for a load until its eviction is finalized" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    reg.markEvictingLocked(lm);

    // The inference thread frees the arrays without the registry mutex, then waits for the memory to unwire.
    // A request that claims the entry in that gap loses its claim to the finalize below.
    lm.unloadResident();
    try testing.expect(!reg.tryBeginLoadLocked(lm));

    reg.finalizeEvictionLocked(lm);
    try testing.expect(reg.tryBeginLoadLocked(lm));
}

test "ModelRegistry: default routing on empty / sushi" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    try reg.setDefault("foo");

    const a = try reg.ensureLoaded("");
    try testing.expectEqual(lm, a);
    reg.release(a);

    const b = try reg.ensureLoaded("sushi");
    try testing.expectEqual(lm, b);
    reg.release(b);
}

test "ModelRegistry: ensureLoaded fails when no default and id empty" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "foo", 1024);
    // default_id never set
    try expectError(error.NoDefaultModel, reg.ensureLoaded(""));
}

test "ModelRegistry: ensureLoaded reports error_state" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("broken", "/path/to/broken", 1024);
    try reg.setDefault("broken");
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "MissingVisionWeights");
    reg.mutex.unlock(reg.io);
    try expectError(error.LoadFailed, reg.ensureLoaded("broken"));
    try testing.expect(stub.error_name != null);
    try testing.expectEqualStrings("MissingVisionWeights", stub.error_name.?);
}

const StartupWaiter = struct {
    reg: *ModelRegistry,
    got: ?anyerror!*LoadedModel = null,
    done: std.atomic.Value(bool) = .init(false),
    fn run(self: *@This()) void {
        self.got = self.reg.ensureLoaded("");
        self.done.store(true, .release);
    }
    fn stillWaiting(self: *@This()) bool {
        var i: usize = 0;
        while (self.reg.state_waiters.load(.acquire) == 0 and !self.done.load(.acquire) and i < 500) : (i += 1) {
            std.Thread.yield() catch {};
        }
        return !self.done.load(.acquire);
    }
    fn waitAnswered(self: *@This()) bool {
        for (0..500) |_| {
            if (self.done.load(.acquire)) return true;
            const ts = std.c.timespec{ .sec = 0, .nsec = 1_000_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        return self.done.load(.acquire);
    }
};

test "ModelRegistry: a launch model claimed for its startup load lists loading, and a request waits for it" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("launch", "/path/to/launch", 1024);
    try reg.setDefault("launch");
    try testing.expect(try reg.claimStartupLoad(e, 4096));
    try testing.expect(!try reg.claimStartupLoad(e, 4096));
    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);
    try testing.expectEqualStrings("loading", snap[0].state);
    try testing.expectEqual(@as(u64, 4096), reg.reserved_bytes);

    var w: StartupWaiter = .{ .reg = reg };
    const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
    try testing.expect(w.stillWaiting());
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(e, 1000);
    reg.mutex.unlock(reg.io);
    t.join();
    try testing.expectEqual(e, try w.got.?);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    try testing.expectEqual(@as(u32, 2), e.refcount.load(.acquire));
    reg.release(e);
    reg.releaseStatus(e);
    try testing.expectEqual(@as(u32, 0), e.refcount.load(.acquire));
}

test "ModelRegistry: a shutdown ends a wait on a loading or evicting entry and an unload's drain with error.Shutdown" {
    for ([_]LoadState{ .loading, .evicting }) |state| {
        var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
        defer reg.deinit();
        const e = try reg.registerStub("m", "/path/to/m", 1024);
        try reg.setDefault("m");
        e.state = state;
        var w: StartupWaiter = .{ .reg = reg };
        const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
        try testing.expect(w.stillWaiting());
        reg.beginShutdown();
        const answered = w.waitAnswered();
        if (!answered) {
            reg.mutex.lockUncancelable(reg.io);
            reg.markUnloadedLocked(e);
            reg.mutex.unlock(reg.io);
        }
        t.join();
        try testing.expect(answered);
        try expectError(error.Shutdown, w.got.?);
    }
    // The drain an unload waits in, its model held by a request a shutdown has not ended yet.
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/path/to/m", 1024);
    e.state = .evicting;
    e.refcount.store(1, .release);
    defer e.refcount.store(0, .release);
    const Drain = struct {
        fn run(r: *ModelRegistry, entry: *LoadedModel, out: *error{Shutdown}!bool) void {
            r.mutex.lockUncancelable(r.io);
            defer r.mutex.unlock(r.io);
            out.* = r.waitForRefcountZeroWithinLocked(entry, 2000);
        }
    };
    var drained: error{Shutdown}!bool = true;
    {
        const t = try std.Thread.spawn(.{}, Drain.run, .{ reg, e, &drained });
        defer {
            reg.beginShutdown();
            t.join();
        }
        var waiting: @import("test_wait.zig").Bounded = .{ .what = "the drain to wait on the entry" };
        while (reg.state_waiters.load(.acquire) == 0) try waiting.tick();
    }
    try expectError(error.Shutdown, drained);
}

test "ModelRegistry: a startup load that fails reaches the waiting request by name" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("launch", "/path/to/launch", 1024);
    try reg.setDefault("launch");
    try testing.expect(try reg.claimStartupLoad(e, 4096));
    var w: StartupWaiter = .{ .reg = reg };
    const t = try std.Thread.spawn(.{}, StartupWaiter.run, .{&w});
    try testing.expect(w.stillWaiting());
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(e, "InsufficientMemory");
    reg.mutex.unlock(reg.io);
    t.join();
    try expectError(error.InsufficientMemory, w.got.?);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    reg.releaseStatus(e);
}

test "ModelRegistry: a cold load planned while another model's load still runs keeps --max-resident-models" {
    const io = testing.io;
    const reg = try ModelRegistry.init(testing.allocator, io, null, 1, 0, null);
    defer reg.deinit();
    const a = try reg.registerStub("a", "/count-cap/a", 10);
    const b = try reg.registerStub("b", "/count-cap/b", 10);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    reg.markReadyLocked(a, 10);
    // A load of b claims it and plans: a is its victim, freed before b's load body runs.
    try testing.expect(reg.tryBeginLoadLocked(b));
    reg.reserveLoadLocked(b, 10);
    var out: [4]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked("b", &out));
    reg.finalizeEvictionLocked(a);
    // A load of a claims it while b still loads, and plans.
    try testing.expect(reg.tryBeginLoadLocked(a));
    reg.reserveLoadLocked(a, 10);
    const planned = reg.planEvictionsLocked("a", &out);
    reg.markReadyLocked(b, 10);
    if (planned != null) reg.markReadyLocked(a, 10) else reg.markUnloadedLocked(a);
    const resident = reg.countLoadedLocked();
    a.refcount.store(0, .release);
    b.refcount.store(0, .release);
    try testing.expect(resident <= reg.max_resident_models);
}

test "ModelRegistry: a refused load is unloaded, any other failure is stored, and a retrying request starts a new attempt after either" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("m", "/path/to/m", 1024);
    inline for (refusals ++ [_][]const u8{ "FileNotFound", "LoadFailed", "TrellisShardStampMismatch" }) |name| {
        var attempt = reg.beginAttempt(stub);
        reg.mutex.lockUncancelable(reg.io);
        try attempt.claimLocked();
        reg.mutex.unlock(reg.io);
        attempt.outcome = .{ .failed = @field(anyerror, name) };
        attempt.end();
        const refused = for (refusals) |r| {
            if (std.mem.eql(u8, r, name)) break true;
        } else false;
        try expectError(error.NotLoaded, reg.ensureLoadedRetrying("m"));
        try testing.expect(if (reg.ensureLoaded("m")) |_| false else |err| (err == error.NotLoaded) == refused);
        try testing.expectEqual(if (refused) LoadState.unloaded else LoadState.error_state, stub.state);
        try testing.expectEqual(refused, stub.error_name == null);
    }
    try expectError(error.TrellisShardStampMismatch, reg.ensureLoaded("m"));
}

test "ModelRegistry: a settings change that reaches loading forgets the stored failure, so the next request loads again" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const a = try reg.registerStub("a", "/path/to/a", 1024);
    const b = try reg.registerStub("b", "/path/to/b", 1024);
    const c = try reg.registerStub("c", "/path/to/c", 1024);
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(a, "SsdBudgetBelowResident");
    reg.markErrorLocked(b, "FileNotFound");
    reg.markReadyLocked(c, 1);
    reg.mutex.unlock(reg.io);

    try expectError(error.SsdBudgetBelowResident, reg.ensureLoaded("a"));
    reg.forgetLoadFailure(a);
    try expectError(error.NotLoaded, reg.ensureLoaded("a"));
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(a, "WeightBudgetExceedsMemoryBudget");
    reg.mutex.unlock(reg.io);
    try expectError(error.WeightBudgetExceedsMemoryBudget, reg.ensureLoaded("a"));
    try testing.expect(sut.LoadAttempt.isRefusal(error.WeightBudgetExceedsMemoryBudget));
    reg.forgetLoadFailure(a);
    try expectError(error.NotLoaded, reg.ensureLoaded("a"));
    try expectError(error.LoadFailed, reg.ensureLoaded("b"));
    reg.forgetLoadFailures();
    try expectError(error.NotLoaded, reg.ensureLoaded("b"));
    try testing.expectEqual(LoadState.ready, c.state);
    reg.forgetLoadFailure(c);
    try testing.expectEqual(LoadState.ready, c.state);
}

test "ModelRegistry: a folder registers once: a second id or spelling of it is refused" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const nested = try reg.registerStub("org/m", "/models/org/m", 1024);
    try expectError(error.FolderRegistered, reg.registerStub("m", "/models/org/m/", 1024));
    try expectError(error.FolderRegistered, reg.registerStub("m", "/models//org/./m", 1024));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    // A save for the model ends its stored failure; another folder's stays.
    const other = try reg.registerStub("x", "/models/x", 1024);
    reg.mutex.lockUncancelable(reg.io);
    for ([_]*LoadedModel{ nested, other }) |e| reg.markErrorLocked(e, "FileNotFound");
    reg.mutex.unlock(reg.io);
    reg.forgetLoadFailure(nested);
    try testing.expectEqual(LoadState.unloaded, nested.state);
    try testing.expectEqual(LoadState.error_state, other.state);
}

test "ModelRegistry: a setting that reaches loading saved while the model loads ends the failure that load then stores" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const one = try reg.registerStub("one", "/path/to/one", 1024);
    const all = try reg.registerStub("all", "/path/to/all", 1024);
    for ([_]*LoadedModel{ one, all }) |e| {
        // The next attempt, which fails with no save meanwhile, stores its failure again.
        for ([_]bool{ true, false }) |saved| {
            var attempt = reg.beginAttempt(e);
            reg.mutex.lockUncancelable(reg.io);
            try attempt.claimLocked();
            reg.mutex.unlock(reg.io);
            if (saved) if (e == one) reg.forgetLoadFailure(e) else reg.forgetLoadFailures();
            attempt.outcome = .{ .failed = error.FileNotFound };
            attempt.end();
            try expectError(if (saved) error.NotLoaded else error.LoadFailed, reg.ensureLoaded(e.id));
            try testing.expectEqual(@as(u32, 0), e.refcount.load(.acquire));
        }
    }
}

test "ModelRegistry: memory-refused loads keep their identity, other failures expose their name" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("krea", "/path/to/krea", 1024);

    // #144: a memory-preflight refusal must not collapse into the generic
    // "Model load failed" 500 — it maps back to the memory error so the HTTP
    // layer can answer with a named 503.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "InsufficientMemory");
    reg.mutex.unlock(reg.io);
    try expectError(error.InsufficientMemory, reg.ensureLoaded("krea"));

    // Any other failure stays LoadFailed, with the stored name readable for
    // the "Model load failed: <name>" message.
    reg.mutex.lockUncancelable(reg.io);
    reg.markErrorLocked(stub, "FileNotFound");
    reg.mutex.unlock(reg.io);
    try expectError(error.LoadFailed, reg.ensureLoaded("krea"));
    try testing.expectEqualStrings("FileNotFound", stub.error_name.?);
}

test "ModelRegistry: pickLruEvictable orders by last_used_ns, ignores refcounted" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    const a = try makeReadyStub(reg, "a", 100);
    const b = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);

    // Touch order: a (oldest via init), then b, then c (most recent).
    // markReadyLocked already bumped lru_clock in registration order, but
    // be explicit by re-releasing each so last_used_ns reflects test intent.
    _ = a;
    _ = b;
    _ = c;
    const aa = try reg.ensureLoaded("a");
    reg.release(aa); // a now newest
    const bb = try reg.ensureLoaded("b");
    reg.release(bb); // b now newest, a oldest
    const cc = try reg.ensureLoaded("c");
    reg.release(cc); // c now newest, a oldest

    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("").?;
        try testing.expectEqualStrings("a", lru.id);
    }

    // Hold a refcount on `a` — eviction should now skip it and pick `b`.
    const held = try reg.ensureLoaded("a");
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("").?;
        try testing.expectEqualStrings("b", lru.id);
    }
    reg.release(held);

    // Exclude `a` explicitly — pick `b` even with `a` released.
    {
        reg.mutex.lockUncancelable(reg.io);
        defer reg.mutex.unlock(reg.io);
        const lru = reg.pickLruEvictable("a").?;
        try testing.expectEqualStrings("b", lru.id);
    }
}

test "ModelRegistry: snapshot places default first then most-recent" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 200);
    const c = try makeReadyStub(reg, "c", 300);
    try reg.setDefault("b");

    // Touch c last so it floats to the top of non-default entries.
    const cc = try reg.ensureLoaded("c");
    reg.release(cc);
    _ = c;

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 3), snap.len);
    try testing.expectEqualStrings("b", snap[0].id); // default first
    try testing.expectEqualStrings("c", snap[1].id); // most-recent of rest
    try testing.expectEqualStrings("a", snap[2].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqual(@as(u64, 200), snap[0].bytes_resident);
    try testing.expectEqualStrings("ready", snap[0].state);
}

test "ModelRegistry: snapshot reports unloaded entries" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();

    _ = try reg.registerStub("ghost", "/path/ghost", 4096);
    _ = try makeReadyStub(reg, "live", 1024);
    try reg.setDefault("live");

    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);

    try testing.expectEqual(@as(usize, 2), snap.len);
    try testing.expectEqualStrings("live", snap[0].id);
    try testing.expect(snap[0].loaded);
    try testing.expectEqualStrings("ghost", snap[1].id);
    try testing.expect(!snap[1].loaded);
    try testing.expectEqualStrings("unloaded", snap[1].state);
    try testing.expectEqual(@as(?u64, 4096), snap[1].bytes_on_disk);
}

test "ModelRegistry: markReadyLocked sums resident bytes" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 100);
    _ = try makeReadyStub(reg, "b", 250);
    try testing.expectEqual(@as(u64, 350), reg.current_resident_bytes);
}

test "ModelRegistry: peek does not refcount" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const lm = try makeReadyStub(reg, "foo", 1024);
    const peeked = reg.peek("foo").?;
    try testing.expect(lm == peeked);
    try testing.expectEqual(@as(u32, 0), lm.refcount.load(.acquire));
    try testing.expect(reg.peek("nope") == null);
}

/// Attach a decode-capable tokenizer whose vocabulary is `tokens` (id → piece)
/// to `lm`, the way the real loader hands ownership to the entry.
fn attachTestTokenizer(lm: *LoadedModel, tokens: []const struct { u32, []const u8 }) !void {
    const tok = try lm.allocator.create(Tokenizer);
    tok.* = Tokenizer.initEmpty(lm.allocator);
    for (tokens) |t| try tok.addTestIdToToken(t[0], t[1]);
    lm.tokenizer = tok;
}

test "grammar token-byte table is per MODEL, never a process-wide singleton" {
    // Two resident models, two vocabularies, the SAME ids meaning different
    // bytes. A table built for one and handed to the other maps every id to
    // the wrong bytes, so the JSON grammar mask allows tokens whose real
    // bytes are off-schema — live 2026-08-11, one model served under another's
    // table answered a `json_object` request with "## Attributes".
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();

    const a = try makeReadyStub(reg, "model-a", 1024);
    try attachTestTokenizer(a, &.{ .{ 0, "{" }, .{ 1, "##" } });
    const b = try makeReadyStub(reg, "model-b", 1024);
    try attachTestTokenizer(b, &.{ .{ 0, "##" }, .{ 1, "{" } });

    const tb_a = try a.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("{", tb_a.bytesSlice()[0].?);
    try testing.expectEqualStrings("##", tb_a.bytesSlice()[1].?);

    const tb_b = try b.grammarTokenBytes(testing.allocator, io);
    try testing.expectEqualStrings("##", tb_b.bytesSlice()[0].?);
    try testing.expectEqualStrings("{", tb_b.bytesSlice()[1].?);

    // Cached per entry: a second call hands back the same table, not a rebuild.
    try testing.expectEqual(tb_b, try b.grammarTokenBytes(testing.allocator, io));
}

// ── Eviction planner + reservation accounting (oversubscription fix) ──
//
// These pin the invariant that prevented the Metal-OOM crash: a cold load
// reserves its estimate so a concurrent load sees the pending allocation, and
// the planner evicts enough LRU victims to fit (multi-victim) or fails cleanly
// (→ 503) rather than loading anyway and oversubscribing GPU memory.

/// Claim `.loading` + reserve `estimate` for a fresh stub, the way the
/// scheduler's ensureLoaded slow path does. Returns the loading entry.
fn beginLoad(reg: *ModelRegistry, id: []const u8, estimate: u64) !*LoadedModel {
    const stub = try reg.registerStub(id, id, estimate);
    reg.mutex.lockUncancelable(reg.io);
    defer reg.mutex.unlock(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    reg.reserveLoadLocked(stub, estimate);
    return stub;
}

test "planEvictions: evicts one LRU victim to fit the memory budget" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40); // oldest
    _ = try makeReadyStub(reg, "b", 40);
    try testing.expectEqual(@as(u64, 80), reg.current_resident_bytes);

    const c = try beginLoad(reg, "c", 40); // 80 + 40 = 120 > 100 → must evict
    try testing.expectEqual(@as(u64, 40), reg.reserved_bytes);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(c.id, &buf).?;
    try testing.expectEqual(@as(usize, 1), n);
    try testing.expectEqualStrings("a", buf[0].id); // LRU victim
    try testing.expectEqual(LoadState.evicting, buf[0].state);
}

test "a load's claimant holds its reference through markReady, so another load cannot evict the model" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    const a = try beginLoad(reg, "a", 40);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    reg.markReadyLocked(a, 40);
    try testing.expectEqual(@as(?*LoadedModel, null), reg.pickLruEvictable("b"));
    a.refcount.store(0, .release);
}

test "planEvictions: multi-victim — evicts as many as needed to fit" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 40);
    _ = try makeReadyStub(reg, "b", 40);
    _ = try makeReadyStub(reg, "c", 40); // current = 120 (budget shrank under us)

    const d = try beginLoad(reg, "d", 40); // need to free 2×40 to fit 40 in 100
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    const n = reg.planEvictionsLocked(d.id, &buf).?;
    try testing.expectEqual(@as(usize, 2), n); // a and b (the two oldest)
}

test "planEvictions: returns null and rolls back when every victim is pinned" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    const a = try makeReadyStub(reg, "a", 80);
    _ = a.refcount.fetchAdd(1, .acq_rel); // pinned by an in-flight request

    const b = try beginLoad(reg, "b", 80); // 80 + 80 = 160 > 100 → must evict a
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    const plan = reg.planEvictionsLocked(b.id, &buf);
    try testing.expectEqual(@as(?usize, null), plan); // can't evict the pinned victim
    try testing.expectEqual(LoadState.ready, a.state); // rolled back, not left .evicting
    // Scheduler then rolls back the load → releases the reservation.
    reg.markUnloadedLocked(b);
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    a.refcount.store(0, .release);
}

test "planEvictions: the auto memory cap bounds co-residence; a model alone past it is the load preflight's call" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    _ = try makeReadyStub(reg, "a", 40);
    const big = try beginLoad(reg, "big", 120); // over the cap even alone
    reg.mutex.lockUncancelable(io);
    var buf: [16]*LoadedModel = undefined;
    // Every other model goes first, then the sole load proceeds to its own preflight.
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(big.id, &buf));
    try testing.expectEqualStrings("a", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
    // A pinned model stays resident, so the load would co-reside past the cap: refused.
    _ = buf[0].refcount.fetchAdd(1, .acq_rel);
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(big.id, &buf));
    _ = buf[0].refcount.fetchSub(1, .acq_rel);
    // An explicit cap binds a sole model too.
    reg.mem_cap_binds_alone = true;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(big.id, &buf));
    reg.markUnloadedLocked(big);
    reg.mutex.unlock(io);
}

test "planEvictions: under the auto cap a load is not alone while another load's reservation is in flight" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    const first = try beginLoad(reg, "first", 60); // reserved, not yet resident
    const second = try beginLoad(reg, "second", 120);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(second.id, &buf));
    reg.markUnloadedLocked(first);
    // With the other reservation gone, the same load is alone and passes to its preflight.
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(second.id, &buf));
    reg.markUnloadedLocked(second);
}

test "reservation: concurrent in-flight load is visible in the budget gate" {
    // The crash's core: load #2's gate must SEE load #1's pending bytes, even
    // though #1 hasn't reached markReady. With both reserved, the gate trips.
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    _ = try beginLoad(reg, "a", 60); // in-flight, not yet ready: reserved=60
    _ = try beginLoad(reg, "b", 60); // in-flight too: reserved=120
    try testing.expectEqual(@as(u64, 120), reg.reserved_bytes);
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
    // A third load sees reserved=120 (+its own) → over the 100 budget, and with
    // no `.ready` victim to evict, the plan fails (→ 503) instead of loading.
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf));
}

/// A resident model on the ledger as a Cooler load leaves it: its bill reserved, its budget the room beside it.
const LedgerStub = struct {
    entry: *LoadedModel,
    ledger: *@import("billing/ledger.zig").Ledger,

    fn make(reg: *ModelRegistry, id: []const u8, bill: u64, budget: u64) !LedgerStub {
        const lm = try makeReadyStub(reg, id, bill);
        const config = try testing.allocator.create(ModelConfig);
        config.* = .{};
        const l = try testing.allocator.create(@import("billing/ledger.zig").Ledger);
        l.* = .{};
        l.setBudget(budget);
        try l.reserve(.weights, bill, null);
        l.holdWhole(bill);
        config.static_ledger = l;
        lm.config = config;
        return .{ .entry = lm, .ledger = l };
    }

    /// The entry's config and ledger are the test's, not the registry's.
    fn release(self: LedgerStub) void {
        self.ledger.letGo();
        testing.allocator.destroy(self.ledger);
        testing.allocator.destroy(self.entry.config.?);
        self.entry.config = null;
    }
};

test "planEvictions: a resident ledger load counts at its budget, the number the fit reads, so a cap that holds both bills still evicts it" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    const resident = try LedgerStub.make(reg, "ledger", 50, 1000);
    defer resident.release();
    const c = try beginLoad(reg, "c", 60); // 50 + 60 fits the 200 cap on bills; the 1000 budget beside it does not
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(c.id, &buf));
    try testing.expectEqualStrings("ledger", buf[0].id);
}

test "planEvictions: a resident ledger load in use is no victim, so a load beside it is refused" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    const resident = try LedgerStub.make(reg, "ledger", 50, 1000);
    defer resident.release();
    _ = resident.entry.refcount.fetchAdd(1, .acq_rel);
    defer _ = resident.entry.refcount.fetchSub(1, .acq_rel);
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, null), reg.planEvictionsLocked(c.id, &buf));
}

test "planEvictions: a resident model off the ledger plans as its bytes, beside a load of any kind" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 200, null);
    defer reg.deinit();
    _ = try makeReadyStub(reg, "a", 50);
    _ = try makeReadyStub(reg, "b", 50);
    const c = try beginLoad(reg, "c", 60);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(c.id, &buf));
}

test "planEvictions: auto 80% cap co-resides ledger pairs under static ceiling, evicts overflowing ledger/mixed pairs, and enforces loadsAlone across all models" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // 96-unit auto 80% working-set cap + 120-unit static ceiling (mirrors 128 GB Mac).
    var reg = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = 120;

    // 1. Co-residing ledger pair: Qwen (bill 50, budget 120, floor 60) + incoming peer (58) = 118 <= 120 static ceiling
    //    (even though 118 > 96 auto cap) -> 0 evictions!
    const qwen = try LedgerStub.make(reg, "qwen", 50, 120);
    defer qwen.release();
    qwen.ledger.sealFloor(50, 262_144, 262_144, 60);

    const peer = try reg.registerStub("peer", "/tmp/peer", 58);
    reg.mutex.lockUncancelable(io);
    try testing.expect(reg.tryBeginLoadLocked(peer));
    reg.reserveLoadWithLedgerLocked(peer, 58, true);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(peer.id, &buf));

    // Count cap (`max_resident_models = 1`) STILL applies to ledger loads and evicts LRU `qwen`.
    reg.max_resident_models = 1;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(peer.id, &buf));
    try testing.expectEqualStrings("qwen", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
    reg.max_resident_models = 4;
    reg.markUnloadedLocked(peer);
    reg.mutex.unlock(io);

    // 2. Overflowing ledger -> ledger switch: idle 100-unit floor DS4.1 + incoming 50-unit Qwen = 150 > 120 -> evicts DS4.1!
    {
        var reg2 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg2.deinit();
        reg2.mem_cap_binds_alone = false;
        reg2.static_ceiling_bytes = 120;
        const ds41 = try LedgerStub.make(reg2, "ds41", 90, 120);
        defer ds41.release();
        ds41.ledger.sealFloor(90, 131_072, 131_072, 100);
        const q_in = try reg2.registerStub("qwen_in", "/tmp/qwen_in", 50);
        reg2.mutex.lockUncancelable(io);
        defer reg2.mutex.unlock(io);
        try testing.expect(reg2.tryBeginLoadLocked(q_in));
        reg2.reserveLoadWithLedgerLocked(q_in, 50, true);
        try testing.expectEqual(@as(?usize, 1), reg2.planEvictionsLocked(q_in.id, &buf));
        try testing.expectEqualStrings("ds41", buf[0].id);
        reg2.unmarkEvictingLocked(buf[0]);
        reg2.markUnloadedLocked(q_in);
    }

    // 3. Mixed Ledger <-> MLX exceeding static ceiling: evicts idle resident model in both directions.
    {
        var reg3 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg3.deinit();
        reg3.mem_cap_binds_alone = false;
        reg3.static_ceiling_bytes = 120;
        const ds = try LedgerStub.make(reg3, "ds", 80, 120);
        defer ds.release();
        ds.ledger.sealFloor(80, 131_072, 131_072, 90);
        const mlx_in = try reg3.registerStub("mlx_in", "/tmp/mlx_in", 40);
        reg3.mutex.lockUncancelable(io);
        try testing.expect(reg3.tryBeginLoadLocked(mlx_in));
        reg3.reserveLoadWithLedgerLocked(mlx_in, 40, false); // 90 + 40 = 130 > 120
        try testing.expectEqual(@as(?usize, 1), reg3.planEvictionsLocked(mlx_in.id, &buf));
        try testing.expectEqualStrings("ds", buf[0].id);
        reg3.unmarkEvictingLocked(buf[0]);
        reg3.markUnloadedLocked(mlx_in);
        reg3.mutex.unlock(io);
    }
    {
        var reg3b = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg3b.deinit();
        reg3b.mem_cap_binds_alone = false;
        reg3b.static_ceiling_bytes = 120;
        _ = try makeReadyStub(reg3b, "mlx_idle", 70);
        const led_in = try reg3b.registerStub("led_in", "/tmp/led_in", 60);
        reg3b.mutex.lockUncancelable(io);
        defer reg3b.mutex.unlock(io);
        try testing.expect(reg3b.tryBeginLoadLocked(led_in));
        reg3b.reserveLoadWithLedgerLocked(led_in, 60, true); // 70 + 60 = 130 > 120
        try testing.expectEqual(@as(?usize, 1), reg3b.planEvictionsLocked(led_in.id, &buf));
        try testing.expectEqualStrings("mlx_idle", buf[0].id);
        reg3b.unmarkEvictingLocked(buf[0]);
        reg3b.markUnloadedLocked(led_in);
    }

    // 4. `loadsAloneLocked` with idle 50-unit ledger model + incoming 100-unit (>96 auto cap) MLX model:
    //    MUST evict idle ledger model first, then admit MLX alone; if ledger model is pinned, MUST refuse (null)!
    {
        var reg4 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg4.deinit();
        reg4.mem_cap_binds_alone = false;
        reg4.static_ceiling_bytes = 120;
        const led = try LedgerStub.make(reg4, "led50", 50, 120);
        defer led.release();
        led.ledger.sealFloor(50, 262_144, 262_144, 60);
        const big_mlx = try reg4.registerStub("big_mlx", "/tmp/big_mlx", 100);
        reg4.mutex.lockUncancelable(io);
        defer reg4.mutex.unlock(io);
        try testing.expect(reg4.tryBeginLoadLocked(big_mlx));
        reg4.reserveLoadWithLedgerLocked(big_mlx, 100, false);
        try testing.expectEqual(@as(?usize, 1), reg4.planEvictionsLocked(big_mlx.id, &buf));
        try testing.expectEqualStrings("led50", buf[0].id);
        reg4.unmarkEvictingLocked(buf[0]);
        // Pin `led50` -> `big_mlx` is NOT alone, so MUST return null (no silent bypass!).
        _ = led.entry.refcount.fetchAdd(1, .acq_rel);
        try testing.expectEqual(@as(?usize, null), reg4.planEvictionsLocked(big_mlx.id, &buf));
        _ = led.entry.refcount.fetchSub(1, .acq_rel);
        reg4.markUnloadedLocked(big_mlx);
    }

    // 5. `.evicting` off-ledger model still counts in `nonLedgerBytesLocked` until finalized.
    {
        var reg5 = try ModelRegistry.init(testing.allocator, io, null, 4, 96, null);
        defer reg5.deinit();
        reg5.mem_cap_binds_alone = false;
        reg5.static_ceiling_bytes = 120;
        const evicting_mlx = try makeReadyStub(reg5, "evicting_mlx", 60);
        const incoming_mlx = try reg5.registerStub("incoming_mlx", "/tmp/incoming_mlx", 50);
        reg5.mutex.lockUncancelable(io);
        defer reg5.mutex.unlock(io);
        reg5.markEvictingLocked(evicting_mlx);
        try testing.expect(reg5.tryBeginLoadLocked(incoming_mlx));
        reg5.reserveLoadWithLedgerLocked(incoming_mlx, 50, false);
        // 60 (.evicting non-ledger) + 50 (incoming non-ledger) = 110 > 96 auto cap and not alone -> refused.
        try testing.expectEqual(@as(?usize, null), reg5.planEvictionsLocked(incoming_mlx.id, &buf));
        reg5.unmarkEvictingLocked(evicting_mlx);
        reg5.markUnloadedLocked(incoming_mlx);
    }
}

test "planEvictions: explicit --max-resident-mem (mem_cap_binds_alone=true) uses post-cede floor even when parked > 0" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Explicit 120-unit cap: donor Qwen has bill=50, budget=121, floor=60 (cedable=61); incoming peer needs 58.
    // Post-cede projected = 50 + postCedeUnseen(10) + 58 = 118 <= 120 -> MUST NOT evict Qwen!
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 120, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;

    const qwen = try LedgerStub.make(reg, "qwen", 50, 121);
    defer qwen.release();
    qwen.ledger.sealFloor(50, 262_144, 262_144, 60);

    // Confirm cedable helper & donor collection.
    try testing.expectEqual(@as(u64, 61), reg.cedableLedgerBytes("peer"));
    try testing.expectEqual(@as(u64, 0), reg.cedableLedgerBytes("qwen"));
    var donors_buf: [8]*LoadedModel = undefined;
    const donors = reg.collectLedgerDonors("peer", &donors_buf);
    try testing.expectEqual(@as(usize, 1), donors.len);
    try testing.expectEqualStrings("qwen", donors[0].id);

    const peer = try reg.registerStub("peer", "/tmp/peer", 58);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    try testing.expect(reg.tryBeginLoadLocked(peer));
    reg.reserveLoadWithLedgerLocked(peer, 58, true);
    var buf: [16]*LoadedModel = undefined;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(peer.id, &buf));

    // Park 10 units on Qwen (`total = 60`, `parked = 10`): `postCedeUnseen` MUST stay 10 (NOT drop to 0!),
    // so under explicit `--max-resident-mem 110`, projected is 50 + 10 + 58 = 118 > 110 -> MUST evict Qwen!
    try qwen.ledger.reserve(.parked, 10, null);
    qwen.ledger.publish();
    try testing.expectEqual(@as(u64, 10), ledgerUnseenOf(qwen.entry));
    reg.max_resident_mem = 110;
    try testing.expectEqual(@as(?usize, 1), reg.planEvictionsLocked(peer.id, &buf));
    try testing.expectEqualStrings("qwen", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);

    // At explicit cap 118 (`== floor 60 + incoming 58`), Qwen fits with 0 evictions even with parked = 10.
    reg.max_resident_mem = 118;
    try testing.expectEqual(@as(?usize, 0), reg.planEvictionsLocked(peer.id, &buf));
    qwen.ledger.release(.parked, 10);
    qwen.ledger.publish();
    reg.markUnloadedLocked(peer);
}

test "previewLoadLocked: dry-run predicts donor cede, parked flush, unload, and pinned refusal without mutating state" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 180, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = 220;

    // Donor A: bill 55, budget 215, floor 65, parked 15 -> committed 70, cedable_now 145, cedable_after_parked 150.
    const donor_a = try LedgerStub.make(reg, "model_a", 55, 215);
    defer donor_a.release();
    donor_a.ledger.sealFloor(55, 131_072, 131_072, 65);
    try donor_a.ledger.reserve(.parked, 15, null);
    donor_a.ledger.publish();

    const target_b = try reg.registerStub("model_b", "/preview/model_b", 80);

    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);

    var unload_buf: [8]*LoadedModel = undefined;
    var cede_buf: [8]ModelRegistry.PreviewDonor = undefined;
    var pinned_buf: [8]*LoadedModel = undefined;

    // 1. Already ready target reports already_loaded = true.
    const ready_p = reg.previewLoadLocked(donor_a.entry, 55, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(ready_p.already_loaded and ready_p.fits);
    try testing.expectEqual(@as(usize, 0), ready_p.unload_len);
    try testing.expectEqual(@as(usize, 0), ready_p.cede_len);

    // 2. Co-residence with idle-only cede (80 incoming -> 215 + 80 - 220 = 75 <= 145 idle room).
    const p_idle = reg.previewLoadLocked(target_b, 80, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_idle.fits and !p_idle.already_loaded);
    try testing.expectEqual(@as(usize, 0), p_idle.unload_len);
    try testing.expectEqual(@as(usize, 1), p_idle.cede_len);
    try testing.expectEqualStrings("model_a", cede_buf[0].entry.id);
    try testing.expectEqual(@as(u64, 75), cede_buf[0].idle_bytes);
    try testing.expectEqual(@as(u64, 0), cede_buf[0].parked_bytes);
    try testing.expectEqual(@as(u64, 140), cede_buf[0].budget_after);

    // 3. Co-residence requiring parked-state flush (152 incoming -> 215 + 152 - 220 = 147: 145 idle + 2 parked).
    const p_park = reg.previewLoadLocked(target_b, 152, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_park.fits);
    try testing.expectEqual(@as(usize, 0), p_park.unload_len);
    try testing.expectEqual(@as(usize, 1), p_park.cede_len);
    try testing.expectEqual(@as(u64, 145), p_park.idle_cede_bytes);
    try testing.expectEqual(@as(u64, 2), p_park.parked_cede_bytes);

    // 4. Overflowing floor requires unloading donor_a (160 incoming -> 65 + 160 = 225 > 220).
    const p_evict = reg.previewLoadLocked(target_b, 160, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(p_evict.fits);
    try testing.expectEqual(@as(usize, 1), p_evict.unload_len);
    try testing.expectEqualStrings("model_a", unload_buf[0].id);
    try testing.expectEqual(@as(usize, 0), p_evict.cede_len);

    // 5. Pinned donor_a blocks unloading -> refuses with memory_cap and lists donor_a in pinned.
    _ = donor_a.entry.refcount.fetchAdd(1, .acq_rel);
    defer _ = donor_a.entry.refcount.fetchSub(1, .acq_rel);
    const p_pin = reg.previewLoadLocked(target_b, 160, true, 0, &unload_buf, &cede_buf, &pinned_buf);
    try testing.expect(!p_pin.fits);
    try testing.expectEqual(@as(?residency_policy.RefusalReason, .memory_cap), p_pin.refusal_reason);
    try testing.expectEqual(@as(usize, 1), p_pin.pinned_len);
    try testing.expectEqualStrings("model_a", pinned_buf[0].id);

    // 6. Strict zero-mutation invariant: target stays unloaded, donor stays ready with untouched budget & parked.
    try testing.expectEqual(LoadState.unloaded, target_b.state);
    try testing.expectEqual(LoadState.ready, donor_a.entry.state);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes);
    try testing.expectEqual(@as(u64, 215), donor_a.ledger.budget());
    try testing.expectEqual(@as(u64, 15), donor_a.ledger.of(.parked));
}

test "reservation: released back to zero on markReady / markUnloaded" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 0, null);
    defer reg.deinit();
    const a = try beginLoad(reg, "a", 500);
    try testing.expectEqual(@as(u64, 500), reg.reserved_bytes);
    reg.mutex.lockUncancelable(io);
    reg.markReadyLocked(a, 480); // actual differs from estimate
    reg.mutex.unlock(io);
    try testing.expectEqual(@as(u64, 0), reg.reserved_bytes); // reservation cleared
    try testing.expectEqual(@as(u64, 480), reg.current_resident_bytes); // actual counted
    try testing.expectEqual(@as(u64, 0), a.load_estimate);
}

test "ModelRegistry: first chat-capable ready load becomes the default on a headless server" {
    // gen-first→chat-later hole (live 2026-07-05): a server started headless
    // (no --model) has no default, so requests addressing the "sushi"
    // alias 503 with no_model even after the user loads a chat model via
    // /v1/load-model. The FIRST chat-capable load is promoted; an existing default is never stolen.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();

    // The first chat-capable load IS promoted...
    const chat = try reg.registerStub("dsv", "/m/dsv", 64);
    var chat_cfg = model_mod.ModelConfig{};
    chat_cfg.model_type = "deepseek_v41";
    chat.config = &chat_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("dsv", reg.default_id);

    // ...and the alias resolves to it now.
    const via_alias = try reg.ensureLoaded("sushi");
    try testing.expectEqual(chat, via_alias);
    reg.release(via_alias);

    // A promoted default follows the latest chat load...
    const chat2 = try reg.registerStub("qwen", "/m/qwen", 64);
    var chat2_cfg = model_mod.ModelConfig{};
    chat2_cfg.model_type = "qwen4_exp";
    chat2.config = &chat2_cfg;
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("qwen", reg.default_id);

    // ...but an explicit default is never stolen.
    try reg.setDefault("dsv");
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(chat2, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("dsv", reg.default_id);

    // The configs are STACK-allocated test doubles — detach them before
    // registry deinit tries to free entry-owned configs.
    chat.config = null;
    chat2.config = null;
}

test "ModelRegistry: an explicit default whose model was unloaded no longer pins the alias: the next chat load takes it" {
    // Live 2026-11-26: sushibar's Load made one pack the explicit default, it was unloaded for another pack's
    // load, and every "sushi" request then loaded the unloaded default beside the model the user had loaded.
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    var cfg_a = model_mod.ModelConfig{};
    cfg_a.model_type = "qwen4_exp";
    var cfg_b = model_mod.ModelConfig{};
    cfg_b.model_type = "qwen4_exp";
    const a = try reg.registerStub("small", "/m/small", 64);
    a.config = &cfg_a;
    const b = try reg.registerStub("large", "/m/large", 64);
    b.config = &cfg_b;
    defer {
        a.config = null;
        b.config = null;
    }
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(a, 64);
    reg.mutex.unlock(reg.io);
    try reg.setDefault("small");

    // The explicit default holds while its model is loaded...
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("small", reg.default_id);

    // ...and once it is unloaded, the next chat-capable load is the default the alias resolves to.
    reg.mutex.lockUncancelable(reg.io);
    reg.finalizeEvictionLocked(a);
    reg.finalizeEvictionLocked(b);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("large", reg.default_id);
    const via_alias = try reg.ensureLoaded("sushi");
    try testing.expectEqual(b, via_alias);
    reg.release(via_alias);
}

test "ModelRegistry: an explicit default reloaded after an unload pins the alias again; a promoted one keeps following the latest load" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer reg.deinit();
    var cfg_a = model_mod.ModelConfig{};
    cfg_a.model_type = "qwen4_exp";
    var cfg_b = model_mod.ModelConfig{};
    cfg_b.model_type = "qwen4_exp";
    const a = try reg.registerStub("small", "/m/small", 64);
    a.config = &cfg_a;
    const b = try reg.registerStub("large", "/m/large", 64);
    b.config = &cfg_b;
    defer {
        a.config = null;
        b.config = null;
    }
    reg.mutex.lockUncancelable(reg.io);
    reg.markReadyLocked(a, 64);
    reg.mutex.unlock(reg.io);
    try reg.setDefault("small");

    // Unloaded, then loaded again before any other load takes the alias: the explicit default pins it as it did before.
    reg.mutex.lockUncancelable(reg.io);
    reg.finalizeEvictionLocked(a);
    reg.markReadyLocked(a, 64);
    reg.markReadyLocked(b, 64);
    reg.mutex.unlock(reg.io);
    try testing.expectEqualStrings("small", reg.default_id);

    // A default promoted from a load follows the latest load, also after it left and came back.
    var headless = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 8, 0, null);
    defer headless.deinit();
    const c = try headless.registerStub("first", "/m/first", 64);
    c.config = &cfg_a;
    const d = try headless.registerStub("second", "/m/second", 64);
    d.config = &cfg_b;
    defer {
        c.config = null;
        d.config = null;
    }
    headless.mutex.lockUncancelable(headless.io);
    headless.markReadyLocked(c, 64);
    headless.finalizeEvictionLocked(c);
    headless.markReadyLocked(c, 64);
    headless.markReadyLocked(d, 64);
    headless.mutex.unlock(headless.io);
    try testing.expectEqualStrings("second", headless.default_id);
}

/// Rescan tests never read the user's own settings file, whose models folder would join the roots.
const no_settings = "/nonexistent/sushi-test/model-settings.json";

test "ModelRegistry: rescan roots: the settings file's models directory is walked even on a --model-only server" {
    var buf: [9][]const u8 = undefined;
    const only_file = rootsWithFileDir(&buf, &.{}, false, "/models");
    try testing.expectEqual(@as(usize, 1), only_file.len);
    try testing.expectEqualStrings("/models", only_file[0]);
    try testing.expectEqual(@as(usize, 0), rootsWithFileDir(&buf, &.{}, false, null).len);

    const boot = [_][]const u8{"/boot"};
    const both = rootsWithFileDir(&buf, &boot, false, "/models");
    try testing.expectEqual(@as(usize, 2), both.len);
    try testing.expectEqual(@as(usize, 1), rootsWithFileDir(&buf, &boot, true, "/models").len);
    try testing.expectEqual(@as(usize, 1), rootsWithFileDir(&buf, &boot, false, "/boot").len);
}

test "ModelRegistry: a rescan drops a model whose folder is gone, keeps one a load holds, and finds it again when it returns" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    for ([_][]const u8{ "org/kept", "org/gone", "org/held", "org/unconfigured" }) |dir| {
        try tmp.dir.createDirPath(io, dir);
        var cb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/config.json", .{dir}), .data = "{\"model_type\":\"qwen4_exp\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    // A held entry (a request's reference) is never dropped under it, whatever its folder does.
    const held = reg.peek("org/held") orelse return error.TestExpectedResult;
    _ = held.refcount.fetchAdd(1, .seq_cst);
    defer _ = held.refcount.fetchSub(1, .seq_cst);

    try tmp.dir.deleteTree(io, "org/gone");
    try tmp.dir.deleteTree(io, "org/held");
    try tmp.dir.deleteFile(io, "org/unconfigured/config.json");
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 2 }, try reg.rescanWithSettings(no_settings));
    try testing.expect(reg.peek("org/gone") == null);
    try testing.expect(reg.peek("org/unconfigured") == null);
    try testing.expect(reg.peek("org/kept") != null);
    try testing.expect(reg.peek("org/held") != null);
    const listed = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(listed);
    for (listed) |m| try testing.expect(!std.mem.eql(u8, m.id, "org/gone"));
    try expectError(error.UnknownModelId, reg.resolveEntry("org/gone"));

    // The folder comes back: the next rescan lists it again.
    try tmp.dir.createDirPath(io, "org/gone");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/gone/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/gone/model.safetensors", .data = "0123" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 1, .removed = 0 }, try reg.rescanWithSettings(no_settings));
    try testing.expect(reg.peek("org/gone") != null);
}

test "ModelRegistry: rescan absorbs newly downloaded dirs as stubs (add-only, idempotent)" {
    try test_note.needArchs(&.{ "qwen4", "dsv41" });
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    // One model present at boot.
    try tmp.dir.createDirPath(io, "org/first");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    try testing.expect(reg.peek("org/first") != null);

    // A second model lands on disk AFTER boot (the Model Browser download).
    try tmp.dir.createDirPath(io, "org/second");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/second/model.safetensors", .data = "0123" });

    try testing.expectEqual(@as(u32, 1), (try reg.rescanWithSettings(no_settings)).added);
    const stub = reg.peek("org/second") orelse return error.TestExpectedResult;
    try testing.expectEqualStrings("deepseek_v41", stub.archHint());
    try testing.expectEqual(LoadState.unloaded, stub.state);
    // Idempotent: nothing new on disk, nothing added, the boot entry untouched.
    try testing.expectEqual(@as(u32, 0), (try reg.rescanWithSettings(no_settings)).added);
    try testing.expect(reg.peek("org/first") != null);
}

test "ModelRegistry: a --model-only server lists the pack it downloaded outside every root it walks, and nothing beside it" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    for ([_][]const u8{ "beamster/Got-Sushi-1bpw", "beamster/Other-Sushi-1bpw" }) |d| {
        try tmp.dir.createDirPath(io, d);
        var p: [256]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/config.json", .{d}), .data = "{\"model_type\":\"qwen4_exp\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&p, "{s}/model.safetensors", .{d}), .data = "0123" });
    }
    const got = try std.fmt.allocPrint(testing.allocator, "{s}/beamster/Got-Sushi-1bpw", .{root});
    defer testing.allocator.free(got);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    try testing.expectEqual(@as(u32, 1), try reg.absorbDownloadWithSettings(no_settings, got));
    try testing.expectEqualStrings("qwen4_exp", (reg.peekByPath(got) orelse return error.TestExpectedResult).archHint());
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(@as(u32, 0), try reg.absorbDownloadWithSettings(no_settings, got));
}

test "ModelRegistry: rescan reads the settings file the registry names instead of the home one" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    try tmp.dir.createDirPath(io, "models/org/m");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/m/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/m/model.safetensors", .data = "0123" });
    const settings_json = try std.fmt.allocPrint(testing.allocator, "{{\"server\":{{\"models_dir\":\"{s}/models\"}}}}", .{root});
    defer testing.allocator.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = settings_json });
    const settings = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{root});
    defer testing.allocator.free(settings);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    reg.settings_path = settings;
    try testing.expectEqual(@as(u32, 1), (try reg.rescan()).added);
    try testing.expect(reg.peek("org/m") != null);
    reg.settings_path = no_settings;
    try testing.expectEqual(@as(u32, 0), (try reg.rescan()).added);
}

test "ModelRegistry: rescan under a models root never absorbs tiny-models, test-fixtures or dot folders" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "org/first");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/first/model.safetensors", .data = "x" });
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();

    try model_discovery.writeLoadablePackStub(io, tmp.dir, "tiny-models/x");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "test-fixtures/z");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, ".hidden/y");
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "org/second");

    try testing.expectEqual(@as(u32, 1), (try reg.rescanWithSettings(no_settings)).added);
    try testing.expect(reg.peek("org/second") != null);
    try testing.expect(reg.peek("x") == null);
    try testing.expect(reg.peek("tiny-models/x") == null);
    try testing.expect(reg.peek("z") == null);
    try testing.expect(reg.peek("test-fixtures/z") == null);
    try testing.expect(reg.peek("y") == null);
}

test "ModelRegistry: a finished download that refreshes a failed entry ends its failure, and an attempt that read the old files stores none" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root});
    const e = reg.peek(try reg.registerByPath(io, path)) orelse return error.PartialPackNotListed;
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(e, "FileNotFound");
    reg.mutex.unlock(io);
    // A request's files read starts on the partial pack, then the pull finishes.
    var attempt = reg.beginAttempt(e);
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), path);
    try testing.expectEqual(LoadState.unloaded, e.state);
    try testing.expectEqual(attempt.settings_gen + 1, e.settings_gen);
    attempt.outcome = .{ .failed = error.FileNotFound };
    attempt.end();
    try testing.expectEqual(LoadState.unloaded, e.state);
    try testing.expectEqual(@as(?[]const u8, null), e.error_name);
}

test "upstream bugfix: ModelRegistry: rescan clears a failed load so the completed dir can load again" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &root_buf);
    const root = root_buf[0..root_len];

    try tmp.dir.createDirPath(io, "org/broken");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "0123" });
    try tmp.dir.createDirPath(io, "org/fine");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/fine/model.safetensors", .data = "0123" });

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const broken = reg.peek("org/broken") orelse return error.TestExpectedResult;
    reg.mutex.lockUncancelable(io);
    reg.markErrorLocked(broken, "FileNotFound");
    reg.mutex.unlock(io);

    const fine = reg.peek("org/fine") orelse return error.TestExpectedResult;
    // A concurrent load and a failed entry pointing elsewhere must not be reset.
    fine.state = .loading;
    defer fine.state = .unloaded;
    try tmp.dir.createDirPath(io, "org/moved");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/moved/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/moved/model.safetensors", .data = "0123" });
    const moved = try reg.registerStubWithArch("org/moved", "/missing/old-location", 4, "qwen4_exp");
    reg.markErrorLocked(moved, "FileNotFound");

    // The download finishes after the failed load.
    try tmp.dir.writeFile(io, .{ .sub_path = "org/broken/model.safetensors", .data = "01234567" });

    // The failed entry whose path is gone leaves the list (its folder is gone); the folder at its id's real place is
    // found as a new stub. The old entry is not reset, it is retired as it was.
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 1, .removed = 1 }, try reg.rescanWithSettings(no_settings));
    const found_moved = reg.peek("org/moved") orelse return error.TestExpectedResult;
    try testing.expect(found_moved != moved);
    try testing.expectEqual(LoadState.unloaded, found_moved.state);
    try testing.expectEqual(LoadState.unloaded, broken.state);
    try testing.expectEqual(@as(?[]const u8, null), broken.error_name);
    try testing.expectEqual(@as(?u64, 8), broken.bytes_on_disk);
    try testing.expectEqual(LoadState.loading, fine.state);
    try testing.expectEqual(LoadState.error_state, moved.state);
    try testing.expectEqual(@as(?u64, 4), fine.bytes_on_disk);
    try testing.expectEqual(@as(u64, 0), broken.bytes_linked);
}

test "discovered bytes_linked reaches the registry entry and its snapshot" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "elsewhere");
    try tmp.dir.writeFile(io, .{ .sub_path = "elsewhere/x.safetensors", .data = "01234567" });
    try tmp.dir.createDirPath(io, "org/linked");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/linked/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org/linked/own.safetensors", .data = "0123" });
    try tmp.dir.symLink(io, "../../elsewhere/x.safetensors", "org/linked/x.safetensors", .{});

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    const e = reg.peek("org/linked") orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 12), e.bytes_on_disk);
    try testing.expectEqual(@as(u64, 8), e.bytes_linked);
    const snap = try reg.snapshot(testing.allocator);
    defer testing.allocator.free(snap);
    try testing.expectEqual(@as(u64, 8), snap[0].bytes_linked);
}

test "Sushi quant memory load diagnostics survive refusal and clear on retry and success" {
    var reg = try ModelRegistry.init(testing.allocator, std.testing.io, null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("quant", "/path/to/quant", 1024);
    reg.mutex.lockUncancelable(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    stub.memory_context_refusal = .{ .requested = 500000, .maximum = 128000, .needed = 100, .available = 90, .kv_bits = 8, .chunk = 2048 };
    reg.markUnloadedLocked(stub);
    reg.mutex.unlock(reg.io);
    try testing.expectEqual(@as(u32, 128000), stub.memory_context_refusal.?.maximum);
    reg.mutex.lockUncancelable(reg.io);
    try testing.expect(reg.tryBeginLoadLocked(stub));
    try testing.expectEqual(@as(?MemoryContextRefusal, null), stub.memory_context_refusal);
    stub.memory_context_refusal = .{ .requested = 500000, .maximum = 128000, .needed = 100, .available = 90, .kv_bits = 8, .chunk = 2048 };
    reg.markReadyLocked(stub, 1024);
    reg.mutex.unlock(reg.io);
    try testing.expectEqual(@as(?MemoryContextRefusal, null), stub.memory_context_refusal);
}

test "DiskStats: each model keeps its own tier, and a reader never mixes two publishes" {
    var a: DiskStats = .{};
    var b: DiskStats = .{};
    a.publish(.{ .budget = 20, .used = 3, .entries = 2, .written = 90 });
    b.publish(.{ .budget = 6, .used = 1, .entries = 1, .written = 4 });
    try std.testing.expectEqual(@as(u64, 3), a.snapshot().used);
    try std.testing.expectEqual(@as(u64, 1), b.snapshot().used);
    try std.testing.expectEqual(@as(u64, 90), a.snapshot().written);
    try std.testing.expectEqual(@as(u64, 4), b.snapshot().written);
    b.publish(.{});
    try std.testing.expectEqual(@as(u64, 20), a.snapshot().budget);
    try std.testing.expectEqual(@as(u64, 0), b.snapshot().budget);

    // One writer republishes (n, 2n, 3n) while a reader checks the three numbers are one publish's.
    const Writer = struct {
        fn run(stats: *DiskStats, stop: *std.atomic.Value(bool)) void {
            var n: u64 = 1;
            while (!stop.load(.seq_cst)) : (n += 1) stats.publish(.{ .budget = n, .used = 2 * n, .entries = 3 * n, .written = 4 * n });
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    var shared: DiskStats = .{};
    const thread = try std.Thread.spawn(.{}, Writer.run, .{ &shared, &stop });
    var i: usize = 0;
    while (i < 20_000) : (i += 1) {
        const s = shared.snapshot();
        try std.testing.expectEqual(s.budget * 2, s.used);
        try std.testing.expectEqual(s.budget * 3, s.entries);
        try std.testing.expectEqual(s.budget * 4, s.written);
    }
    stop.store(true, .seq_cst);
    thread.join();
}

test "LoadedModel: an unload drops the kept tokenizer's segment cache, and the token gauge is back where it was" {
    const cache_stats = @import("cache_stats.zig");
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    try attachTestTokenizer(entry, &.{.{ 0, "a" }});
    const before = cache_stats.shared().process.snapshot().token_bytes;
    try entry.tokenizer.?.enableSegmentCache(64 << 20);
    try entry.tokenizer.?.segmentCachePut("a segment long enough to be kept by the cache", &.{ 1, 2, 3 });
    try entry.tokenizer.?.enablePromptTokCache(4 << 20);
    try entry.tokenizer.?.promptTokCachePut(1, "a cached prompt long enough to be stored", &.{ 1, 2, 3 });
    try testing.expect(entry.tokenizer.?.promptTokCacheBytes() > 0);
    try testing.expect(cache_stats.shared().process.snapshot().token_bytes > before);
    entry.unloadResident();
    // The tokenizer stays for listing and reload; what it remembered of prompts does not.
    try testing.expect(entry.tokenizer != null);
    try testing.expectEqual(@as(usize, 0), entry.tokenizer.?.segmentCacheBytes());
    try testing.expectEqual(@as(usize, 0), entry.tokenizer.?.promptTokCacheBytes());
    try testing.expectEqual(before, cache_stats.shared().process.snapshot().token_bytes);
}

test "LoadedModel: prompts encoded while the model unloads get the ids a quiet encode gives" {
    const cache_stats = @import("cache_stats.zig");
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const tok = try testing.allocator.create(Tokenizer);
    tok.* = try tokenizer_mod.byteTokenizerForTests(testing.allocator, arena.allocator(), &.{"<|im_end|>"});
    entry.tokenizer = tok;
    defer {
        entry.tokenizer = null;
        tokenizer_mod.deinitTestTokenizer(tok);
        testing.allocator.destroy(tok);
    }
    const before = cache_stats.shared().process.snapshot().token_bytes;
    try tok.enableSegmentCache(1 << 20);
    const texts = [_][]const u8{
        "the quick brown fox jumps over the lazy dog, twice over",
        "a second prompt segment, long enough for the cache to keep<|im_end|>and a tail past the special token",
        "0123456789 0123456789 0123456789 0123456789 0123456789",
    };
    var want: [texts.len][]u32 = undefined;
    for (texts, &want) |text, *w| w.* = try tok.encode(testing.allocator, text);
    defer for (want) |w| testing.allocator.free(w);
    entry.unloadResident();

    const Reader = struct {
        tok: *const Tokenizer,
        texts: []const []const u8,
        want: []const []u32,
        stop: *std.atomic.Value(bool),
        wrong: std.atomic.Value(u32) = .init(0),
        rounds: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (!self.stop.load(.acquire)) {
                for (self.texts, self.want) |text, w| {
                    const got = self.tok.encode(std.heap.page_allocator, text) catch {
                        _ = self.wrong.fetchAdd(1, .monotonic);
                        continue;
                    };
                    defer std.heap.page_allocator.free(got);
                    if (!std.mem.eql(u32, w, got)) _ = self.wrong.fetchAdd(1, .monotonic);
                }
                _ = self.rounds.fetchAdd(1, .monotonic);
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    var readers: [8]Reader = undefined;
    var threads: [8]std.Thread = undefined;
    for (&readers, &threads) |*r, *th| {
        r.* = .{ .tok = tok, .texts = &texts, .want = &want, .stop = &stop };
        th.* = try std.Thread.spawn(.{}, Reader.run, .{r});
    }
    // Every reader has filled and read the cache between unloads at least a few hundred times.
    var unloads: usize = 0;
    while (unloads < 2000 or readers[0].rounds.load(.monotonic) < 200) : (unloads += 1) entry.unloadResident();
    stop.store(true, .release);
    for (&threads) |th| th.join();
    for (&readers) |*r| try testing.expectEqual(@as(u32, 0), r.wrong.load(.monotonic));
    entry.unloadResident();
    try testing.expectEqual(before, cache_stats.shared().process.snapshot().token_bytes);
}

test "a pack discovery skips while its pull is partial is listed with its full bytes once the pull finishes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    // A pull stopped half way (or one running at boot): the config and one shard, and the pull's marker.
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const found = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    const reg = try ModelRegistry.init(testing.allocator, io, found, 2, 0, null);
    defer reg.deinit();
    try testing.expect(reg.peek("beamster/P") == null);
    // The pull resumes and finishes: the second shard lands and the marker goes.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}));
    const e = reg.peek("beamster/P") orelse return error.FinishedPackNotListed;
    // bytes_on_disk is the eviction gate's estimate and the resident bill.
    const config_bytes = (try tmp.dir.statFile(io, "beamster/P/config.json", .{})).size;
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
    try testing.expectEqual(@as(?u64, 1010 + config_bytes), e.bytes_total);
}

test "a pack a --model-only server listed while its pull was partial carries its full bytes once the pull finishes" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root});
    const id = try reg.registerByPath(io, path);
    const e = reg.peek(id) orelse return error.PartialPackNotListed;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), path);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: a --model-only server lists a downloaded pack whose folder has the launch model's name" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "old/Pk");
    try model_discovery.writePackStub(io, tmp.dir, "models/beamster/Pk");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/Pk/model.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = rb[0..try tmp.dir.realPath(io, &rb)];
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var ob: [std.fs.max_path_bytes]u8 = undefined;
    const old = try std.fmt.bufPrint(&ob, "{s}/old/Pk", .{root});
    const launch = try reg.registerLaunchFolder(old);
    try testing.expectEqualStrings("Pk", launch.id);
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const new = try std.fmt.bufPrint(&pb, "{s}/models/beamster/Pk", .{root});
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    const added = try reg.absorbDownloadWithSettings(try std.fmt.bufPrint(&sb, "{s}/settings.json", .{root}), new);
    try testing.expectEqual(@as(u32, 1), added);
    try testing.expectEqualStrings(new, reg.peekByPath(new).?.path);
    try testing.expectEqualStrings(old, reg.peekByPath(old).?.path);
}

test "ModelRegistry: a path of no known folder resolves to no entry, whatever its folder is named" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    _ = try reg.registerStub("Pk", "/old/Pk", 1);
    try testing.expect(reg.peekByPath("/elsewhere/Pk") == null);
    try testing.expect(reg.peekByPath("/old/Pk/") != null);
}

test "ModelRegistry: the launch model attaches to the entry at its own folder, never to one of the same name" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    const other = try reg.registerStub("Pk", "/models/other/Pk", 1);
    const launch = try reg.registerLaunchFolder("/old/Pk");
    try testing.expect(launch != other);
    try testing.expectEqualStrings("/old/Pk", launch.path);
    try testing.expectEqual(launch, try reg.registerLaunchFolder("/old/Pk/"));
    try testing.expectEqual(@as(usize, 2), reg.entries.count());
}

// ── The inventory against the disk ──────────────────────────────────────────────────────────────────────────────────

fn tmpRoot(io: std.Io, dir: std.Io.Dir, buf: *[std.fs.max_path_bytes]u8) ![]const u8 {
    return buf[0..try dir.realPath(io, buf)];
}

test "ModelRegistry: bytes_on_disk of one folder is the shards the loader reads, whichever path registered or refreshed it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    // The index names one shard; a stray shard (an older revision's, or one a re-shard left) sits beside it.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-00001-of-00001.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    // A download (an update) finishes in that folder: the rescan and then the folder's own refresh.
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(no_settings, try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}));
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
}

test "ModelRegistry: register-by-path bills the shards the loader reads, as discovery does" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-00001-of-00001.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00001.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001-of-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
}

test "ModelRegistry: a pack folder renamed in case only is still one entry after a rescan" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "org/Pack");
    try tmp.dir.writeFile(io, .{ .sub_path = "org/Pack/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // Finder: rename Pack -> pack. APFS folds case, so both spellings are one folder (FolderId's contract).
    try tmp.dir.rename("org/Pack", tmp.dir, "org/pack", io);
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
}

fn markerGate(_: std.Io, buf: []u8, folder: *const FolderId) ?[]const u8 {
    // downloads.loadGate's marker half, verbatim in shape: the marker is looked for in the folder the registry passes.
    var marker: [std.fs.max_path_bytes]u8 = undefined;
    const at = std.fmt.bufPrintSentinel(&marker, "{s}/.pull-incomplete", .{folder.bytes()}, 0) catch return null;
    if (std.c.access(at, 0) != 0) return null;
    return std.fmt.bufPrint(buf, "mixed", .{}) catch "mixed";
}

test "ModelRegistry: a symlinked models folder pointed elsewhere: the entry's identity is the folder its path loads" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "diskA/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskA/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "diskB/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    // diskB's copy is a stopped pull: its files are mixed and the load gate must refuse it.
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/.pull-incomplete", .data = "" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const real = try tmpRoot(io, tmp.dir, &rb);
    try tmp.dir.symLink(io, "diskA", "models", .{ .is_directory = true });
    var lb: [std.fs.max_path_bytes]u8 = undefined;
    const link_root = try std.fmt.bufPrint(&lb, "{s}/models", .{real});
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{link_root}), 2, 0, null);
    defer reg.deinit();
    reg.load_gate = ModelRegistry.wrapLoadGate(markerGate);
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The user points the models link at another disk (or swaps the external drive behind it).
    try tmp.dir.deleteFile(io, "models");
    try tmp.dir.symLink(io, "diskB", "models", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    var gb: [256]u8 = undefined;
    try testing.expect(reg.loadBlocked(&gb, e) != null);
    // The entry follows its path to the folder it opens now: still the one entry there, with that folder's bytes.
    try testing.expect(reg.peekByPath(e.path) == e);
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: after a case-only rename the entry is still the one its own path names" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "org/Pack");
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("org/Pack") orelse return error.TestExpectedResult;
    try tmp.dir.rename("org/Pack", tmp.dir, "org/pack", io);
    tmp.dir.access(io, "org/Pack", .{}) catch return error.SkipZigTest;
    try testing.expect(reg.peekByPath(e.path) == e);
}

test "ModelRegistry: a link moved onto another entry's folder leaves one entry for it, the held one" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "org/a", "org/b" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var sb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const b = reg.peek("org/b") orelse return error.TestExpectedResult;
    _ = b.refcount.fetchAdd(1, .seq_cst);
    defer _ = b.refcount.fetchSub(1, .seq_cst);
    try tmp.dir.deleteTree(io, "org/b");
    try tmp.dir.symLink(io, "a", "org/b", .{ .is_directory = true });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 1 }, try reg.rescanWithSettings(no_settings));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try testing.expectEqual(b, reg.peek("org/b").?);
}

test "ModelRegistry: a pack registered by path outside every root is dropped once its folder is deleted" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "dl/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    _ = try reg.absorbDownloadWithSettings(no_settings, try std.fmt.bufPrint(&pb, "{s}/dl/beamster/P", .{root}));
    try testing.expectEqual(@as(usize, 1), reg.entries.count());
    try tmp.dir.deleteTree(io, "dl/beamster/P");
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(usize, 0), reg.entries.count());
}

test "ModelRegistry: a listed pack whose config.json is gone is no longer listed after a rescan" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    try tmp.dir.deleteFile(io, "beamster/P/config.json");
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expect(reg.peek("beamster/P") == null);
}

test "ModelRegistry: two roots hold one id; the first copy deleted, the second is the one listed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "r1/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "r1/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "r2/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "r2/beamster/P/model.safetensors", .data = "01234567" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    var b1: [std.fs.max_path_bytes]u8 = undefined;
    var b2: [std.fs.max_path_bytes]u8 = undefined;
    const r1 = try std.fmt.bufPrint(&b1, "{s}/r1", .{root});
    const r2 = try std.fmt.bufPrint(&b2, "{s}/r2", .{root});
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{ r1, r2 }), 2, 0, null);
    defer reg.deinit();
    try tmp.dir.deleteTree(io, "r1/beamster/P");
    _ = try reg.rescanWithSettings(no_settings);
    const e = reg.peek("beamster/P") orelse return error.SecondCopyNotListed;
    var want: [std.fs.max_path_bytes]u8 = undefined;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&want, "{s}/beamster/P", .{r2}), e.path);
}

test "ModelRegistry: a rescan refreshes the facts of the entry at a walked folder, whatever id registered it" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "models/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/P/model-00001.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const settings_json = try std.fmt.allocPrint(testing.allocator, "{{\"server\":{{\"models_dir\":\"{s}/models\"}}}}", .{root});
    defer testing.allocator.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = settings_json });
    var sb: [std.fs.max_path_bytes]u8 = undefined;
    const settings = try std.fmt.bufPrint(&sb, "{s}/model-settings.json", .{root});
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    // The app loads the pack by path while `sushi pull` is still writing it: listed as "P" with its partial bytes.
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/models/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 10), e.bytes_on_disk);
    // The pull finishes; the user presses Rescan (POST /v1/models/rescan) over the models folder that holds it.
    try tmp.dir.writeFile(io, .{ .sub_path = "models/beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    _ = try reg.rescanWithSettings(settings);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: a folder replaced by a pack of another arch lists the new arch after a rescan" {
    const types = @import("arch/registry.zig").served_model_types;
    if (types.len < 2) return error.SkipZigTest;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var cfg: [128]u8 = undefined;
    try tmp.dir.createDirPath(io, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = try std.fmt.bufPrint(&cfg, "{{\"model_type\":\"{s}\"}}", .{types[0]}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The folder now holds another pack (deleted in Finder, another one copied in under the same name).
    var other: []const u8 = types[1];
    for (types) |t| if (!std.mem.eql(u8, t, types[0])) {
        other = t;
        break;
    };
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = try std.fmt.bufPrint(&cfg, "{{\"model_type\":\"{s}\"}}", .{other}) });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "01234567" });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 8), e.bytes_on_disk);
    try testing.expectEqualStrings(other, e.archHint());
}

test "ModelRegistry: an arch string the registry holds is its own copy: a caller's buffer, and a hint read before a refresh, stay whole" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    var name: [10]u8 = undefined;
    @memcpy(&name, "alpha_arch");
    const a = try reg.registerStubWithArch("a", "/a", 1, &name);
    const b = try reg.registerStubWithArch("b", "/b", 1, &name);
    @memset(&name, 'x');
    const before = a.archHint();
    try testing.expectEqualStrings("alpha_arch", before);
    try testing.expectEqual(before.ptr, b.archHint().ptr);
    reg.mutex.lockUncancelable(testing.io);
    try reg.refreshFactsLocked(a, reg.beginReadLocked(), "beta_arch", 1, 0, null, false);
    reg.mutex.unlock(testing.io);
    try testing.expectEqualStrings("beta_arch", a.archHint());
    try testing.expectEqualStrings("alpha_arch", before);
}

test "ModelRegistry: a rescan refreshes an entry registered by path outside every root when its folder is replaced by a bigger pack" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "dl/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/dl/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 4), e.bytes_on_disk);
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: a rescan refreshes an entry registered by path outside every root when its link is retargeted to a bigger pack" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "diskA/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskA/beamster/P/model.safetensors", .data = "0123" });
    try model_discovery.writePackStub(io, tmp.dir, "diskB/beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "diskB/beamster/P/model.safetensors", .data = &@as([1000]u8, @splat('x')) });
    try tmp.dir.symLink(io, "diskA", "models", .{ .is_directory = true });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, null, 2, 0, null);
    defer reg.deinit();
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const e = reg.peek(try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/models/beamster/P", .{root}))) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(?u64, 4), e.bytes_on_disk);
    try tmp.dir.deleteFile(io, "models");
    try tmp.dir.symLink(io, "diskB", "models", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(?u64, 1000), e.bytes_on_disk);
}

test "ModelRegistry: a probe lands only on an entry that still has the path string it read and no load" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("a", "/a", 1, "alpha_arch");
    const read: ModelRegistry.Probed = .{ .model_type = "beta_arch", .bytes_on_disk = 99, .bytes_linked = 0, .bytes_total = null, .streaming_index_complete = false };
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    try reg.applyProbedLocked(e, "/old/a", reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 1), e.bytes_on_disk);
    try testing.expectEqualStrings("alpha_arch", e.archHint());
    e.state = .loading;
    try reg.applyProbedLocked(e, e.path, reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 1), e.bytes_on_disk);
    e.state = .unloaded;
    try reg.applyProbedLocked(e, e.path, reg.beginReadLocked(), read);
    try testing.expectEqual(@as(?u64, 99), e.bytes_on_disk);
    try testing.expectEqualStrings("beta_arch", e.archHint());
}

test "a load claims only an entry the registry still lists: one a rescan retired since it was resolved is refused" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "org/a", "org/b" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var sb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&sb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // Scheduler.ensureLoaded's slow path resolves, then preloads outside the mutex.
    const b = try reg.resolveEntry("org/b");
    // Meanwhile org/b becomes a link onto org/a's folder and a rescan retires the unheld entry: one folder, one entry.
    try tmp.dir.deleteTree(io, "org/b");
    try tmp.dir.symLink(io, "a", "org/b", .{ .is_directory = true });
    _ = try reg.rescanWithSettings(no_settings);
    var attempt = reg.beginAttempt(b);
    defer attempt.end();
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try expectError(error.EntryRetired, attempt.claimLocked());
    }
    try testing.expectEqual(LoadState.unloaded, b.state);
    try testing.expectEqual(@as(u64, 0), reg.current_resident_bytes);
}

test "ModelRegistry: a rescan whose walk began before another rescan reconciled leaves the newer facts" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00001.safetensors", .data = "0123456789" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The page's Rescan walks while the pull is partial; then the pull ends and the download's own rescan walks.
    reg.mutex.lockUncancelable(io);
    const stale_read = reg.beginReadLocked();
    reg.mutex.unlock(io);
    var stale = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer stale.deinit();
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model-00002.safetensors", .data = &@as([1000]u8, @splat('x')) });
    reg.mutex.lockUncancelable(io);
    const fresh_read = reg.beginReadLocked();
    reg.mutex.unlock(io);
    var fresh = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer fresh.deinit();
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    // The newer walk reconciles first, then the older one takes the mutex.
    try testing.expect(try reg.applyWalkLocked(fresh_read, fresh.models, &.{}) != null);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
    try testing.expect(try reg.applyWalkLocked(stale_read, stale.models, &.{}) == null);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

test "ModelRegistry: one folder's probe that began before a rescan reconciled leaves the rescan's facts" {
    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer reg.deinit();
    const e = try reg.registerStubWithArch("a", "/a", 1, "alpha_arch");
    const old: ModelRegistry.Probed = .{ .model_type = "alpha_arch", .bytes_on_disk = 10, .bytes_linked = 0, .bytes_total = null, .streaming_index_complete = false };
    reg.mutex.lockUncancelable(testing.io);
    defer reg.mutex.unlock(testing.io);
    const probe_read = reg.beginReadLocked();
    const walk_read = reg.beginReadLocked();
    try reg.refreshFactsLocked(e, walk_read, "alpha_arch", 1010, 0, null, false);
    try reg.applyProbedLocked(e, e.path, probe_read, old);
    try testing.expectEqual(@as(?u64, 1010), e.bytes_on_disk);
}

/// Every field a past load leaves on an entry that a reload or a retire frees: the CPU state, and what derives from it.
fn attachTestCpuState(lm: *LoadedModel) !void {
    try attachTestTokenizer(lm, &.{.{ 0, "a" }});
    _ = try lm.grammarTokenBytes(testing.allocator, testing.io);
    _ = try lm.reasoningMarker(testing.allocator, testing.io, "a");
    lm.config = try testing.allocator.create(model_mod.ModelConfig);
    lm.config.?.* = std.mem.zeroes(model_mod.ModelConfig);
    const cc = try testing.allocator.create(ChatConfig);
    cc.* = .{ .chat_template = try testing.allocator.dupe(u8, "x"), .bos_token = null, .eos_token = null, .add_bos_token = false, .allocator = testing.allocator };
    lm.chat_config = cc;
    lm.tokenize_cache = tokenize_cache_mod.TokenizeCache.init(testing.allocator, 4);
}

fn holdsCpuState(lm: *const LoadedModel) bool {
    return lm.tokenizer != null or lm.config != null or lm.chat_config != null or lm.tokenize_cache != null or
        lm.token_bytes != null or lm.reasoning_markers.items.len != 0;
}

test "ModelRegistry: a retired entry holds no CPU state of a past load, so retires do not pile up memory" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    var cycle: usize = 0;
    while (cycle < 8) : (cycle += 1) {
        // A past load left its CPU state (unloadResident keeps it for a reload); the user deletes the pack and
        // downloads it again, the page rescanning each time.
        try attachTestCpuState(reg.peek("beamster/P") orelse return error.TestExpectedResult);
        try tmp.dir.rename("beamster/P", tmp.dir, "beamster/.P-away", io);
        _ = try reg.rescanWithSettings(no_settings);
        try tmp.dir.rename("beamster/.P-away", tmp.dir, "beamster/P", io);
        _ = try reg.rescanWithSettings(no_settings);
    }
    var holding: usize = 0;
    for (reg.retired.items) |r| holding += @intFromBool(holdsCpuState(r));
    try testing.expectEqual(@as(usize, 8), reg.retired.items.len);
    try testing.expectEqual(@as(usize, 0), holding);
}

test "ModelRegistry: a rescan drops an unheld entry whose folder holds a config discovery skips" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const served = @import("arch/registry.zig").served_model_types[0];
    const Case = struct { dir: []const u8, config: []const u8 };
    const cases = [_]Case{
        .{ .dir = "beamster/Unsupported", .config = "{\"model_type\":\"llama\"}" },
        .{ .dir = "beamster/HalfWritten", .config = "{\"model_type\":\"" ++ served[0 .. served.len - 1] },
        .{ .dir = "beamster/Quant", .config = "{\"model_type\":\"" ++ served ++ "\",\"quantization\":{\"mode\":\"nope\"}}" },
    };
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    for (cases) |c| {
        try model_discovery.writePackStub(io, tmp.dir, c.dir);
        var wb: [128]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{c.dir}), .data = "0123" });
    }
    try model_discovery.writeLoadablePackStub(io, tmp.dir, "beamster/Stays");
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    // One more entry no root lists: registered by path, outside every walked folder.
    try model_discovery.writePackStub(io, tmp.dir, "dl/ByPath");
    var pb: [std.fs.max_path_bytes]u8 = undefined;
    const by_path = try reg.registerByPath(io, try std.fmt.bufPrint(&pb, "{s}/dl/ByPath", .{root}));
    for (cases) |c| try testing.expect(reg.peek(c.dir) != null);
    // Each folder's config becomes one the discovery skips, and its weights grow.
    for (cases) |c| {
        var cb: [128]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/config.json", .{c.dir}), .data = c.config });
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&cb, "{s}/model.safetensors", .{c.dir}), .data = &@as([1000]u8, @splat('x')) });
    }
    try tmp.dir.writeFile(io, .{ .sub_path = "dl/ByPath/config.json", .data = "{\"model_type\":\"llama\"}" });
    const result = try reg.rescanWithSettings(no_settings);
    var still_listed: usize = 0;
    for (cases) |c| still_listed += @intFromBool(reg.peek(c.dir) != null);
    still_listed += @intFromBool(reg.peek(by_path) != null);
    try testing.expect(reg.peek("beamster/Stays") != null);
    try testing.expectEqual(@as(usize, 0), still_listed);
    try testing.expectEqual(@as(u32, cases.len + 1), result.removed);
}

test "ModelRegistry: an unloaded and loaded again model derives the reasoning markers its first load did" {
    var reg = try ModelRegistry.init(testing.allocator, testing.io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try makeReadyStub(reg, "m", 1024);
    const vocab = [_]struct { u32, []const u8 }{ .{ 0, "a" }, .{ 1, "b" }, .{ 2, "ab" } };
    try attachTestTokenizer(entry, &vocab);
    const first = try entry.reasoningMarker(testing.allocator, testing.io, "ab");
    const open = try testing.allocator.dupe(u32, first.open_candidates);
    defer testing.allocator.free(open);
    const close = try testing.allocator.dupe(u32, first.close_candidates);
    defer testing.allocator.free(close);
    const tokens = try testing.allocator.dupe(u32, first.tokens);
    defer testing.allocator.free(tokens);
    const atomic = first.atomic;
    try testing.expect(close.len > 0);
    entry.unloadResident();
    // The reload claims `.loading`, frees the retained set and installs the new load's.
    entry.state = .loading;
    entry.releaseRetainedCpuState();
    try testing.expectEqual(@as(usize, 0), entry.reasoning_markers.items.len);
    try attachTestTokenizer(entry, &vocab);
    entry.state = .ready;
    const again = try entry.reasoningMarker(testing.allocator, testing.io, "ab");
    try testing.expectEqualSlices(u32, open, again.open_candidates);
    try testing.expectEqualSlices(u32, close, again.close_candidates);
    try testing.expectEqualSlices(u32, tokens, again.tokens);
    try testing.expectEqual(atomic, again.atomic);
}

test "ModelRegistry: a rescan never retires a held or loading entry whose folder vanished or turned invalid, and retires it once the hold ends" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "beamster/Gone", "beamster/Invalid" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var wb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 3, 0, null);
    defer reg.deinit();
    const gone = reg.peek("beamster/Gone") orelse return error.TestExpectedResult;
    const invalid = reg.peek("beamster/Invalid") orelse return error.TestExpectedResult;
    // One entry is held by a request, the other is mid-load.
    try attachTestCpuState(gone);
    try attachTestCpuState(invalid);
    gone.state = .ready;
    _ = gone.refcount.fetchAdd(1, .seq_cst);
    invalid.state = .loading;
    try tmp.dir.deleteTree(io, "beamster/Gone");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Invalid/config.json", .data = "{\"model_type\":\"llama\"}" });
    const held = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 0), held.removed);
    try testing.expect(reg.peek("beamster/Gone") == gone and reg.peek("beamster/Invalid") == invalid);
    try testing.expect(holdsCpuState(gone) and holdsCpuState(invalid));
    // The holds end: the next rescan retires both, and only then is their state freed.
    _ = gone.refcount.fetchSub(1, .seq_cst);
    gone.state = .unloaded;
    invalid.state = .unloaded;
    const after = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 2), after.removed);
    try testing.expect(reg.peek("beamster/Gone") == null and reg.peek("beamster/Invalid") == null);
    try testing.expect(!holdsCpuState(gone) and !holdsCpuState(invalid));
}

test "ModelRegistry: reconcile reads no config.json: the walk's result and the candidates' verdicts decide what is listed" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    for ([_][]const u8{ "beamster/Dropped", "beamster/Listed" }) |dir| {
        try model_discovery.writePackStub(io, tmp.dir, dir);
        var wb: [64]u8 = undefined;
        try tmp.dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&wb, "{s}/model.safetensors", .{dir}), .data = "0123" });
    }
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    var walk = try model_discovery.discoverModelsMany(io, testing.allocator, &.{root});
    defer walk.deinit();
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    const dropped = reg.peek("beamster/Dropped") orelse return error.TestExpectedResult;
    const listed = reg.peek("beamster/Listed") orelse return error.TestExpectedResult;
    // The disk now says the opposite of the walk: Dropped's config is fine, Listed's is one discovery skips.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/Listed/config.json", .data = "{\"model_type\":\"llama\"}" });
    var found: std.ArrayList(model_discovery.DiscoveredModel) = .empty;
    defer found.deinit(testing.allocator);
    for (walk.models) |m| if (std.mem.eql(u8, m.id, "beamster/Listed")) try found.append(testing.allocator, m);
    var none: [0]u8 = .{};
    const candidates = [_]ModelRegistry.Candidate{.{ .entry = dropped, .at = dropped.path, .copy = &none, .verdict = .not_listable }};
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    const result = (try reg.applyWalkLocked(reg.beginReadLocked(), found.items, &candidates)) orelse return error.TestExpectedResult;
    try testing.expectEqual(@as(u32, 1), result.removed);
    try testing.expect(reg.peekLocked("beamster/Dropped") == null);
    try testing.expect(reg.peekLocked("beamster/Listed") == listed);
}

test "ModelRegistry: a folder a pull writes is never dropped for its config, and is once the pull ends" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try model_discovery.writePackStub(io, tmp.dir, "beamster/P");
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/model.safetensors", .data = "0123" });
    var rb: [std.fs.max_path_bytes]u8 = undefined;
    const root = try tmpRoot(io, tmp.dir, &rb);
    const reg = try ModelRegistry.init(testing.allocator, io, try model_discovery.discoverModelsMany(io, testing.allocator, &.{root}), 2, 0, null);
    defer reg.deinit();
    reg.load_gate = ModelRegistry.wrapLoadGate(markerGate);
    const e = reg.peek("beamster/P") orelse return error.TestExpectedResult;
    // The pull rewrites the folder: its config.json is half written.
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/.pull-incomplete", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beamster/P/config.json", .data = "{\"model_ty" });
    const during = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 0), during.removed);
    try testing.expect(reg.peek("beamster/P") == e);
    try tmp.dir.deleteFile(io, "beamster/P/.pull-incomplete");
    const after = try reg.rescanWithSettings(no_settings);
    try testing.expectEqual(@as(u32, 1), after.removed);
    try testing.expect(reg.peek("beamster/P") == null);
}

test "ModelRegistry: waitForRefcountZeroLocked ends with error.Shutdown on beginShutdown" {
    const io = testing.io;
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    const e = try reg.registerStub("m", "/path/to/m", 1024);
    e.state = .evicting;
    e.refcount.store(1, .release);
    defer e.refcount.store(0, .release);

    const Waiter = struct {
        reg: *ModelRegistry,
        entry: *LoadedModel,
        entered: std.Io.Event = .unset,
        done: std.Io.Event = .unset,
        got: error{Shutdown}!void = {},
        fn run(w: *@This()) void {
            w.reg.mutex.lockUncancelable(w.reg.io);
            defer w.reg.mutex.unlock(w.reg.io);
            w.entered.set(w.reg.io);
            w.got = w.reg.waitForRefcountZeroLocked(w.entry);
            w.done.set(w.reg.io);
        }
    };
    var w: Waiter = .{ .reg = reg, .entry = e };
    const th = try std.Thread.spawn(.{}, Waiter.run, .{&w});
    w.entered.waitUncancelable(io);
    reg.beginShutdown();
    const woke = blk: {
        w.done.waitTimeout(io, .{ .duration = .{ .raw = .fromMilliseconds(10_000), .clock = .awake } }) catch break :blk false;
        break :blk true;
    };
    if (!woke) {
        reg.mutex.lockUncancelable(io);
        e.refcount.store(0, .release);
        reg.state_cond.broadcast(io);
        reg.mutex.unlock(io);
    }
    th.join();
    if (!woke) {
        std.debug.print("waitForRefcountZeroLocked waiting on beginShutdown did not wake within 10000 ms\n", .{});
        return error.WaitOutlivedShutdown;
    }
    try expectError(error.Shutdown, w.got);
}

test "ModelRegistry: a load a memory budget refuses at its chunk or seal is a refusal, not the pack's stored failure, and a request answers it as insufficient memory" {
    var reg = try ModelRegistry.init(testing.allocator, std.Io.Threaded.global_single_threaded.io(), null, 3, 0, null);
    defer reg.deinit();
    const stub = try reg.registerStub("m", "/path/to/m", 1024);
    inline for (.{ "ContextDoesNotFit", "ModelBillPastBudget", "PrefillChunkDoesNotFit", "WarmChunkDoesNotFit" }) |name| {
        var attempt = reg.beginAttempt(stub);
        reg.mutex.lockUncancelable(reg.io);
        try attempt.claimLocked();
        reg.mutex.unlock(reg.io);
        attempt.outcome = .{ .failed = @field(anyerror, name) };
        attempt.end();
        try testing.expectEqual(LoadState.unloaded, stub.state);
        try testing.expectEqual(error.InsufficientMemory, ModelRegistry.loadErrorFromName(name));
    }
}

test "ModelRegistry: server.hf_cache toggles HF Hub cache discovery live without affecting held or regular models" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    try tmp.dir.createDirPath(io, "models/org/regular");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/regular/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/regular/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-A/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-A/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/snapshots/rev1/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-A/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Cached-Held/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/refs/main", .data = "rev2\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Cached-Held/snapshots/rev2/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3");
    try tmp.dir.createDirPath(io, "hf_hub/models--mlx-community--Explicit-Model/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/refs/main", .data = "rev3\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3/model.safetensors", .data = "0123" });

    const models_dir = try std.fmt.allocPrint(testing.allocator, "{s}/models", .{base});
    defer testing.allocator.free(models_dir);
    const hf_hub = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub", .{base});
    defer testing.allocator.free(hf_hub);
    const explicit_snap = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub/models--mlx-community--Explicit-Model/snapshots/rev3", .{base});
    defer testing.allocator.free(explicit_snap);
    const settings_path = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{base});
    defer testing.allocator.free(settings_path);

    const discovery = try model_discovery.discoverModelsMany(io, testing.allocator, &.{models_dir});
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    // An explicit `--model` inside the HF cache must never be demoted or retired when hf_cache toggles.
    const explicit = try reg.registerLaunchFolder(explicit_snap);
    try testing.expect(!explicit.from_hf_cache);

    // Default (no setting): HF cache is NOT scanned.
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 0 }, try reg.rescanWithSettingsAndHf(no_settings, hf_hub));
    try testing.expect(reg.peek("org/regular") != null);
    try testing.expect(reg.peek("mlx-community/Cached-A") == null);

    // Enable server.hf_cache: both HF models appear immediately; explicit entry keeps from_hf_cache = false.
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":true}}" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 2, .removed = 0 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));
    try testing.expect(reg.peek("mlx-community/Cached-A") != null);
    try testing.expect(!explicit.from_hf_cache);
    const held = reg.peek("mlx-community/Cached-Held") orelse return error.TestExpectedResult;
    _ = held.refcount.fetchAdd(1, .seq_cst);
    defer _ = held.refcount.fetchSub(1, .seq_cst);

    // Disable server.hf_cache: unheld HF stub is retired immediately, held HF entry, explicit --model, and regular model stay.
    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":false}}" });
    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 0, .removed = 1 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));
    try testing.expect(reg.peek("mlx-community/Cached-A") == null);
    try testing.expect(reg.peek("mlx-community/Cached-Held") != null);
    try testing.expect(reg.peekByPath(explicit_snap) != null);
    try testing.expect(reg.peek("org/regular") != null);
}

test "ModelRegistry: rescan replaces superseded unheld HF cache stubs when shadowed by models_dir or updated snapshot" {
    try test_note.needArchs(&.{"qwen4"});
    const io = std.Io.Threaded.global_single_threaded.io();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    try tmp.dir.createDirPath(io, "models");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Alpha/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Alpha/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/snapshots/rev1/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Alpha/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/snapshots/rev1");
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/refs");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/refs/main", .data = "rev1\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev1/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev1/model.safetensors", .data = "0123" });

    try tmp.dir.writeFile(io, .{ .sub_path = "model-settings.json", .data = "{\"server\":{\"hf_cache\":true}}" });

    const models_dir = try std.fmt.allocPrint(testing.allocator, "{s}/models", .{base});
    defer testing.allocator.free(models_dir);
    const hf_hub = try std.fmt.allocPrint(testing.allocator, "{s}/hf_hub", .{base});
    defer testing.allocator.free(hf_hub);
    const settings_path = try std.fmt.allocPrint(testing.allocator, "{s}/model-settings.json", .{base});
    defer testing.allocator.free(settings_path);

    const discovery = try model_discovery.discoverModelsWithHf(io, testing.allocator, &.{models_dir}, hf_hub);
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();

    const alpha0 = reg.peek("org/Alpha") orelse return error.TestExpectedResult;
    try testing.expect(alpha0.from_hf_cache);
    const alpha_hf_path = try std.fmt.allocPrint(testing.allocator, "{s}/models--org--Alpha/snapshots/rev1", .{hf_hub});
    defer testing.allocator.free(alpha_hf_path);
    try testing.expectEqual(alpha0, reg.peekByPath(alpha_hf_path));

    // 1. User pulls/copies org/Alpha into models_dir while HF cache snapshot remains on disk.
    try tmp.dir.createDirPath(io, "models/org/Alpha");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/Alpha/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/org/Alpha/model.safetensors", .data = "01234567" });
    const alpha_models_path = try std.fmt.allocPrint(testing.allocator, "{s}/org/Alpha", .{models_dir});
    defer testing.allocator.free(alpha_models_path);

    // 2. HF cache updates refs/main for org/Beta from rev1 -> rev2 while rev1 remains on disk.
    try tmp.dir.createDirPath(io, "hf_hub/models--org--Beta/snapshots/rev2");
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev2/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/snapshots/rev2/model.safetensors", .data = "0123456789" });
    try tmp.dir.writeFile(io, .{ .sub_path = "hf_hub/models--org--Beta/refs/main", .data = "rev2\n" });
    const beta_rev2_path = try std.fmt.allocPrint(testing.allocator, "{s}/models--org--Beta/snapshots/rev2", .{hf_hub});
    defer testing.allocator.free(beta_rev2_path);

    try testing.expectEqual(ModelRegistry.Rescanned{ .added = 2, .removed = 2 }, try reg.rescanWithSettingsAndHf(settings_path, hf_hub));

    const alpha1 = reg.peek("org/Alpha") orelse return error.TestExpectedResult;
    try testing.expect(!alpha1.from_hf_cache);
    try testing.expectEqual(alpha1, reg.peekByPath(alpha_models_path));

    const beta1 = reg.peek("org/Beta") orelse return error.TestExpectedResult;
    try testing.expect(beta1.from_hf_cache);
    try testing.expectEqual(beta1, reg.peekByPath(beta_rev2_path));
}

test "M-57: ensureLoadedNaming and resolveEntry read default_id under mutex without racing default flips" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "alpha");
    try tmp.dir.createDirPath(io, "beta");
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/model.safetensors", .data = "4567" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);

    const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
    var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
    defer reg.deinit();
    try reg.setDefault("alpha");

    const alpha = reg.peek("alpha").?;
    const beta = reg.peek("beta").?;
    alpha.state = .ready;
    beta.state = .ready;

    const Worker = struct {
        reg: *ModelRegistry,
        stop: *std.atomic.Value(bool),
        fn flip(self: @This()) void {
            var toggle = false;
            while (!self.stop.load(.acquire)) {
                self.reg.mutex.lockUncancelable(self.reg.io);
                self.reg.default_id = if (toggle) "alpha" else "beta";
                self.reg.mutex.unlock(self.reg.io);
                toggle = !toggle;
            }
        }
    };
    var stop = std.atomic.Value(bool).init(false);
    const th = try std.Thread.spawn(.{}, Worker.flip, .{Worker{ .reg = reg, .stop = &stop }});
    defer {
        stop.store(true, .release);
        th.join();
    }
    for (0..500) |_| {
        const lm = try reg.ensureLoadedNaming("", false, null);
        try testing.expect(lm == alpha or lm == beta);
        reg.release(lm);
        const resolved = try reg.resolveEntry("sushi");
        try testing.expect(resolved == alpha or resolved == beta);
    }
}

test "R4M-04: retireLocked clears retired explicit default and promotes live chat-capable model" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "alpha");
    try tmp.dir.createDirPath(io, "beta");
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta/model.safetensors", .data = "4567" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    // Case 1: explicit default retired while remaining model is still unloaded -> clears default and allows later promotion.
    {
        const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
        var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
        defer reg.deinit();
        reg.settings_path = no_settings;
        try reg.setDefault("alpha");

        try tmp.dir.deleteTree(io, "alpha");
        const stats = try reg.rescan();
        try testing.expectEqual(@as(u32, 1), stats.removed);
        try testing.expectEqualStrings("", reg.default_id);
        try testing.expectEqual(DefaultSource.none, reg.default_source);
        try expectError(error.NoDefaultModel, reg.resolveEntry("sushi"));

        const beta = reg.peek("beta") orelse return error.TestUnexpectedResult;
        const cfg = try testing.allocator.create(model_mod.ModelConfig);
        cfg.* = .{};
        beta.config = cfg;
        {
            reg.mutex.lockUncancelable(io);
            defer reg.mutex.unlock(io);
            reg.markReadyLocked(beta, 1024);
        }
        const resolved = try reg.resolveEntry("sushi");
        try testing.expectEqualStrings("beta", resolved.id);
    }

    // Case 2: explicit default retired while another chat-capable model is already ready -> immediate promotion.
    {
        try tmp.dir.createDirPath(io, "alpha");
        try tmp.dir.writeFile(io, .{ .sub_path = "alpha/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
        try tmp.dir.writeFile(io, .{ .sub_path = "alpha/model.safetensors", .data = "0123" });

        const discovery = try model_discovery.discoverModels(io, testing.allocator, root);
        var reg = try ModelRegistry.init(testing.allocator, io, discovery, 3, 0, null);
        defer reg.deinit();
        reg.settings_path = no_settings;
        try reg.setDefault("alpha");

        const beta = reg.peek("beta") orelse return error.TestUnexpectedResult;
        const cfg = try testing.allocator.create(model_mod.ModelConfig);
        cfg.* = .{};
        beta.config = cfg;
        {
            reg.mutex.lockUncancelable(io);
            defer reg.mutex.unlock(io);
            reg.markReadyLocked(beta, 1024);
        }
        try testing.expectEqualStrings("alpha", reg.default_id);

        try tmp.dir.deleteTree(io, "alpha");
        const stats = try reg.rescan();
        try testing.expectEqual(@as(u32, 1), stats.removed);
        try testing.expectEqualStrings("beta", reg.default_id);
        try testing.expectEqual(DefaultSource.promoted, reg.default_source);
        try testing.expectEqualStrings("beta", (try reg.resolveEntry("sushi")).id);
    }
}

test "R4M-10: newFolderIdLocked normalizes repeated slashes cleanly when basename collides" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "org1/model");
    try tmp.dir.createDirPath(io, "org2/model");
    try tmp.dir.writeFile(io, .{ .sub_path = "org1/model/config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "org2/model/config.json", .data = "{}" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buf[0..try tmp.dir.realPath(io, &root_buf)];

    const p1 = try std.fmt.allocPrint(testing.allocator, "{s}/org1/model", .{root});
    defer testing.allocator.free(p1);
    const p2_dup_slash = try std.fmt.allocPrint(testing.allocator, "{s}/org2//model", .{root});
    defer testing.allocator.free(p2_dup_slash);

    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();

    const e1 = try reg.registerLaunchFolder(p1);
    try testing.expectEqualStrings("model", e1.id);

    const e2 = try reg.registerLaunchFolder(p2_dup_slash);
    try testing.expectEqualStrings("org2/model", e2.id);
}

test "R5B-03: planEvictionsLocked counts full static-ledger floor when l.seen exceeds bytes_resident" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Explicit 100-unit cap (`--max-resident-mem`).
    // Donor A has resident weight bytes = 50, l.seen = 60 (+10 D97 arena + static pool from holdWhole),
    // and sealed non-cedable floor = 65 (post_cede_limit = 65).
    // Incoming Model B needs 40. True post-cede need is 65 + 40 = 105 > 100, so Donor A must be evicted.
    var reg = try ModelRegistry.init(testing.allocator, io, null, 10, 100, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;

    const donor_a = try LedgerStub.make(reg, "donor_a", 50, 95);
    defer donor_a.release();
    try donor_a.ledger.reserve(.weights, 10, null);
    donor_a.ledger.holdWhole(60);
    donor_a.ledger.sealFloor(60, 131_072, 131_072, 65);
    donor_a.ledger.publish();

    try testing.expectEqual(@as(u64, 65), donor_a.ledger.cedeSnapshot().post_cede_limit);
    try testing.expectEqual(@as(u64, 15), ledgerUnseenOf(donor_a.entry));

    const incoming_b = try reg.registerStub("incoming_b", "/tmp/incoming_b", 40);
    reg.mutex.lockUncancelable(io);
    defer reg.mutex.unlock(io);
    try testing.expect(reg.tryBeginLoadLocked(incoming_b));
    reg.reserveLoadWithLedgerLocked(incoming_b, 40, true);
    defer reg.markUnloadedLocked(incoming_b);

    var buf: [8]*LoadedModel = undefined;
    const evict_n = reg.planEvictionsLocked(incoming_b.id, &buf);
    try testing.expectEqual(@as(?usize, 1), evict_n);
    try testing.expectEqualStrings("donor_a", buf[0].id);
    reg.unmarkEvictingLocked(buf[0]);
}

test "resolveFastModel: covers all 5 modes, headroom boundary, ledger floor, count cap, and runtime eviction safety" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 180, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = false;
    reg.static_ceiling_bytes = 220;

    // Primary model A on static ledger: bill 55, budget 215, floor 65, parked 15 -> post-cede commitment = 65.
    // Remaining headroom under static_ceiling_bytes (220) is 220 - 65 = 155.
    const primary = try LedgerStub.make(reg, "primary_model", 55, 215);
    defer primary.release();
    primary.ledger.sealFloor(55, 131_072, 131_072, 65);
    try primary.ledger.reserve(.parked, 15, null);
    primary.ledger.publish();

    // 1. default_primary: unset or empty configured fast_model uses primary_id.
    const r_unset = reg.resolveFastModel(null, "primary_model");
    try testing.expectEqual(FastModelMode.default_primary, r_unset.mode);
    try testing.expect(r_unset.configured == null);
    try testing.expectEqualStrings("primary_model", r_unset.active.?);

    const r_empty = reg.resolveFastModel("", "primary_model");
    try testing.expectEqual(FastModelMode.default_primary, r_empty.mode);
    try testing.expect(r_empty.configured == null);
    try testing.expectEqualStrings("primary_model", r_empty.active.?);

    // 2. fallback_not_found: unknown fast_model falls back to primary_id.
    const r_missing = reg.resolveFastModel("no-such-fast-model", "primary_model");
    try testing.expectEqual(FastModelMode.fallback_not_found, r_missing.mode);
    try testing.expectEqualStrings("no-such-fast-model", r_missing.configured.?);
    try testing.expectEqualStrings("primary_model", r_missing.active.?);

    // 3. explicit_autoloaded vs fallback_no_headroom at exact headroom boundary (155 fits, 156 overflows).
    const fast_small = try reg.registerStub("fast_small", "/tmp/fast_small", 100);
    const r_exact_fit = reg.resolveFastModelWithProbe("fast_small", "primary_model", .{ .estimate_bytes = 155, .on_ledger = true });
    try testing.expectEqual(FastModelMode.explicit_autoloaded, r_exact_fit.mode);
    try testing.expectEqualStrings("fast_small", r_exact_fit.configured.?);
    try testing.expectEqualStrings("fast_small", r_exact_fit.active.?);

    const r_over_by_one = reg.resolveFastModelWithProbe("fast_small", "primary_model", .{ .estimate_bytes = 156, .on_ledger = true });
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_over_by_one.mode);
    try testing.expectEqualStrings("fast_small", r_over_by_one.configured.?);
    try testing.expectEqualStrings("primary_model", r_over_by_one.active.?);
    // Primary model MUST remain untouched & ready (never evicted!).
    try testing.expectEqual(LoadState.ready, primary.entry.state);

    // Off-ledger fast model enforces max_resident_mem (180) as well as static_ceiling_bytes (220).
    const r_nl_fit = reg.resolveFastModelWithProbe("fast_small", "primary_model", .{ .estimate_bytes = 155, .on_ledger = false });
    try testing.expectEqual(FastModelMode.explicit_autoloaded, r_nl_fit.mode);
    const r_nl_over = reg.resolveFastModelWithProbe("fast_small", "primary_model", .{ .estimate_bytes = 181, .on_ledger = false });
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_nl_over.mode);

    // Count cap boundary: max_resident_models == 1 refuses autoload beside loaded primary.
    reg.max_resident_models = 1;
    const r_count_cap = reg.resolveFastModelWithProbe("fast_small", "primary_model", .{ .estimate_bytes = 10, .on_ledger = true });
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_count_cap.mode);
    try testing.expectEqualStrings("primary_model", r_count_cap.active.?);
    reg.max_resident_models = 3;

    // Unknown bytes_on_disk (null) fails closed to fallback_no_headroom when no explicit estimate is supplied.
    _ = try reg.registerStub("fast_unknown_size", "/tmp/fast_unknown_size", null);
    const r_unknown = reg.resolveFastModel("fast_unknown_size", "primary_model");
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_unknown.mode);
    try testing.expectEqualStrings("primary_model", r_unknown.active.?);

    // 4. explicit_loaded: once fast_small is loaded (.ready), it resolves immediately even at 0 headroom!
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markReadyLocked(fast_small, 155);
    }
    const r_loaded = reg.resolveFastModel("fast_small", "primary_model");
    try testing.expectEqual(FastModelMode.explicit_loaded, r_loaded.mode);
    try testing.expectEqualStrings("fast_small", r_loaded.active.?);

    // 5. Runtime eviction safety: simulate a later user load evicting fast_small and filling memory with big_model.
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markEvictingLocked(fast_small);
        // While evicting, resolution already falls back safely to primary_model.
    }
    const r_evicting = reg.resolveFastModel("fast_small", "primary_model");
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_evicting.mode);
    try testing.expectEqualStrings("primary_model", r_evicting.active.?);

    const big = try reg.registerStub("big_model", "/tmp/big_model", 150);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        const old_bytes = fast_small.bytes_resident;
        fast_small.bytes_resident = 0;
        reg.accountEvictedLocked(old_bytes);
        reg.finalizeEvictionLocked(fast_small);
        reg.markReadyLocked(big, 150);
    }
    // Now primary (floor 65) + big (150) = 215, leaving only 5 bytes (< fast_small's 110 default estimate).
    const r_after_evict = reg.resolveFastModel("fast_small", "big_model");
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_after_evict.mode);
    try testing.expectEqualStrings("fast_small", r_after_evict.configured.?);
    try testing.expectEqualStrings("big_model", r_after_evict.active.?);
    try testing.expect(!reg.canFitBesideLoaded("fast_small", .{}));
}

test "resolveFastModel: in-flight loading reservation and error_state prevent oversubscription" {
    const io = std.Io.Threaded.global_single_threaded.io();
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 200, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;

    _ = try makeReadyStub(reg, "primary", 80);
    const inflight = try reg.registerStub("inflight", "/tmp/inflight", 70);
    const fast = try reg.registerStub("fast", "/tmp/fast", 60); // default estimate = 66

    // Without in-flight reservation: 80 + 66 = 146 <= 200 -> fits.
    try testing.expectEqual(FastModelMode.explicit_autoloaded, reg.resolveFastModel("fast", "primary").mode);

    // Reserve 70 for in-flight load: 80 + 70 + 66 = 216 > 200 -> fallback_no_headroom.
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expect(reg.tryBeginLoadLocked(inflight));
        reg.reserveLoadLocked(inflight, 70);
    }
    try testing.expectEqual(FastModelMode.fallback_no_headroom, reg.resolveFastModel("fast", "primary").mode);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markUnloadedLocked(inflight);
        _ = inflight.refcount.fetchSub(1, .acq_rel);
        reg.markErrorLocked(fast, "InsufficientMemory");
    }
    // Failed fast model stays on fallback_no_headroom instead of retrying blindly.
    const r_err = reg.resolveFastModel("fast", "primary");
    try testing.expectEqual(FastModelMode.fallback_no_headroom, r_err.mode);
    try testing.expectEqualStrings("primary", r_err.active.?);
}

test "resolveFastModel: enforces static_ceiling_bytes under --max-resident-mem 0, proportional sub-1GiB reserve, and fallback log dedup" {
    const io = std.Io.Threaded.global_single_threaded.io();
    // Simulate `--max-resident-mem 0`: max_resident_mem == 0, mem_cap_binds_alone == true, static_ceiling_bytes > 0.
    var reg = try ModelRegistry.init(testing.allocator, io, null, 3, 0, null);
    defer reg.deinit();
    reg.mem_cap_binds_alone = true;
    reg.static_ceiling_bytes = 220;

    const primary = try makeReadyStub(reg, "primary", 100);
    const fast_a = try reg.registerStub("fast_a", "/tmp/fast_a", 100);
    const fast_b = try reg.registerStub("fast_b", "/tmp/fast_b", 100);

    // Exact ceiling boundary under `--max-resident-mem 0`: 100 + 120 = 220 fits; 100 + 121 = 221 refuses.
    try testing.expectEqual(
        FastModelMode.explicit_autoloaded,
        reg.resolveFastModelWithProbe("fast_a", "primary", .{ .estimate_bytes = 120, .on_ledger = true }).mode,
    );
    try testing.expectEqual(
        FastModelMode.fallback_no_headroom,
        reg.resolveFastModelWithProbe("fast_a", "primary", .{ .estimate_bytes = 121, .on_ledger = true, .log_fallback = true }).mode,
    );
    const tok_a1 = reg.fast_fallback_logged_token.load(.acquire);
    try testing.expect(tok_a1 != 0);

    // Repeated fallback with identical (residency_gen, fast_id) keeps token unchanged.
    _ = reg.resolveFastModelWithProbe("fast_a", "primary", .{ .estimate_bytes = 121, .on_ledger = true, .log_fallback = true });
    try testing.expectEqual(tok_a1, reg.fast_fallback_logged_token.load(.acquire));

    // Switching fast_model to a different oversized model produces a new dedup token.
    _ = reg.resolveFastModelWithProbe("fast_b", "primary", .{ .estimate_bytes = 121, .on_ledger = true, .log_fallback = true });
    const tok_b = reg.fast_fallback_logged_token.load(.acquire);
    try testing.expect(tok_b != tok_a1);

    // Evicting/unloading a model bumps residency_gen even without loading a new one, rotating the dedup token.
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.markEvictingLocked(primary);
        primary.bytes_resident = 0;
        reg.accountEvictedLocked(100);
        reg.finalizeEvictionLocked(primary);
    }
    _ = reg.resolveFastModelWithProbe("fast_b", "primary", .{ .estimate_bytes = 221, .on_ledger = true, .log_fallback = true });
    const tok_b_after_evict = reg.fast_fallback_logged_token.load(.acquire);
    try testing.expect(tok_b_after_evict != tok_b);

    // Proportional sub-1 GiB reserve: 512 MiB pack adds 10% + 128 MiB reserve (disk / 4 < 512 MiB cap),
    // while 4 GiB pack caps extra reserve at DEFAULT_FAST_MODEL_KV_RESERVE_BYTES (512 MiB).
    const half_gib = try reg.registerStub("half_gib", "/tmp/half_gib", 512 << 20);
    const four_gib = try reg.registerStub("four_gib", "/tmp/four_gib", 4 << 30);
    try testing.expectEqual(
        (512 << 20) + ((512 << 20) / 10) + (128 << 20),
        sut.defaultFastModelEstimateBytes(half_gib, 0),
    );
    try testing.expectEqual(
        (4 << 30) + ((4 << 30) / 10) + sut.DEFAULT_FAST_MODEL_KV_RESERVE_BYTES,
        sut.defaultFastModelEstimateBytes(four_gib, 0),
    );
    _ = fast_a;
    _ = fast_b;
}

test "kv offload configuration failures allow a retry" {
    try std.testing.expect(sut.LoadAttempt.isRefusal(error.KvOffloadDirInvalid));
    try std.testing.expect(sut.LoadAttempt.isRefusal(error.KvOffloadSlabTooSmall));
}

test "issue #1155: registerLaunchFolderWithAlias registers, renames discovered entries, survives rescan, and refuses multi-model conflicts" {
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const served_type = @import("arch/registry.zig").served_model_types[0];
    const cfg_json = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"quantization\":{{\"bits\":4,\"group_size\":64}}}}", .{served_type});
    defer a.free(cfg_json);

    try tmp.dir.createDirPath(io, "root/beamster/ModelA");
    try tmp.dir.createDirPath(io, "root/beamster/ModelB");
    try tmp.dir.createDirPath(io, "external/SoloPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/beamster/ModelA/config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/beamster/ModelA/model.safetensors", .data = "0123" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/beamster/ModelB/config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/beamster/ModelB/model.safetensors", .data = "4567" });
    try tmp.dir.writeFile(io, .{ .sub_path = "external/SoloPack/config.json", .data = cfg_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "external/SoloPack/model.safetensors", .data = "89ab" });

    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = root_buf[0..try tmp.dir.realPath(io, &root_buf)];
    const models_root = try std.fmt.allocPrint(a, "{s}/root", .{base});
    defer a.free(models_root);
    const model_a_path = try std.fmt.allocPrint(a, "{s}/root/beamster/ModelA", .{base});
    defer a.free(model_a_path);
    const solo_path = try std.fmt.allocPrint(a, "{s}/external/SoloPack", .{base});
    defer a.free(solo_path);

    // 1. Standalone --model folder outside discovery gets registered directly under alias.
    {
        var reg = try ModelRegistry.init(a, io, null, 3, 0, null);
        defer reg.deinit();
        const entry = try reg.registerLaunchFolderWithAlias(solo_path, "claude-sonnet-4-5");
        try reg.setDefault(entry.id);
        try testing.expectEqualStrings("claude-sonnet-4-5", entry.id);
        try testing.expectEqualStrings("claude-sonnet-4-5", reg.default_id);
        try testing.expectEqual(entry, reg.peek("claude-sonnet-4-5").?);
        try testing.expect(reg.peek("SoloPack") == null);
        try testing.expectEqual(entry, reg.peekByPath(solo_path).?);
        try testing.expectEqual(entry, try reg.resolveEntry(""));
        try testing.expectEqual(entry, try reg.resolveEntry("sushi"));
        try testing.expectEqual(entry, try reg.resolveEntry("claude-sonnet-4-5"));
        try expectError(error.UnknownModelId, reg.resolveEntry("SoloPack"));
    }

    // 2. Discovered folder gets renamed in-place to alias, survives rescan without duplication,
    //    and another discovered model's ID refuses alias conflicts.
    {
        const disc = try model_discovery.discoverModels(io, a, models_root);
        var reg = try ModelRegistry.init(a, io, disc, 3, 0, null);
        defer reg.deinit();

        // Conflict with another discovered model refuses cleanly without mutating registry.
        try expectError(error.AliasConflict, reg.registerLaunchFolderWithAlias(model_a_path, "beamster/ModelB"));
        try testing.expect(reg.peek("beamster/ModelA") != null);
        try testing.expect(reg.peek("beamster/ModelB") != null);
        try testing.expectEqual(@as(usize, 2), reg.entries.count());

        // Passing the entry's own existing ID is an idempotent no-op.
        const same = try reg.registerLaunchFolderWithAlias(model_a_path, "beamster/ModelA");
        try testing.expectEqualStrings("beamster/ModelA", same.id);

        // Renaming to a non-conflicting alias replaces the old discovery key and preserves other entries.
        const aliased = try reg.registerLaunchFolderWithAlias(model_a_path, "openai/gpt-4o");
        try reg.setDefault(aliased.id);
        try testing.expectEqualStrings("openai/gpt-4o", aliased.id);
        try testing.expectEqualStrings("openai/gpt-4o", reg.default_id);
        try testing.expectEqual(@as(usize, 2), reg.entries.count());
        try testing.expect(reg.peek("beamster/ModelA") == null);
        try testing.expectEqual(aliased, reg.peek("openai/gpt-4o").?);
        try testing.expect(reg.peek("beamster/ModelB") != null);

        // Rescanning the root reconciles by FolderId, preserving the alias with no duplicate ModelA row.
        const res = try reg.rescanWithSettings("/nonexistent/settings.json");
        try testing.expectEqual(@as(u32, 0), res.added);
        try testing.expectEqual(@as(u32, 0), res.removed);
        try testing.expectEqual(@as(usize, 2), reg.entries.count());
        try testing.expectEqual(aliased, reg.peek("openai/gpt-4o").?);
        try testing.expect(reg.peek("beamster/ModelA") == null);

        // External folder colliding with an existing registered ID also refuses with AliasConflict.
        try expectError(error.AliasConflict, reg.registerLaunchFolderWithAlias(solo_path, "beamster/ModelB"));
        try expectError(error.AliasConflict, reg.registerLaunchFolderWithAlias(solo_path, "openai/gpt-4o"));
        // Empty alias is refused defensively so no unreachable empty key enters the map.
        try expectError(error.InvalidAlias, reg.registerLaunchFolderWithAlias(model_a_path, ""));
        try expectError(error.InvalidAlias, reg.registerLaunchFolderWithAlias(solo_path, ""));
    }
}

test "issue #1155: registerLaunchFolderWithAlias rename is leak-free and rolls back cleanly on OOM" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "pack");
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const pack_path = try std.fmt.allocPrint(testing.allocator, "{s}/pack", .{base});
    defer testing.allocator.free(pack_path);

    const check = struct {
        fn run(allocator: std.mem.Allocator, p: []const u8) !void {
            var reg = try ModelRegistry.init(allocator, testing.io, null, 2, 0, null);
            defer reg.deinit();
            const entry = try reg.registerLaunchFolder(p);
            try reg.setDefault(entry.id);
            const renamed = try reg.registerLaunchFolderWithAlias(p, "gpt-4o");
            try testing.expectEqualStrings("gpt-4o", renamed.id);
            try testing.expectEqualStrings("gpt-4o", reg.default_id);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, check, .{pack_path});
}

test "model_registry.deleteModelWithSettings: deletes inside models_dir, unlinks symlinks safely, cleans saved settings, and refuses unsafe or busy targets" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "root/org/PackA");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/org/PackA/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/org/PackA/weights.bin", .data = "0123456789" });
    try tmp.dir.createDirPath(io, "root/StalePull");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/StalePull/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "root/StalePull/.pull-incomplete", .data = "" });
    try tmp.dir.createDirPath(io, "root/ActiveDl");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/ActiveDl/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.createDirPath(io, "external/RealTarget");
    try tmp.dir.writeFile(io, .{ .sub_path = "external/RealTarget/keep.txt", .data = "safe" });
    try tmp.dir.createDirPath(io, "external/OrgTarget/SubPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "external/OrgTarget/SubPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.createDirPath(io, "outside/OutsidePack");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/OutsidePack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.createDirPath(io, "root/HfPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/HfPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.createDirPath(io, "root/models--org--repo/snapshots/rev1");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/models--org--repo/snapshots/rev1/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.createDirPath(io, "root/BusyPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/BusyPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });

    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const root_path = try std.fmt.allocPrint(a, "{s}/root/", .{base});
    defer a.free(root_path);
    const pack_a_path = try std.fmt.allocPrint(a, "{s}/root/org/PackA", .{base});
    defer a.free(pack_a_path);
    const stale_pull_path = try std.fmt.allocPrint(a, "{s}/root/StalePull", .{base});
    defer a.free(stale_pull_path);
    const active_dl_path = try std.fmt.allocPrint(a, "{s}/root/ActiveDl", .{base});
    defer a.free(active_dl_path);
    const ext_target_path = try std.fmt.allocPrint(a, "{s}/external/RealTarget", .{base});
    defer a.free(ext_target_path);
    const ext_org_path = try std.fmt.allocPrint(a, "{s}/external/OrgTarget", .{base});
    defer a.free(ext_org_path);
    const link_pack_path = try std.fmt.allocPrint(a, "{s}/root/LinkedPack", .{base});
    defer a.free(link_pack_path);
    const symlink_org_pack_path = try std.fmt.allocPrint(a, "{s}/root/EvilOrg/SubPack", .{base});
    defer a.free(symlink_org_pack_path);
    const outside_path = try std.fmt.allocPrint(a, "{s}/outside/OutsidePack", .{base});
    defer a.free(outside_path);
    const hf_path = try std.fmt.allocPrint(a, "{s}/root/HfPack", .{base});
    defer a.free(hf_path);
    const hf_snap_path = try std.fmt.allocPrint(a, "{s}/root/models--org--repo/snapshots/rev1", .{base});
    defer a.free(hf_snap_path);
    const busy_path = try std.fmt.allocPrint(a, "{s}/root/BusyPack", .{base});
    defer a.free(busy_path);

    // Symlink inside root pointing to external/RealTarget, and intermediate symlinked <org> pointing outside root.
    try tmp.dir.symLink(io, ext_target_path, "root/LinkedPack", .{ .is_directory = true });
    try tmp.dir.symLink(io, ext_org_path, "root/EvilOrg", .{ .is_directory = true });

    const settings_json = try std.fmt.allocPrint(
        a,
        "{{\"server\":{{\"models_dir\":\"{s}\"}},\"{s}\":{{\"ctx_size\":32768}},\"{s}\":{{\"ctx_size\":16384}}}}",
        .{ root_path, pack_a_path, busy_path },
    );
    defer a.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "settings.json", .data = settings_json });
    const settings_path = try std.fmt.allocPrint(a, "{s}/settings.json", .{base});
    defer a.free(settings_path);

    var reg = try ModelRegistry.init(a, io, null, 2, 0, null);
    defer reg.deinit();

    const GateCtx = struct {
        var blocked_folder: FolderId = .unset;
        fn activeDownload(_: std.Io, folder: *const FolderId) bool {
            return blocked_folder.eql(folder);
        }
        fn strictLoadGate(test_io: std.Io, out: []u8, folder: *const FolderId) ?[]const u8 {
            const state = @import("pack_state.zig").of(test_io, folder.bytes());
            if (state.loadable()) return null;
            const n = @min(out.len, state.reason().len);
            @memcpy(out[0..n], state.reason()[0..n]);
            return out[0..n];
        }
    };
    GateCtx.blocked_folder = try FolderId.of(io, active_dl_path);
    defer GateCtx.blocked_folder = .unset;
    reg.load_gate = ModelRegistry.wrapLoadGate(GateCtx.strictLoadGate);
    reg.active_download_gate = ModelRegistry.wrapActiveDownloadGate(GateCtx.activeDownload);

    const e_a = try reg.registerStubWithArch("org/PackA", pack_a_path, 1234, "mistral5");
    e_a.bytes_total = 5678;
    _ = try reg.registerStubWithArch("StalePull", stale_pull_path, 100, "mistral5");
    _ = try reg.registerStubWithArch("ActiveDl", active_dl_path, 100, "mistral5");
    _ = try reg.registerStubWithArch("LinkedPack", link_pack_path, 100, "mistral5");
    _ = try reg.registerStubWithArch("EvilOrg/SubPack", symlink_org_pack_path, 100, "mistral5");
    _ = try reg.registerStubWithArch("OutsidePack", outside_path, 100, "mistral5");
    const e_hf = try reg.registerStubWithArch("HfPack", hf_path, 100, "mistral5");
    e_hf.from_hf_cache = true;
    _ = try reg.registerStubWithArch("HfSnapByPath", hf_snap_path, 100, "mistral5");
    const e_busy = try reg.registerStubWithArch("BusyPack", busy_path, 100, "mistral5");
    e_busy.state = .ready;
    _ = try reg.registerStubWithArch("RootItself", root_path, 100, "mistral5");

    // 1. HF cache entry (by flag OR snapshot path) refused; files intact.
    try expectError(error.HfCacheReadOnly, reg.deleteModelWithSettings(a, settings_path, "HfPack"));
    try testing.expect(reg.peek("HfPack") != null);
    _ = try tmp.dir.statFile(io, "root/HfPack/config.json", .{});
    try expectError(error.HfCacheReadOnly, reg.deleteModelWithSettings(a, settings_path, "HfSnapByPath"));
    _ = try tmp.dir.statFile(io, "root/models--org--repo/snapshots/rev1/config.json", .{});

    // 2. Folder outside active models_dir, intermediate symlinked <org>, and root itself refused; files intact.
    try expectError(error.OutsideModelsDir, reg.deleteModelWithSettings(a, settings_path, "OutsidePack"));
    _ = try tmp.dir.statFile(io, "outside/OutsidePack/config.json", .{});
    try expectError(error.OutsideModelsDir, reg.deleteModelWithSettings(a, settings_path, "EvilOrg/SubPack"));
    _ = try tmp.dir.statFile(io, "external/OrgTarget/SubPack/config.json", .{});
    try expectError(error.OutsideModelsDir, reg.deleteModelWithSettings(a, settings_path, "RootItself"));

    // 3. Ready/busy entry and active download refused; files intact.
    try expectError(error.ModelBusy, reg.deleteModelWithSettings(a, settings_path, "BusyPack"));
    try expectError(error.DownloadInProgress, reg.deleteModelWithSettings(a, settings_path, "ActiveDl"));
    _ = try tmp.dir.statFile(io, "root/ActiveDl/config.json", .{});

    // 4. Unknown id refused.
    try expectError(error.UnknownModelId, reg.deleteModelWithSettings(a, settings_path, "NoSuchModel"));

    // 5. Valid delete inside root removes pack dir + empty <org> dir, prunes saved overrides, and retires entry.
    const del_a = try reg.deleteModelWithSettings(a, settings_path, "org/PackA");
    defer a.free(del_a.id);
    try testing.expectEqualStrings("org/PackA", del_a.id);
    try testing.expectEqual(@as(u64, 5678), del_a.freed_bytes);
    try testing.expect(reg.peek("org/PackA") == null);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "root/org/PackA", .{}));
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "root/org", .{}));
    {
        var loaded = model_settings.load(a, io, settings_path);
        defer loaded.deinit();
        try testing.expect(loaded.lookup(pack_a_path).isEmpty());
        try testing.expectEqual(@as(?u32, 16384), loaded.lookup(busy_path).ctx_size);
    }

    // 6. Stale `.pull-incomplete` with NO active download job is still deletable (even with load_gate set!).
    const del_stale = try reg.deleteModelWithSettings(a, settings_path, "StalePull");
    defer a.free(del_stale.id);
    try testing.expect(reg.peek("StalePull") == null);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "root/StalePull", .{}));

    // 7. Symlinked pack inside root unlinks ONLY the symlink, leaving external/RealTarget intact and freeing 0 bytes!
    const del_link = try reg.deleteModelWithSettings(a, settings_path, "LinkedPack");
    defer a.free(del_link.id);
    try testing.expectEqual(@as(u64, 0), del_link.freed_bytes);
    try testing.expect(reg.peek("LinkedPack") == null);
    try expectError(error.FileNotFound, tmp.dir.statFile(io, "root/LinkedPack", .{ .follow_symlinks = false }));
    _ = try tmp.dir.statFile(io, "external/RealTarget/keep.txt", .{});

    // 8. Directory pack with linked shards subtracts `bytes_linked` from `freed_bytes`, and advances `walk_applied`.
    try tmp.dir.createDirPath(io, "root/LinkedShardsPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/LinkedShardsPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    const linked_shards_path = try std.fmt.allocPrint(a, "{s}/root/LinkedShardsPack", .{base});
    defer a.free(linked_shards_path);
    const e_linked_shards = try reg.registerStubWithArch("LinkedShardsPack", linked_shards_path, 4000, "mistral5");
    e_linked_shards.bytes_total = 5000;
    e_linked_shards.bytes_linked = 3500;
    const stale_read = blk: {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        break :blk reg.beginReadLocked();
    };
    const del_shards = try reg.deleteModelWithSettings(a, settings_path, "LinkedShardsPack");
    defer a.free(del_shards.id);
    try testing.expectEqual(@as(u64, 1500), del_shards.freed_bytes);
    try testing.expect(reg.walk_applied > stale_read);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expect((try reg.applyWalkLocked(stale_read, &.{}, &.{})) == null);
    }

    // 9. Already-trashed `<org>` parent inside writable root retires cleanly (0 freed) instead of OutsideModelsDir;
    //    missing parent outside writable root is still refused with OutsideModelsDir.
    try tmp.dir.createDirPath(io, "root/GoneOrg/GonePack");
    const gone_pack_path = try std.fmt.allocPrint(a, "{s}/root/GoneOrg/GonePack", .{base});
    defer a.free(gone_pack_path);
    _ = try reg.registerStubWithArch("GoneOrg/GonePack", gone_pack_path, 2048, "mistral5");
    try tmp.dir.deleteTree(io, "root/GoneOrg");
    const del_gone_org = try reg.deleteModelWithSettings(a, settings_path, "GoneOrg/GonePack");
    defer a.free(del_gone_org.id);
    try testing.expectEqual(@as(u64, 0), del_gone_org.freed_bytes);
    try testing.expect(reg.peek("GoneOrg/GonePack") == null);

    const outside_gone_path = try std.fmt.allocPrint(a, "{s}/outside/MissingOrg/MissingPack", .{base});
    defer a.free(outside_gone_path);
    _ = try reg.registerStubWithArch("OutsideMissing", outside_gone_path, 100, "mistral5");
    try expectError(error.OutsideModelsDir, reg.deleteModelWithSettings(a, settings_path, "OutsideMissing"));

    // 10. A reserved retirement slot held by an in-flight deleter is never consumed by a concurrent rescan retirement.
    try tmp.dir.createDirPath(io, "root/RescanVictim");
    try tmp.dir.writeFile(io, .{ .sub_path = "root/RescanVictim/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    const victim_path = try std.fmt.allocPrint(a, "{s}/root/RescanVictim", .{base});
    defer a.free(victim_path);
    _ = try reg.registerStubWithArch("RescanVictim", victim_path, 100, "mistral5");
    try tmp.dir.deleteTree(io, "root/RescanVictim");
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        const exact = reg.retired.items.len + 1;
        try reg.retired.ensureTotalCapacityPrecise(a, exact);
        reg.retired_reserved = 1;
    }
    defer {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        reg.retired_reserved = 0;
    }
    _ = try reg.rescanWithSettings(settings_path);
    try testing.expect(reg.peek("RescanVictim") == null);
    try testing.expect(reg.retired.capacity - reg.retired.items.len >= 1);
}

test "model_registry.pruneVanishedOnDisk & rescan: drops trashed folder/config/params/weights even with downloads.loadGate wired, and never re-adds ghosts" {
    try test_note.needArchs(&.{"mistral5"});
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "models/TrashedDir");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedDir/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedDir/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "models/TrashedWeights");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedWeights/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedWeights/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "models/TrashedConfig");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedConfig/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedConfig/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "models/TrashedParams");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedParams/params.json", .data = "{\"hybrid_layer_pattern\":\"M\",\"gdp\":{}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/TrashedParams/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/shard.bin", .data = "abc" });
    try tmp.dir.createDirPath(io, "models/DanglingLink");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/DanglingLink/config.json", .data = "{\"model_type\":\"mistral5\"}" });

    try tmp.dir.createDirPath(io, "models/RescanTrashedWeights");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/RescanTrashedWeights/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/RescanTrashedWeights/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "models/LoadedPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/LoadedPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/LoadedPack/model.safetensors", .data = "abc" });

    try tmp.dir.createDirPath(io, "models/IntactPack");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/IntactPack/config.json", .data = "{\"model_type\":\"mistral5\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/IntactPack/model.safetensors", .data = "abc" });

    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const models_root = try std.fmt.allocPrint(a, "{s}/models", .{base});
    defer a.free(models_root);
    const blob_path = try std.fmt.allocPrint(a, "{s}/blobs/shard.bin", .{base});
    defer a.free(blob_path);
    try tmp.dir.symLink(io, blob_path, "models/DanglingLink/model.safetensors", .{});

    const p_synthetic = try std.fmt.allocPrint(a, "{s}/never-existed-synthetic", .{base});
    defer a.free(p_synthetic);

    const settings_json = try std.fmt.allocPrint(a, "{{\"server\":{{\"models_dir\":\"{s}\"}}}}", .{models_root});
    defer a.free(settings_json);
    try tmp.dir.writeFile(io, .{ .sub_path = "settings.json", .data = settings_json });
    const settings_path = try std.fmt.allocPrint(a, "{s}/settings.json", .{base});
    defer a.free(settings_path);

    const disc = try model_discovery.discoverModelsMany(io, a, &.{models_root});
    var reg = try ModelRegistry.init(a, io, disc, 2, 0, null);
    defer reg.deinit();

    // Wire a production-faithful `load_gate` (`pack_state.of` returns non-null on trashed/missing folders!)
    // plus an idle `active_download_gate` so we verify trashed folders are NEVER mistaken for active downloads.
    const ProdGate = struct {
        fn loadGate(test_io: std.Io, out: []u8, folder: *const FolderId) ?[]const u8 {
            const state = @import("pack_state.zig").of(test_io, folder.bytes());
            if (state.loadable()) return null;
            const n = @min(out.len, state.reason().len);
            @memcpy(out[0..n], state.reason()[0..n]);
            return out[0..n];
        }
        fn activeDownload(_: std.Io, _: *const FolderId) bool {
            return false;
        }
    };
    reg.load_gate = ModelRegistry.wrapLoadGate(ProdGate.loadGate);
    reg.active_download_gate = ModelRegistry.wrapActiveDownloadGate(ProdGate.activeDownload);

    reg.peek("LoadedPack").?.state = .ready;
    // Also register a synthetic stub whose path never existed on disk: prune must leave it alone.
    _ = try reg.registerStubWithArch("SyntheticStub", p_synthetic, 16, "mistral5");

    // All real packs intact: prune removes nothing.
    try testing.expectEqual(@as(u32, 0), reg.pruneVanishedOnDisk(true));

    // Simulate Finder Trash operations:
    try tmp.dir.deleteTree(io, "models/TrashedDir");
    try tmp.dir.deleteFile(io, "models/TrashedWeights/model.safetensors");
    try tmp.dir.deleteFile(io, "models/TrashedConfig/config.json");
    try tmp.dir.deleteFile(io, "models/TrashedParams/params.json");
    try tmp.dir.deleteFile(io, "blobs/shard.bin");
    try tmp.dir.deleteTree(io, "models/LoadedPack");

    const stale_prune_read = blk: {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        break :blk reg.beginReadLocked();
    };
    try testing.expectEqual(@as(u32, 5), reg.pruneVanishedOnDisk(true));
    try testing.expect(reg.walk_applied > stale_prune_read);
    {
        reg.mutex.lockUncancelable(io);
        defer reg.mutex.unlock(io);
        try testing.expect((try reg.applyWalkLocked(stale_prune_read, &.{}, &.{})) == null);
    }
    try testing.expect(reg.peek("TrashedDir") == null);
    try testing.expect(reg.peek("TrashedWeights") == null);
    try testing.expect(reg.peek("TrashedConfig") == null);
    try testing.expect(reg.peek("TrashedParams") == null);
    try testing.expect(reg.peek("DanglingLink") == null);
    try testing.expect(reg.peek("LoadedPack") != null);
    try testing.expect(reg.peek("IntactPack") != null);
    try testing.expect(reg.peek("SyntheticStub") != null);

    // Unreadable directory (AccessDenied, not FileNotFound/NotDir) is indeterminate and must NOT be pruned.
    var intact_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const intact_z = try std.fmt.bufPrintSentinel(&intact_path_buf, "{s}/models/IntactPack", .{base}, 0);
    if (std.c.chmod(intact_z.ptr, 0) == 0) {
        defer _ = std.c.chmod(intact_z.ptr, 0o755);
        // Skip assertion if running as root where openDir still succeeds despite mode 000.
        if (tmp.dir.openDir(io, "models/IntactPack", .{ .iterate = true })) |d| {
            var dir = d;
            dir.close(io);
        } else |err| if (err == error.AccessDenied) {
            try testing.expectEqual(@as(u32, 0), reg.pruneVanishedOnDisk(true));
            try testing.expect(reg.peek("IntactPack") != null);
        }
    }

    // Rescan must ALSO drop a model whose .safetensors were trashed (leaving config.json behind) AND
    // must NOT re-add TrashedWeights / DanglingLink.
    try tmp.dir.deleteFile(io, "models/RescanTrashedWeights/model.safetensors");
    const rescanned = try reg.rescanWithSettings(settings_path);
    try testing.expectEqual(@as(u32, 0), rescanned.added);
    try testing.expect(reg.peek("RescanTrashedWeights") == null);
    try testing.expect(reg.peek("TrashedWeights") == null);
    try testing.expect(reg.peek("DanglingLink") == null);
    try testing.expect(reg.peek("IntactPack") != null);
}

test "ModelRegistry: markReadyLocked syncs off_ledger_resident_bytes to both entry.config and trunk.config" {
    const arch_handle = @import("arch/handle.zig");
    const Trunk = @import("trunk.zig").Trunk;
    const GiB: u64 = 1 << 30;

    const reg = try ModelRegistry.init(testing.allocator, testing.io, null, 4, 0, null);
    defer reg.deinit();

    const entry = try reg.registerStub("off-ledger-trunk", "/tmp/off-ledger-trunk", 38 * GiB);
    var entry_cfg: ModelConfig = .{ .model_type = "deepseek_v4" };
    var xfm: Trunk = undefined;
    xfm.config = entry_cfg;
    entry.config = &entry_cfg;
    entry.handle = arch_handle.fixtureHandle(&xfm);
    defer {
        entry.handle = null;
        entry.config = null;
    }

    reg.mutex.lockUncancelable(testing.io);
    reg.markReadyLocked(entry, 38 * GiB);
    reg.mutex.unlock(testing.io);

    try testing.expectEqual(38 * GiB, reg.off_ledger_resident_bytes.load(.acquire));
    try testing.expectEqual(38 * GiB, @atomicLoad(u64, &entry_cfg.off_ledger_resident_bytes, .acquire));
    try testing.expectEqual(38 * GiB, @atomicLoad(u64, &xfm.config.off_ledger_resident_bytes, .acquire));

    reg.mutex.lockUncancelable(testing.io);
    reg.finalizeEvictionLocked(entry);
    reg.mutex.unlock(testing.io);

    try testing.expectEqual(@as(u64, 0), reg.off_ledger_resident_bytes.load(.acquire));
    try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &entry_cfg.off_ledger_resident_bytes, .acquire));
    try testing.expectEqual(@as(u64, 0), @atomicLoad(u64, &xfm.config.off_ledger_resident_bytes, .acquire));
}
