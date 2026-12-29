//! Scheduler-coupled unit tests for `vision_queue.zig` (kept out of `vision_queue.zig`
//! so `media.o` stays completely free of `scheduler/*`, `model_registry.zig`, and `billing/*`).
const std = @import("std");
const mlx = @import("tensor.zig");
const trunk = @import("trunk.zig");
const model_mod = @import("model.zig");
const chat_mod = @import("text_chat.zig").chat;
const model_registry_mod = @import("model_registry.zig");
const log = @import("log.zig");
const mt = @import("media_types.zig");
const media_state = @import("media_state.zig");
const vq = @import("vision_queue.zig");
const scheduler_state = @import("scheduler/state.zig");
const scheduler_mod = @import("scheduler.zig");
const expectError = @import("test_expect.zig").expectError;

const testing = std.testing;
const ModelConfig = model_mod.ModelConfig;
const VisionEncoder = mt.VisionEncoder;
const LoadedModel = model_registry_mod.LoadedModel;
const Scheduler = scheduler_state.Scheduler;
const Slot = scheduler_state.Slot;
const destroyAbandoned = scheduler_mod.destroyAbandoned;
const submitTestScheduler = scheduler_state.submitTestScheduler;
const takeOrphanedVisionLocked = scheduler_mod.takeOrphanedVisionLocked;
const takeTeardownLocked = scheduler_mod.takeTeardownLocked;

const DeferredMedia = mt.DeferredMedia;
const MediaBlock = mt.MediaBlock;
const MediaRefusal = mt.MediaRefusal;
const MediaSkip = mt.MediaSkip;
const skippedMedia = mt.skippedMedia;
const MediaEncode = vq.MediaEncode;
const encodeMediaAfterRestore = vq.encodeMediaAfterRestore;
const VisionImagePixels = vq.VisionImagePixels;
const VisionVideoPixels = vq.VisionVideoPixels;
const VisionEncodeRequest = vq.VisionEncodeRequest;
const EncodeRun = vq.EncodeRun;
const runVisionEncode = vq.runVisionEncode;
const freeVisionArray = mt.freeVisionArray;
const orphan_vision_cap = mt.orphan_vision_cap;
const vision_headroom_error = mt.vision_headroom_error;
const encode_cancelled_error = mt.encode_cancelled_error;
const decode_workers = mt.decode_workers;

test "a cleanup allocation failure never frees MLX on the connection thread" {
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn complete(sch: *Scheduler, slots: []const *Slot) void {
            for (slots) |slot| sch.complete(slot);
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    Probe.frees = 0;
    Probe.off_thread_frees = 0;
    mt.setSlotVisionFreeTestHook(Probe.free);
    defer mt.setSlotVisionFreeTestHook(null);
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    const allocator = failing.allocator();
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(allocator, 2);
    defer sch.pending.deinit(allocator);
    defer sch.decoding.deinit(allocator);
    defer sch.deinitCleanupQueueForTest();
    defer sch.prefilling.deinit(allocator);
    for (0..12) |_| {
        failing.fail_index = std.math.maxInt(usize);
        failing.resize_fail_index = std.math.maxInt(usize);
        var slots: [2]*Slot = undefined;
        for (&slots) |*slot| slot.* = try sch.submit(.{
            .model = &model,
            .prompt_ids = &.{1},
            .sampling = .{},
            .eos_token_ids = &.{},
            .max_tokens = 1,
            .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
        });
        failing.fail_index = failing.alloc_index;
        failing.resize_fail_index = failing.resize_index;
        const conn = try std.Thread.spawn(.{}, Probe.complete, .{ &sch, &slots });
        conn.join();
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
        try testing.expectEqual(@as(usize, 0), Probe.frees);
        try testing.expectEqual(@as(usize, 0), sch.in_flight);
    }
    var queued_count: usize = 0;
    var cur = sch.cleanup_head;
    while (cur) |s| : (cur = s.cleanup_next) queued_count += 1;
    try testing.expectEqual(@as(usize, 24), queued_count);
    sch.deinitCleanupQueueForTest();
    try testing.expectEqual(@as(usize, 24), Probe.frees);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
}

test "an image request keeps its drafter: verify carries the M-RoPE positions, the drafter reads the sequence" {
    const Probe = struct {
        fn free(_: mlx.mlx_array) void {}
    };
    mt.setSlotVisionFreeTestHook(Probe.free);
    defer mt.setSlotVisionFreeTestHook(null);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var sch = submitTestScheduler(testing.allocator, 2);
    defer sch.pending.deinit(testing.allocator);
    defer sch.prefilling.deinit(testing.allocator);
    const slot = try sch.submit(.{
        .model = &model,
        .prompt_ids = &.{1},
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .enable_drafter = true,
        .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
    });
    try testing.expect(slot.enable_drafter);
    sch.complete(slot);
    var batch: [16]*Slot = undefined;
    const take = takeTeardownLocked(&sch, &batch);
    for (batch[0..take.cleanup_n]) |s| s.deinit();
    destroyAbandoned(take.abandoned);
}

test "a submit that fails once its slot is built hands the slot to the inference thread" {
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn submit(sch: *Scheduler, model: *LoadedModel, slot: *?*Slot, err: *?anyerror) void {
            slot.* = sch.submit(.{
                .model = model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            }) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    mt.setSlotVisionFreeTestHook(Probe.free);
    defer mt.setSlotVisionFreeTestHook(null);
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var handed_over: usize = 0;
    var fail_at: usize = 0;
    while (fail_at < 32) : (fail_at += 1) {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_at });
        const allocator = failing.allocator();
        var sch = submitTestScheduler(allocator, 2);
        defer sch.pending.deinit(allocator);
        defer sch.prefilling.deinit(allocator);
        Probe.frees = 0;
        Probe.off_thread_frees = 0;
        var slot: ?*Slot = null;
        var err: ?anyerror = null;
        const conn = try std.Thread.spawn(.{}, Probe.submit, .{ &sch, &model, &slot, &err });
        conn.join();
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
        if (slot) |s| sch.complete(s);
        // The inference thread's pass over what the connection left behind.
        var batch: [16]*Slot = undefined;
        const take = takeTeardownLocked(&sch, &batch);
        for (batch[0..take.cleanup_n]) |s| s.deinit();
        const built = slot != null or take.abandoned != null;
        if (take.abandoned != null) handed_over += 1;
        destroyAbandoned(take.abandoned);
        try testing.expectEqual(@as(usize, if (built) 1 else 0), Probe.frees);
        try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    }
    // prefilling and pending each grow once after the slot is built.
    try testing.expect(handed_over >= 2);

    var shut = submitTestScheduler(testing.allocator, 2);
    shut.shutdown.store(true, .release);
    Probe.frees = 0;
    var shut_slot: ?*Slot = null;
    var shut_err: ?anyerror = null;
    const shut_conn = try std.Thread.spawn(.{}, Probe.submit, .{ &shut, &model, &shut_slot, &shut_err });
    shut_conn.join();
    try testing.expect(shut_err.? == error.Shutdown);
    try testing.expectEqual(@as(usize, 0), Probe.off_thread_frees);
    destroyAbandoned(shut.abandoned);
    try testing.expectEqual(@as(usize, 1), Probe.frees);
}

test "a submit that fails before its slot exists hands the vision array to the inference thread" {
    const Probe = struct {
        var inference_id: std.Thread.Id = undefined;
        var frees: usize = 0;
        var off_thread_frees: usize = 0;
        fn free(_: mlx.mlx_array) void {
            frees += 1;
            if (std.Thread.getCurrentId() != inference_id) off_thread_frees += 1;
        }
        fn submit(sch: *Scheduler, model: *LoadedModel, err: *?anyerror) void {
            _ = sch.submit(.{
                .model = model,
                .prompt_ids = &.{1},
                .sampling = .{},
                .eos_token_ids = &.{},
                .max_tokens = 1,
                .vision_embeddings = .{ .ctx = @ptrFromInt(1) },
            }) catch |e| {
                err.* = e;
            };
        }
        /// One connection-thread submit that must fail, then the inference thread's drain.
        fn expectHandedOver(allocator: std.mem.Allocator, model: *LoadedModel, kv: trunk.KVQuantConfig, want: ?anyerror) !void {
            var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
            sch.allocator = allocator;
            sch.io = testing.io;
            sch.kv_quant = kv;
            sch.queue_mu = .init;
            sch.queue_cond = .init;
            sch.submit_cond = .init;
            sch.shutdown = .init(false);
            sch.queue_cap = 2;
            sch.in_flight = 0;
            sch.req_seq = .init(scheduler_state.first_request_id);
            sch.pending = .empty;
            sch.cleanup_head = null;
            sch.cleanup_tail = null;
            sch.prefilling = .empty;
            sch.orphan_vision_n = 0;
            defer sch.pending.deinit(allocator);
            defer sch.prefilling.deinit(allocator);
            frees = 0;
            off_thread_frees = 0;
            var err: ?anyerror = null;
            const conn = try std.Thread.spawn(.{}, submit, .{ &sch, model, &err });
            conn.join();
            if (want) |w| try testing.expectEqual(w, err.?) else try testing.expect(err != null);
            try testing.expectEqual(@as(usize, 0), off_thread_frees);
            try testing.expectEqual(@as(usize, 0), frees);
            var buf: [orphan_vision_cap]mlx.mlx_array = undefined;
            const n = takeOrphanedVisionLocked(&sch, &buf);
            for (buf[0..n]) |ve| freeVisionArray(ve);
            try testing.expectEqual(@as(usize, 1), n);
            try testing.expectEqual(@as(usize, 1), frees);
            try testing.expectEqual(@as(usize, 0), off_thread_frees);
            try testing.expectEqual(@as(usize, 0), takeOrphanedVisionLocked(&sch, &buf));
        }
    };
    Probe.inference_id = std.Thread.getCurrentId();
    mt.setSlotVisionFreeTestHook(Probe.free);
    defer mt.setSlotVisionFreeTestHook(null);

    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.handle = null;

    model.config = null;
    try Probe.expectHandedOver(testing.allocator, &model, .dense, error.ModelNotReady);

    // Every allocation Slot.init makes is a point where it can fail.
    model.config = &cfg;
    var counting = testing.FailingAllocator.init(testing.allocator, .{});
    const probe_slot = try Slot.init(counting.allocator(), testing.io, &cfg, .{
        .prompt_ids = &.{1},
        .sampling = .{},
        .eos_token_ids = &.{},
        .max_tokens = 1,
        .vision_embeddings = null,
        .model = &model,
    }, .dense);
    probe_slot.deinit();
    try testing.expect(counting.alloc_index > 0);
    for (0..counting.alloc_index) |fail_index| {
        var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        try Probe.expectHandedOver(failing.allocator(), &model, .dense, error.OutOfMemory);
    }
}

test "a queued vision encode is refused when its bill no longer fits, and an earlier output counts as spent" {
    const Probe = struct {
        var capacity: u64 = 0;
        var resident: u64 = 0;
        var tower_runs: usize = 0;
        fn available(_: *const ModelConfig) u64 {
            return capacity -| resident;
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            tower_runs += 1;
            resident += 100;
            const rows = [_]f32{ 0, 0, 0, 0 };
            return mlx.mlx_array_new_data(&rows, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
        fn run(sch: *Scheduler, model: *LoadedModel, bill: u64) !VisionEncodeRequest {
            const pixels = [_]VisionImagePixels{.{ .pixels = &.{}, .width = 1, .height = 1 }};
            var req = VisionEncodeRequest{ .model = mt.EncodeTarget.from(model), .images = &pixels, .bill_bytes = bill, .allocator = testing.allocator };
            runVisionEncode(sch, &req);
            return req;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    defer vq.vision_block_test_hook = null;

    // Headroom shrank after the connection thread's check: the tower never runs.
    Probe.capacity = 50;
    Probe.resident = 0;
    Probe.tower_runs = 0;
    const refused = try Probe.run(&sch, &model, 100);
    defer if (refused.error_name) |e| testing.allocator.free(e);
    try testing.expectEqualStrings(vision_headroom_error, refused.error_name orelse return error.TestExpectedRefusal);
    try testing.expectEqual(@as(u64, 50), refused.available_bytes);
    try testing.expect(refused.done);
    try testing.expect(refused.result == null);
    try testing.expectEqual(@as(usize, 0), Probe.tower_runs);

    // Two encodes queued together: the first fits, and its output (held by its connection thread)
    // leaves the second without room.
    Probe.capacity = 150;
    Probe.resident = 0;
    const first = try Probe.run(&sch, &model, 100);
    defer if (first.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    try testing.expect(first.error_name == null);
    try testing.expectEqual(@as(usize, 1), Probe.tower_runs);
    const second = try Probe.run(&sch, &model, 100);
    defer if (second.error_name) |e| testing.allocator.free(e);
    try testing.expectEqualStrings(vision_headroom_error, second.error_name orelse return error.TestExpectedRefusal);
    try testing.expectEqual(@as(u64, 50), second.available_bytes);
    try testing.expectEqual(@as(usize, 1), Probe.tower_runs);

    // An unbilled request (a tower with no bill) is never refused here.
    const unbilled = try Probe.run(&sch, &model, 0);
    defer if (unbilled.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    try testing.expect(unbilled.error_name == null);

    // A load on the ledger: the request's admission reserved its encode, so no live reading gates it.
    var lines: @import("billing/ledger.zig").Ledger = .{};
    cfg.static_ledger = &lines;
    defer cfg.static_ledger = null;
    Probe.capacity = 0;
    const runs = Probe.tower_runs;
    const on_ledger = try Probe.run(&sch, &model, 100);
    defer if (on_ledger.result) |r| {
        _ = mlx.mlx_array_free(r);
    };
    defer if (on_ledger.error_name) |e| testing.allocator.free(e);
    try testing.expect(on_ledger.error_name == null);
    try testing.expectEqual(runs + 1, Probe.tower_runs);
}

test "skippedMedia leaves out only the leading blocks the restored prefix holds whole" {
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .video, .rows = 2 }, .{ .kind = .image, .rows = 3 } };
    const none = skippedMedia(&blocks, 0);
    try testing.expectEqual(@as(usize, 0), none.blocks);
    try testing.expectEqual(@as(usize, 0), none.rows);
    // A 5-row prefix ends inside the video: it is encoded.
    const straddle = skippedMedia(&blocks, 5);
    try testing.expectEqual(MediaSkip{ .blocks = 1, .images = 1, .videos = 0, .rows = 4 }, straddle);
    try testing.expectEqual(MediaSkip{ .blocks = 2, .images = 1, .videos = 1, .rows = 6 }, skippedMedia(&blocks, 6));
    try testing.expectEqual(MediaSkip{ .blocks = 2, .images = 1, .videos = 1, .rows = 6 }, skippedMedia(&blocks, 8));
    try testing.expectEqual(MediaSkip{ .blocks = 3, .images = 2, .videos = 1, .rows = 9 }, skippedMedia(&blocks, 9));
}

test "a restored prefix lets the encode skip its images, and the rest match a full encode byte for byte" {
    const Probe = struct {
        var tower_runs: usize = 0;
        var billed_images: usize = 0;
        var billed_rows: usize = 0;
        /// One row per `width`, four floats each: the image's first byte, then the row index.
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            tower_runs += 1;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = @floatFromInt(img.pixels[0] * 3);
                data[r * 4 + 3] = 0.1 * @as(f32, @floatFromInt(img.pixels[0]));
            }
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn bill(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, rows: usize) u64 {
            billed_images = images.len;
            billed_rows = rows;
            return 1;
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_heads = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    sch.services.vision.encode_bill = media_state.VisionHooks.wrapEncodeBill(Probe.bill);
    defer vq.vision_block_test_hook = null;

    const images = [_]chat_mod.ImageData{
        .{ .pixels = "\x01", .width = 4, .height = 1 },
        .{ .pixels = "\x02", .width = 2, .height = 1 },
        .{ .pixels = "\x03", .width = 3, .height = 1 },
    };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .image, .rows = 2 }, .{ .kind = .image, .rows = 3 } };
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;

    const full = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(full.embeddings.?);
    try testing.expectEqual(@as(usize, 3), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 3), Probe.billed_images);
    try testing.expectEqual(@as(usize, 9), Probe.billed_rows);
    const all_rows = Probe.rowsOf(full.embeddings.?);

    // The first image is inside the 4-row prefix: the tower runs twice and the bill sees two images.
    Probe.tower_runs = 0;
    const tail = try encodeMediaAfterRestore(&sch, &model, &media, 4, .{}, &refusal);
    defer _ = mlx.mlx_array_free(tail.embeddings.?);
    try testing.expectEqual(@as(usize, 2), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 2), Probe.billed_images);
    try testing.expectEqual(@as(usize, 5), Probe.billed_rows);
    try testing.expectEqual(@as(usize, 4), tail.skipped_rows);
    try testing.expectEqualSlices(f32, all_rows[4 * 4 ..], Probe.rowsOf(tail.embeddings.?));

    // The prefix ends inside the second image: it is encoded whole, and the splice resumes at its row 1.
    Probe.tower_runs = 0;
    const straddled = try encodeMediaAfterRestore(&sch, &model, &media, 5, .{}, &refusal);
    defer _ = mlx.mlx_array_free(straddled.embeddings.?);
    try testing.expectEqual(@as(usize, 2), Probe.tower_runs);
    try testing.expectEqual(@as(usize, 4), straddled.skipped_rows);
    try testing.expectEqualSlices(f32, all_rows[4 * 4 ..], Probe.rowsOf(straddled.embeddings.?));

    // A prefix holding every image encodes nothing.
    Probe.tower_runs = 0;
    const covered = try encodeMediaAfterRestore(&sch, &model, &media, 9, .{}, &refusal);
    try testing.expect(covered.embeddings == null);
    try testing.expectEqual(@as(usize, 9), covered.skipped_rows);
    try testing.expectEqual(@as(usize, 0), Probe.tower_runs);
}

test "an encoder on the engine's stream joins its tower's spans there, with no MLX call and no lend" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const Probe = struct {
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            const data = [_]f32{ 1, 2, 3, 4 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
    };
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    defer vq.vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 1, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    const joined = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(joined.embeddings.?);
    try testing.expect(mlx.engine.isOurs(joined.embeddings.?) and !mlx.engine.isActive());
    try testing.expectEqualSlices(c_int, &.{ 1, 2, 4 }, mlx.getShape(joined.embeddings.?));
}

test "undecoded images are decoded a window at a time, freed after their tower call, and a restored prefix never decodes its own" {
    const Probe = struct {
        var live = std.atomic.Value(isize).init(0);
        var peak = std.atomic.Value(isize).init(0);
        var decodes = std.atomic.Value(usize).init(0);
        var fail_id: u8 = 0;
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decodes.fetchAdd(1, .monotonic);
            if (file[0] == fail_id) return null;
            const pixels = allocator.alloc(u8, 1) catch return null;
            pixels[0] = file[0];
            const now = live.fetchAdd(1, .monotonic) + 1;
            _ = peak.fetchMax(now, .monotonic);
            return .{ .pixels = pixels, .width = file[1], .height = 1 };
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            if (img.undecoded) return error.TowerGotAFile;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = 0;
                data[r * 4 + 3] = 0;
            }
            _ = live.fetchSub(1, .monotonic);
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    sch.services.vision.image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode);
    defer vq.vision_block_test_hook = null;

    const n = 20;
    var eager: [n]chat_mod.ImageData = undefined;
    var files: [n]chat_mod.ImageData = undefined;
    var file_bytes: [n][2]u8 = undefined;
    var blocks: [n]MediaBlock = undefined;
    var rows_total: usize = 0;
    for (0..n) |i| {
        const id: u8 = @intCast(i + 1);
        const width: u8 = @intCast(1 + i % 3);
        file_bytes[i] = .{ id, width };
        eager[i] = .{ .pixels = file_bytes[i][0..1], .width = width, .height = 1 };
        files[i] = .{ .pixels = &file_bytes[i], .width = width, .height = 1, .undecoded = true };
        blocks[i] = .{ .kind = .image, .rows = width };
        rows_total += width;
    }
    var refusal: ?MediaRefusal = null;

    var whole = DeferredMedia{ .allocator = testing.allocator, .images = &eager, .videos = &.{}, .blocks = &blocks };
    const want = try encodeMediaAfterRestore(&sch, &model, &whole, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(want.embeddings.?);
    try testing.expectEqual(@as(usize, 0), Probe.decodes.load(.monotonic));

    Probe.live.store(0, .monotonic);
    var lazy = DeferredMedia{ .allocator = testing.allocator, .images = &files, .videos = &.{}, .blocks = &blocks };
    const got = try encodeMediaAfterRestore(&sch, &model, &lazy, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(got.embeddings.?);
    try testing.expectEqualSlices(f32, Probe.rowsOf(want.embeddings.?), Probe.rowsOf(got.embeddings.?));
    try testing.expectEqual(@as(usize, n), Probe.decodes.load(.monotonic));
    try testing.expectEqual(@as(isize, decode_workers), Probe.peak.load(.monotonic));
    try testing.expectEqual(@as(isize, 0), Probe.live.load(.monotonic));

    // The first four images sit inside the restored prefix: their files are never opened.
    var prefix_rows: usize = 0;
    for (blocks[0..4]) |b| prefix_rows += b.rows;
    Probe.decodes.store(0, .monotonic);
    const tail = try encodeMediaAfterRestore(&sch, &model, &lazy, prefix_rows, .{}, &refusal);
    defer _ = mlx.mlx_array_free(tail.embeddings.?);
    try testing.expectEqual(@as(usize, n - 4), Probe.decodes.load(.monotonic));
    try testing.expectEqualSlices(f32, Probe.rowsOf(want.embeddings.?)[prefix_rows * 4 ..], Probe.rowsOf(tail.embeddings.?));

    // A file that will not decode refuses the request by its place in it.
    Probe.fail_id = 7;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &lazy, 0, .{}, &refusal));
    try testing.expect(std.mem.startsWith(u8, refusal.?.text(), "image 7 could not be decoded"));
    try testing.expect(!refusal.?.server_error);
}

test "an encode uses pixels retained from keying instead of decoding the files again" {
    const Probe = struct {
        var decodes = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decodes.fetchAdd(1, .monotonic);
            const pixels = allocator.alloc(u8, 1) catch return null;
            pixels[0] = file[0];
            return .{ .pixels = pixels, .width = file[1], .height = 1 };
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            if (img.undecoded) return error.TowerGotAFile;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = 0;
                data[r * 4 + 3] = 0;
            }
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    Probe.decodes.store(0, .monotonic);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    sch.services.vision.image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode);
    defer vq.vision_block_test_hook = null;

    const n = 3;
    var files: [n]chat_mod.ImageData = undefined;
    var file_bytes: [n][2]u8 = undefined;
    var blocks: [n]MediaBlock = undefined;
    var decoded = try testing.allocator.alloc(?chat_mod.ImageData, n);
    for (0..n) |i| {
        const id: u8 = @intCast(i + 1);
        const width: u8 = @intCast(1 + i);
        file_bytes[i] = .{ id, width };
        files[i] = .{ .pixels = &file_bytes[i], .width = width, .height = 1, .undecoded = true };
        blocks[i] = .{ .kind = .image, .rows = width };
        const pixels = try testing.allocator.alloc(u8, 1);
        pixels[0] = id;
        decoded[i] = .{ .pixels = pixels, .width = width, .height = 1 };
    }
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &files, .videos = &.{}, .blocks = &blocks, .decoded = decoded };
    defer media.releaseDecoded();
    var refusal: ?MediaRefusal = null;
    const got = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(got.embeddings.?);
    try testing.expectEqual(@as(usize, 0), Probe.decodes.load(.monotonic));
    try testing.expectEqual(@as(usize, 0), media.decoded.len);
    const rows = Probe.rowsOf(got.embeddings.?);
    var at: usize = 0;
    for (0..n) |i| {
        const id: f32 = @floatFromInt(i + 1);
        for (0..1 + i) |r| {
            try testing.expectEqual(id, rows[at * 4]);
            try testing.expectEqual(@as(f32, @floatFromInt(r)), rows[at * 4 + 1]);
            at += 1;
        }
    }
}

test "mixed pre-decoded and retained undecoded images encode at exact indices and release retained budget" {
    const Probe = struct {
        var decodes = std.atomic.Value(usize).init(0);
        fn decode(allocator: std.mem.Allocator, file: []const u8, _: *const ModelConfig) ?chat_mod.ImageData {
            _ = decodes.fetchAdd(1, .monotonic);
            const pixels = allocator.alloc(u8, 1) catch return null;
            pixels[0] = file[0];
            return .{ .pixels = pixels, .width = file[1], .height = 1 };
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            if (img.undecoded) return error.TowerGotAFile;
            var data: [64]f32 = undefined;
            const rows: usize = img.width;
            for (0..rows) |r| {
                data[r * 4 + 0] = @floatFromInt(img.pixels[0]);
                data[r * 4 + 1] = @floatFromInt(r);
                data[r * 4 + 2] = 0;
                data[r * 4 + 3] = 0;
            }
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, @intCast(rows), 4 }, 3, .float32);
        }
        fn available(_: *const ModelConfig) u64 {
            return std.math.maxInt(u64);
        }
        fn rowsOf(arr: mlx.mlx_array) []const f32 {
            _ = mlx.mlx_array_eval(arr);
            const shape = mlx.getShape(arr);
            return mlx.mlx_array_data_float32(arr).?[0 .. @as(usize, @intCast(shape[1])) * 4];
        }
    };
    Probe.decodes.store(0, .monotonic);
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    sch.services.vision.image_decode = media_state.VisionHooks.wrapImageDecode(Probe.decode);
    defer vq.vision_block_test_hook = null;

    // 4 images: indices 0 & 2 pre-decoded (undecoded=false), indices 1 & 3 undecoded with retained pixels.
    const n = 4;
    var raw_files: [n][2]u8 = undefined;
    var images: [n]chat_mod.ImageData = undefined;
    var blocks: [n]MediaBlock = undefined;
    const budget = &media_state.shared().retained_decoded_budget;
    const base_used = budget.used();

    const makeDecoded = struct {
        fn run() !struct { decoded: []?chat_mod.ImageData, reserved: u64 } {
            const d = try testing.allocator.alloc(?chat_mod.ImageData, n);
            @memset(d, null);
            errdefer mt.freeDecodedImages(testing.allocator, d);
            for ([_]usize{ 1, 3 }) |idx| {
                const px = try testing.allocator.alloc(u8, 1);
                px[0] = @intCast(idx + 1);
                d[idx] = .{ .pixels = px, .width = @intCast(idx + 1), .height = 1 };
            }
            const reserved: u64 = 2;
            try testing.expect(media_state.shared().retained_decoded_budget.tryAcquire(reserved));
            return .{ .decoded = d, .reserved = reserved };
        }
    };

    for (0..n) |i| {
        const id: u8 = @intCast(i + 1);
        const width: u8 = @intCast(i + 1);
        raw_files[i] = .{ id, width };
        images[i] = if (i % 2 == 0)
            .{ .pixels = raw_files[i][0..1], .width = width, .height = 1, .undecoded = false }
        else
            .{ .pixels = &raw_files[i], .width = width, .height = 1, .undecoded = true };
        blocks[i] = .{ .kind = .image, .rows = width };
    }

    // Full encode: zero re-decodes, exact per-image ordering, and retained budget released on MediaEncode.end.
    {
        const kept = try makeDecoded.run();
        var media = DeferredMedia{
            .allocator = testing.allocator,
            .images = &images,
            .videos = &.{},
            .blocks = &blocks,
            .decoded = kept.decoded,
            .decoded_budget_bytes = kept.reserved,
        };
        defer media.releaseDecoded();
        try testing.expectEqual(base_used + kept.reserved, budget.used());
        var refusal: ?MediaRefusal = null;
        const got = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
        defer _ = mlx.mlx_array_free(got.embeddings.?);
        try testing.expectEqual(@as(usize, 0), Probe.decodes.load(.monotonic));
        try testing.expectEqual(@as(usize, 0), media.decoded.len);
        try testing.expectEqual(@as(u64, 0), media.decoded_budget_bytes);
        try testing.expectEqual(base_used, budget.used());
        const rows = Probe.rowsOf(got.embeddings.?);
        var at: usize = 0;
        for (0..n) |i| {
            const id: f32 = @floatFromInt(i + 1);
            for (0..i + 1) |r| {
                try testing.expectEqual(id, rows[at * 4]);
                try testing.expectEqual(@as(f32, @floatFromInt(r)), rows[at * 4 + 1]);
                at += 1;
            }
        }
    }

    // Partial prefix restore skipping images 0 & 1 (rows = 1 + 2 = 3): encodes images 2 & 3 with 0 re-decodes.
    {
        const kept = try makeDecoded.run();
        var media = DeferredMedia{
            .allocator = testing.allocator,
            .images = &images,
            .videos = &.{},
            .blocks = &blocks,
            .decoded = kept.decoded,
            .decoded_budget_bytes = kept.reserved,
        };
        defer media.releaseDecoded();
        var refusal: ?MediaRefusal = null;
        const got = try encodeMediaAfterRestore(&sch, &model, &media, 3, .{}, &refusal);
        defer _ = mlx.mlx_array_free(got.embeddings.?);
        try testing.expectEqual(@as(usize, 0), Probe.decodes.load(.monotonic));
        try testing.expectEqual(@as(usize, 3), got.skipped_rows);
        try testing.expectEqual(base_used, budget.used());
        const rows = Probe.rowsOf(got.embeddings.?);
        var at: usize = 0;
        for (2..n) |i| {
            const id: f32 = @floatFromInt(i + 1);
            for (0..i + 1) |r| {
                try testing.expectEqual(id, rows[at * 4]);
                try testing.expectEqual(@as(f32, @floatFromInt(r)), rows[at * 4 + 1]);
                at += 1;
            }
        }
    }
}

test "an encode refused for headroom after the restore names the bill of what it encodes" {
    const Probe = struct {
        fn available(_: *const ModelConfig) u64 {
            return 10;
        }
        fn bill(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, _: usize) u64 {
            return 100 * images.len;
        }
        fn fault(_: *const ModelConfig, images: []const chat_mod.ImageData, _: []const chat_mod.VideoData, _: usize, free: u64) ?MediaRefusal {
            return MediaRefusal.init(false, "{d} images, {d} free", .{ images.len, free });
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerMustNotRun;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0, .qv_heads = 1 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    sch.services.vision.encode_bill = media_state.VisionHooks.wrapEncodeBill(Probe.bill);
    sch.services.vision.fit_fault = media_state.VisionHooks.wrapFitFault(Probe.fault);
    defer vq.vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 4, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 4 }, .{ .kind = .image, .rows = 2 } };
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expectEqualStrings("2 images, 10 free", refusal.?.text());
    try testing.expect(!refusal.?.server_error);
    refusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 4, .{}, &refusal));
    try testing.expectEqualStrings("1 images, 10 free", refusal.?.text());
}

test "an encode the engine or MLX refused settles its error: the request gets the refusal's class and the next starts clean" {
    try mlx.requireGpu();
    @import("test_rest.zig").releaseHeld();
    const Probe = struct {
        var latch: ?[:0]const u8 = null;
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            if (latch) |msg| {
                mlx.latchErrorForTest(msg);
                return error.TensorError;
            }
            const data = [_]f32{ 1, 2, 3, 4 };
            const host = mlx.engine.enter(mlx.engine.stream());
            defer host.end();
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
    };
    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was_enabled;
    defer mlx.engine.fault.disarm();
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder: VisionEncoder = .{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = Probe.tower;
    defer vq.vision_block_test_hook = null;
    defer Probe.latch = null;
    const images = [_]chat_mod.ImageData{ .{ .pixels = "\x01", .width = 1, .height = 1 }, .{ .pixels = "\x02", .width = 2, .height = 1 } };
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .image, .rows = 1 } };
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var buf: [512]u8 = undefined;
    _ = mlx.takeError(&buf);
    var refusal: ?MediaRefusal = null;

    // The two spans take the pool's first two buffers; the join of them takes the third.
    mlx.engine.fault.arm(3);
    try expectError(error.TransientCapExceeded, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    mlx.engine.fault.disarm();
    Probe.latch = "[engine] kernel_apply: PoolOverBudget: a buffer of 16 KB with 10 MB held for the pool, 4 MB of it asked by tensors in use, under a limit of 4 MB";
    try expectError(error.TransientCapExceeded, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    Probe.latch = "[METAL] Command buffer execution failed: Insufficient Memory";
    try expectError(error.OutOfMemory, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expect(!mlx.errorPending());

    Probe.latch = "[metal] a kernel failed for a reason of its own";
    refusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));
    try testing.expectEqualStrings("vision encoding failed: TensorError", refusal.?.text());
    try testing.expect(refusal.?.server_error);
    try testing.expect(!mlx.errorPending());

    Probe.latch = null;
    const served = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(served.embeddings.?);
    try testing.expectEqual(@as(i32, 2), mlx.getShape(served.embeddings.?)[1]);
}

test "a refused encode logs its failure, never an encoded count" {
    const Probe = struct {
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerRefused;
        }
    };
    const path = "/tmp/sushi-vision-refused.log";
    _ = std.c.unlink(path);
    try log.openFile(path, 0);
    defer {
        log.closeFile();
        _ = std.c.unlink(path);
    }
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vq.vision_block_test_hook = Probe.tower;
    defer vq.vision_block_test_hook = null;
    const images = [_]chat_mod.ImageData{.{ .pixels = "\x01", .width = 3, .height = 1 }};
    const blocks = [_]MediaBlock{.{ .kind = .image, .rows = 3 }};
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &.{}, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;
    try expectError(error.MediaRefused, encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal));

    var buf: [2048]u8 = undefined;
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    try testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    const n = std.c.read(fd, &buf, buf.len);
    const text = buf[0..if (n > 0) @intCast(n) else 0];
    try testing.expect(std.mem.indexOf(u8, text, "encoded") == null);
    try testing.expect(std.mem.indexOf(u8, text, "Multimodal: the encode of 1 image(s) and 0 video(s), 3 soft tokens, failed after") != null);
}

test "a media encode runs one image or frame group a step, and a cancel between steps frees what it made" {
    // Fake towers whose every call is logged: `i` an image, `v` a video's frame group, `y` the caller's turn between steps.
    const StepProbe = struct {
        var events: [32]u8 = undefined;
        var n_events: usize = 0;
        var made: usize = 0;
        var freed: usize = 0;
        var cancel = std.atomic.Value(bool).init(false);

        fn reset() void {
            n_events = 0;
            made = 0;
            freed = 0;
            cancel.store(false, .release);
        }
        fn note(c: u8) void {
            events[n_events] = c;
            n_events += 1;
        }
        fn trail() []const u8 {
            return events[0..n_events];
        }
        /// One row per call: the block's first pixel and its place in the trail.
        fn row(first: f32) anyerror!mlx.mlx_array {
            made += 1;
            const data = [_]f32{ first, @floatFromInt(n_events), 0, 0 };
            return mlx.mlx_array_new_data(&data, &[_]c_int{ 1, 1, 4 }, 3, .float32);
        }
        fn tower(img: VisionImagePixels) anyerror!mlx.mlx_array {
            note('i');
            return row(@floatFromInt(img.pixels[0]));
        }
        fn group(vid: VisionVideoPixels) anyerror!mlx.mlx_array {
            note('v');
            try testing.expectEqual(@as(u32, 1), vid.grid_t);
            return row(std.mem.bytesAsSlice(f32, vid.pixels)[0]);
        }
        fn free(arr: mlx.mlx_array) void {
            freed += 1;
            _ = mlx.mlx_array_free(arr);
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    var encoder = VisionEncoder{ .allocator = testing.allocator, .s = mlx.engine.stream() };
    defer _ = mlx.mlx_stream_free(encoder.s);
    model.vision_encoder = &encoder;
    vq.vision_block_test_hook = StepProbe.tower;
    vq.video_group_test_hook = StepProbe.group;
    mt.setSlotVisionFreeTestHook(StepProbe.free);
    defer {
        vq.vision_block_test_hook = null;
        vq.video_group_test_hook = null;
        mt.setSlotVisionFreeTestHook(null);
    }
    // Three frame groups of a 1x2 grid, one f32 a patch: each group's first pixel is 10, 20, 30.
    const frames = [_]f32{ 10, 11, 20, 21, 30, 31 };
    const images = [_]chat_mod.ImageData{.{ .pixels = "\x07", .width = 1, .height = 1 }};
    const videos = [_]chat_mod.VideoData{.{ .pixels = std.mem.sliceAsBytes(&frames), .grid_t = 3, .grid_h = 1, .grid_w = 2 }};
    const blocks = [_]MediaBlock{ .{ .kind = .image, .rows = 1 }, .{ .kind = .video, .rows = 3 } };
    var media = DeferredMedia{ .allocator = testing.allocator, .images = &images, .videos = &videos, .blocks = &blocks };
    var refusal: ?MediaRefusal = null;

    StepProbe.reset();
    const whole = try encodeMediaAfterRestore(&sch, &model, &media, 0, .{}, &refusal);
    defer _ = mlx.mlx_array_free(whole.embeddings.?);
    try testing.expectEqualStrings("ivvv", StepProbe.trail());

    // The caller has the thread back after every step, so another request never waits out the whole video.
    StepProbe.reset();
    var encode = try MediaEncode.begin(&sch, &model, &media, 0, .{});
    defer encode.end();
    try testing.expectEqual(@as(u32, 4), encode.stepsLeft());
    while (encode.step() == .more) StepProbe.note('y');
    try testing.expectEqual(@as(u32, 0), encode.stepsLeft());
    const stepped = try encode.finish(&refusal);
    defer _ = mlx.mlx_array_free(stepped.embeddings.?);
    try testing.expectEqualStrings("iyvyvyv", StepProbe.trail());
    try mlx.check(mlx.mlx_array_eval(whole.embeddings.?));
    try mlx.check(mlx.mlx_array_eval(stepped.embeddings.?));
    const a = mlx.mlx_array_data_float32(whole.embeddings.?).?[0..16];
    const b = mlx.mlx_array_data_float32(stepped.embeddings.?).?[0..16];
    for (0..4) |r| try testing.expectEqual(a[r * 4], b[r * 4]);
    try testing.expectEqualSlices(f32, &.{ 7, 10, 20, 30 }, &.{ b[0], b[4], b[8], b[12] });

    // The client leaves after the second step: the frame groups after it are never encoded.
    StepProbe.reset();
    var left = try MediaEncode.begin(&sch, &model, &media, 0, .{ .cancel = &StepProbe.cancel });
    defer left.end();
    try testing.expectEqual(EncodeRun.Step.more, left.step());
    try testing.expectEqual(EncodeRun.Step.more, left.step());
    try testing.expectEqual(@as(u32, 2), left.stepsLeft());
    StepProbe.cancel.store(true, .release);
    try testing.expectEqual(EncodeRun.Step.done, left.step());
    try expectError(error.Cancelled, left.finish(&refusal));
    try testing.expectEqualStrings("iv", StepProbe.trail());
    try testing.expectEqual(@as(usize, 2), StepProbe.made);
    try testing.expectEqual(StepProbe.made, StepProbe.freed);
    try testing.expect(refusal == null);
}

test "EncodeRun.step checks cancellation before opening headroom gate and frees window on fail" {
    const Probe = struct {
        var available_calls: usize = 0;
        fn available(_: *const ModelConfig) u64 {
            available_calls += 1;
            return 0;
        }
        fn tower(_: VisionImagePixels) anyerror!mlx.mlx_array {
            return error.TowerMustNotRun;
        }
    };
    var sch = Scheduler.initForTest(std.testing.io, std.testing.allocator);
    sch.io = testing.io;
    sch.allocator = testing.allocator;
    var cfg = ModelConfig{ .num_hidden_layers = 0 };
    var model: LoadedModel = undefined;
    model.config = &cfg;
    model.handle = null;
    model.vision_encoder = @ptrFromInt(@alignOf(VisionEncoder));
    vq.vision_block_test_hook = Probe.tower;
    sch.services.vision.encode_available = media_state.VisionHooks.wrapEncodeAvailable(Probe.available);
    defer vq.vision_block_test_hook = null;

    var cancel = std.atomic.Value(bool).init(true);
    const pixels = [_]VisionImagePixels{.{ .pixels = &.{}, .width = 1, .height = 1 }};
    var req = VisionEncodeRequest{
        .model = mt.EncodeTarget.from(&model),
        .images = &pixels,
        .bill_bytes = 100,
        .steps = .{ .cancel = &cancel },
        .allocator = testing.allocator,
    };
    Probe.available_calls = 0;
    var run = EncodeRun.begin(&sch, &req);
    defer run.end(&req);
    defer if (req.error_name) |e| testing.allocator.free(e);
    // Simulate a live decoded image slot and media buffer held on the cursor before fail().
    run.window.slots[0] = .{ .pixels = try testing.allocator.alloc(u8, 4), .width = 1, .height = 1 };
    run.window.len = 1;
    var media_freed: usize = 0;
    const FreeProbe = struct {
        var count: *usize = undefined;
        fn free(_: mlx.mlx_array) void {
            count.* += 1;
        }
    };
    FreeProbe.count = &media_freed;
    mt.setSlotVisionFreeTestHook(FreeProbe.free);
    defer mt.setSlotVisionFreeTestHook(null);
    run.media = .{ .ctx = @ptrFromInt(1) };

    try testing.expectEqual(EncodeRun.Step.done, run.step(&req));
    try testing.expectEqualStrings(encode_cancelled_error, req.error_name orelse return error.TestExpectedCancelled);
    try testing.expectEqual(@as(usize, 0), Probe.available_calls);
    // fail() must release media and decode window immediately without waiting for end().
    try testing.expect(run.media == null);
    try testing.expectEqual(@as(usize, 1), media_freed);
    try testing.expectEqual(@as(usize, 0), run.window.len);
    try testing.expect(run.window.slots[0] == null);
}
