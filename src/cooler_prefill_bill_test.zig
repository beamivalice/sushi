//! The Sushi Cooler contract's prefill bill cells: what each kind of layer asks at its peak, and the chunks before
//! the tail. The runner and the shared helpers are in `cooler_contract_test.zig`.

const std = @import("std");
const testing = std.testing;
const arch_handle = @import("arch/handle.zig");
const arch_sched = @import("arch/sched.zig");
const io = std.Io.Threaded.global_single_threaded.io();
const prefill_plan = @import("prefill_plan.zig");
const contract = @import("cooler_contract_test.zig");
const Load = contract.Load;
const eachArch = contract.eachArch;
const greedy = contract.greedy;
const qwenTinyServed = contract.qwenTinyServed;

test "cooler contract: a Cooler prefill's chunks before the tail project no logits" {
    // An eager engine evaluates what MLX's lazy graph drops: a chunk's logits are rows x vocab x 2 bytes.
    try eachArch(struct {
        fn run(comptime C: type, dir: []const u8, ids: []const u32) !void {
            if (comptime @hasDecl(C, "reads_out_last_row_only")) return error.SkipZigTest;
            var ld: Load = undefined;
            try ld.openLight(C, dir, true);
            defer ld.close();
            var long: [700]u32 = undefined;
            for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
            const before = @import("trunk.zig").headRowsForTestPtr().*;
            var got = try greedy(&ld, &long, 2);
            got.deinit(testing.allocator);
            const rows = @import("trunk.zig").headRowsForTestPtr().* - before;
            // An arch with a head of its own projects none through the trunk's.
            if (rows == 0) return error.SkipZigTest;
            errdefer std.debug.print("cooler contract: a 700-token prompt and 2 tokens projected {d} head rows\n", .{rows});
            try testing.expect(rows <= prefill_plan.SSM_SNAPSHOT_BACKOFF + 1 + 2);
        }
    }.run);
}

/// One launch of the prefix cache, as `main` hands it to a load.
const CacheLaunch = struct { ram: bool, disk: u64 };

/// What a load's prefill took and what its bill held, from the same launch: the checkpoints a 700-token prefill took at
/// the stride the scheduler's walk reads off the entry the launch attached (`walkCheckpointStride`), and the checkpoint
/// term of the request's bill.
fn checkpointsTakenAndBilled(ld: *Load, dir: []const u8, ids: []const u32, launch: CacheLaunch) !struct { taken: usize, billed: u64, walk: u32, bill_stride: u32 } {
    const a = testing.allocator;
    const bills_policy = @import("billing/policy.zig");
    const bills_ledger = @import("billing/ledger_plan.zig");
    const server_state = @import("runtime_state.zig");
    const registry_mod = @import("model_registry.zig");
    const saved_pc = ld.config.prefix_cache;
    defer ld.config.prefix_cache = saved_pc;
    ld.config.prefix_cache = .{
        .stamped = true,
        .plan = .{
            .disk = .{
                .mode = if (launch.disk > 0) .cap else .off,
                .bytes = launch.disk,
                .source = .flag,
            },
            .ram = .{
                .enabled = launch.ram,
                .bytes = if (launch.ram) 1 << 30 else 0,
                .source = .flag,
            },
        },
    };

    var reg = try registry_mod.ModelRegistry.init(a, io, null, 3, 0, null);
    defer reg.deinit();
    const entry = try reg.registerStub("contract", dir, 1);
    entry.config = &ld.config;
    entry.handle = ld.h;
    defer {
        if (entry.prefix_cache) |*hc| hc.deinit();
        entry.prefix_cache = null;
        entry.config = null;
        entry.handle = null;
    }
    // The stride `main` hands the load; no SSD tier is attached here, so a launch with one is out of this cell.
    std.debug.assert(launch.disk == 0);
    @import("model_load/prefix_attach.zig").attachPrefixCache(a, io, entry, .{
        .mem_resolver = null,
        .disk_resolver = null,
        .ssm_checkpoint_stride = bills_policy.effectiveSsmCheckpointStride(server_state.shared().ssm_checkpoint_stride, launch.ram, launch.disk),
        .ssm_checkpoint_max = server_state.shared().ssm_checkpoint_max,
    }, .load);

    const walk = @import("scheduler.zig").walkCheckpointStride(entry);
    var long: [700]u32 = undefined;
    for (&long, 0..) |*t, i| t.* = ids[i % ids.len];
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    var tok = @import("text_chat.zig").tokenizer.Tokenizer.initEmpty(a);
    defer tok.deinit();
    try ld.xfm.resetCache();
    var gen = try @import("prefill_job.zig").initWithOptions(io, a, ld.xfm, &tok, &long, 1, .{ .temperature = 0.0 }, &.{}, .{
        .ssm_checkpoint_stride = walk,
        .ssm_checkpoint_max = server_state.shared().ssm_checkpoint_max,
    });
    defer gen.deinit(a);
    return .{
        .taken = gen.ssm_checkpoints.items.len,
        .billed = bills_ledger.retainedSsmCheckpointBytes(&ld.config, long.len, 0, 512),
        .walk = walk,
        .bill_stride = bills_policy.launchCheckpointStride(&ld.config),
    };
}

test "cooler contract: a hybrid prefill with the prefix cache off takes no checkpoint and its bill holds none, and with a RAM cache both hold the ones it takes" {
    try qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            var ld: Load = undefined;
            try ld.openLight(Q, dir, true);
            defer ld.close();
            const per_cp = ld.config.ssmCheckpointBytes();
            if (per_cp == 0) return error.SkipZigTest;
            for ([_]CacheLaunch{
                .{ .ram = true, .disk = 0 },
                .{ .ram = false, .disk = 0 },
            }) |launch| {
                const got = try checkpointsTakenAndBilled(&ld, dir, ids, launch);
                errdefer std.debug.print("cooler contract: ram {} disk {d}: the walk strides {d}, took {d}, the bill strides {d} and holds {d} B of {d} B a state\n", .{ launch.ram, launch.disk, got.walk, got.taken, got.bill_stride, got.billed, per_cp });
                try testing.expectEqual(got.walk, got.bill_stride);
                if (launch.ram) {
                    try testing.expect(got.taken > 0);
                    try testing.expect(got.billed >= got.taken * per_cp);
                } else {
                    try testing.expectEqual(@as(usize, 0), got.taken);
                    try testing.expectEqual(@as(u64, 0), got.billed);
                }
            }
        }
    }.run);
}
