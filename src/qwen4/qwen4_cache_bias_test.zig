//! `--expert-cache-bias` on a streamed Flash-Next STQ load, on the tiny pack (QWEN4_STQ_TINY).
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_load_streaming = @import("../model_load/streaming.zig");
const streaming_budget = @import("../billing/budget.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");
const prefix_arch = @import("../arch/prefix.zig");
const contract = @import("../cooler_contract_test.zig");
const expert_plan = @import("../expert_plan.zig");
const expert_stream = @import("../expert_stream_types.zig");
const Slot = @import("qwen4_test_support.zig").Qwen4TestSlot;
const qwen4_state = @import("qwen4_state.zig");
const io = std.Io.Threaded.global_single_threaded.io();

const decode_steps = 10;

/// What one streamed load of the tiny pack made of the same prompt and the same forced decode tokens.
const Run = struct {
    /// Hash of the prefill's hidden rows, and of every decode step's logits.
    prefill: u64,
    decode: u64,
    /// Experts the SSD read for the decode steps.
    decode_fills: u64,
    /// The SSD cache namespace the load keys by, when the arch names more than the config's tag.
    key: ?[]u8,

    fn deinit(self: *Run) void {
        if (self.key) |k| testing.allocator.free(k);
    }
};

fn bytesHash(arr: mlx.mlx_array, s: mlx.mlx_stream) !u64 {
    const wide_phase = mlx.engine.widePhase();
    defer wide_phase.end();
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n: usize = @intCast(mlx.mlx_array_size(wide));
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(mlx.mlx_array_data_float32(wide).?[0..n]));
}

fn resetGroupCache(c: anytype) void {
    c.reset();
}

fn resetEngineCaches(engine: *expert_stream.Engine) void {
    for (engine.layers) |*layer| {
        resetGroupCache(&layer.cache);
        if (layer.grouped) |gl| for (gl.caches[0..gl.caches_made]) |*c| resetGroupCache(c);
        if (!layer.spec_fixed) {
            for ([_]*mlx.mlx_array{
                &layer.spec_slots,
                &layer.spec_slots_idle,
                &layer.spec_raw,
                &layer.spec_raw_idle,
                &layer.spec_pen,
                &layer.spec_pen_idle,
            }) |a| {
                if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        } else {
            layer.spec_dirty = true;
        }
        if (layer.spec_host.len != 0) @memset(layer.spec_host, -2);
    }
}

fn runOnLoaded(ld: *contract.Load, dir: []const u8, ids: []const u32) !Run {
    const a = testing.allocator;
    const xfm = ld.xfm;
    const engine = xfm.expert_stream.?;
    const turn = arch_handle.turnFor(ld.h, &ld.config);
    defer turn.end();
    defer arch_sched.endRequest(&ld.config);
    try xfm.resetCache();

    const slot = try Slot.initWith(a, xfm.config.num_hidden_layers, xfm.cache.config);
    defer slot.deinit(a);
    const prompt = try a.alloc(i32, ids.len);
    defer a.free(prompt);
    for (prompt, ids) |*d, t| d.* = @intCast(t);
    slot.ctx.skip_lm_head = true;
    const hidden = try slot.forward(xfm, prompt);
    defer _ = mlx.mlx_array_free(hidden);
    const prefill = try bytesHash(hidden, xfm.s);
    slot.ctx.skip_lm_head = false;

    var hasher = std.hash.Wyhash.init(0);
    const fills_before = engine.fill_experts_total;
    for (0..decode_steps) |step| {
        const forced = [_]i32{prompt[(step * 5) % prompt.len]};
        const logits = try slot.forward(xfm, &forced);
        defer _ = mlx.mlx_array_free(logits);
        hasher.update(std.mem.asBytes(&try bytesHash(logits, xfm.s)));
    }
    return .{
        .prefill = prefill,
        .decode = hasher.final(),
        .decode_fills = engine.fill_experts_total - fills_before,
        .key = try prefix_arch.diskLayoutKey(a, &ld.config, dir, xfm),
    };
}

test "qwen4 cache bias: bias 0 routes as no flag, a bias favours cached experts at one row and never at a wide chunk, and its states keep a namespace (QWEN4_STQ_TINY)" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var ld: contract.Load = undefined;
            try ld.prepare(Q, dir, true);
            {
                errdefer ld.config.deinit(a);
                var budget: u64 = 1 << 30;
                const plan = while (budget <= 64 << 30) : (budget += 1 << 30) {
                    break model_load_streaming.planExpertStreamingWith(io, a, &ld.config, dir, budget, false, 0) catch continue;
                } else return error.TestUnexpectedResult;
                streaming_budget.applyStreamingPlan(&ld.config, plan, budget);
                // A cache of twenty experts a layer, of the pack's sixty-four: a one-row step misses.
                ld.config.expert_cache_bytes = 20 * ld.config.expertLayerCount() * plan.cache.expert_bytes;
                if (ld.config.expert_source_dir == null) ld.config.expert_source_dir = try a.dupe(u8, dir);
                try testing.expect(ld.config.expert_streaming and !ld.config.expert_resident);
                ld.config.test_skip_warm = true;
                ld.config.overrides.expert_cache_bias = null;
                try testing.expectEqual(@as(f32, 0), ld.config.expertCacheBias());
                ld.config.overrides.expert_cache_bias = .off;
                try testing.expectEqual(@as(f32, 0), ld.config.expertCacheBias());
                ld.config.overrides.expert_cache_bias = .{ .preset = .max };
                try testing.expectEqual(@as(f32, 2.0), ld.config.expertCacheBias());
                ld.config.overrides.expert_cache_bias = .off;
            }
            try ld.loadServed(dir);
            defer ld.close();

            var exact = try runOnLoaded(&ld, dir, ids);
            defer exact.deinit();
            try testing.expect(exact.key == null);

            ld.xfm.expert_stream.?.cache_bias = 8;
            ld.config.overrides.expert_cache_bias = .{ .raw = 8 };
            resetEngineCaches(ld.xfm.expert_stream.?);
            try ld.xfm.expert_stream.?.fixSpecMaps();
            var biased = try runOnLoaded(&ld, dir, ids);
            defer biased.deinit();
            // A wide chunk routes exactly; a one-row step takes a cached expert over a better one it would read.
            errdefer std.debug.print("exact fills {d}, bias 8 fills {d}, decode hashes {x} {x}\n", .{ exact.decode_fills, biased.decode_fills, exact.decode, biased.decode });
            try testing.expectEqual(exact.prefill, biased.prefill);
            try testing.expect(biased.decode != exact.decode);
            try testing.expect(biased.decode_fills < exact.decode_fills);
            try testing.expect(std.mem.indexOf(u8, biased.key orelse return error.TestUnexpectedResult, "-cbias3-") != null);

            // A row whose token is wide open takes a small delta down to 0: its step reads what the exact one does.
            const engine = ld.xfm.expert_stream.?;
            engine.cache_bias = 0.3;
            ld.config.overrides.expert_cache_bias = .{ .raw = 0.3 };
            for ([_]bool{ false, true }) |open| {
                if (open) engine.bias_ctrl.armRows(1, &.{0.0});
                defer engine.bias_ctrl.disarmRows();
                resetEngineCaches(engine);
                try engine.fixSpecMaps();
                var small = try runOnLoaded(&ld, dir, ids);
                defer small.deinit();
                try testing.expectEqual(open, small.decode_fills == exact.decode_fills);
            }
        }
    }.run);
}

test "qwen4 pick tolerance: a lossy pick keeps its states out of the exact namespace, and a tolerance and a bias do not share one (QWEN4_STQ_TINY)" {
    const a = testing.allocator;
    const saved = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = saved;
    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.arch = .qwen4;
    var engine = expert_stream.Engine{
        .allocator = a,
        .geometry = undefined,
        .plan = undefined,
        .store = undefined,
        .layers = &.{},
        .s = .{},
        .forward_clock = undefined,
        .cache_bias = 0,
    };
    xfm.expert_stream = &engine;
    const cfg = model_mod.ModelConfig{ .model_type = "qwen4_exp", .expert_layout = .trellis_k4 };

    expert_plan.shared().pick_tolerance = 0;
    try testing.expect((try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) == null);

    expert_plan.shared().pick_tolerance = 0.3;
    const picked = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(picked);
    engine.cache_bias = 8;
    const both = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(both);
    expert_plan.shared().pick_tolerance = 0.2;
    engine.cache_bias = 0;
    const other = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(other);
    expert_plan.shared().pick_tolerance = 0;
    engine.cache_bias = 8;
    const biased = (try prefix_arch.diskLayoutKey(a, &cfg, "", &xfm)) orelse return error.TestUnexpectedResult;
    defer a.free(biased);

    const keys = [_][]const u8{ picked, both, other, biased };
    try testing.expect(std.mem.indexOf(u8, picked, "-pick") != null);
    try testing.expect(std.mem.indexOf(u8, both, "-cbias3-r") != null);
    try testing.expect(std.mem.indexOf(u8, biased, "-cbias3-r") != null);
    for (keys, 0..) |x, i| for (keys[i + 1 ..]) |y| try testing.expect(!std.mem.eql(u8, x, y));
}

test "qwen4 plan: cached plan envelope matches cold probe bit-for-bit and runs forwards with zero PlanMiss (QWEN4_STQ_TINY)" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            const qwen4_arch = @import("arch.zig");
            const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
            const manifest = @import("../pipeline_manifest.zig");
            const plan_region = @import("../tensor/plan/plan_region.zig");
            const core = @import("../tensor/core.zig");
            const reg = mlx.engine.pipeline_registry;
            const stock = mlx.engine.stock_kernels;

            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();
            cooler_pipelines.shared().root_hook = tmp.dir;
            defer cooler_pipelines.shared().root_hook = null;
            defer cooler_pipelines.forget();
            defer reg.resetForTest();
            cooler_pipelines.planEnvelopeForTestPtr().* = true;
            defer cooler_pipelines.planEnvelopeForTestPtr().* = false;

            var ld: contract.Load = undefined;
            try ld.prepare(Q, dir, true);
            ld.config.test_skip_warm = true;
            try ld.load(dir);
            defer ld.close();
            const turn = arch_handle.turnFor(ld.h, &ld.config);
            defer turn.end();
            defer arch_sched.endRequest(&ld.config);

            const xfm = ld.xfm;
            const qs = qwen4_state.of(xfm);
            const scope = qwen4_arch.coolerPipelineScope(&ld.config);
            const seed_recipe: manifest.Recipe = .{ .kind = .stock, .function = "rms_loopedbfloat16", .key = "rms_loopedbfloat16" };
            const chunk: u32 = @min(64, @as(u32, @intCast(xfm.config.max_position_embeddings)));
            const pre_n = @min(ids.len, 12);
            const prompt = try a.alloc(i32, pre_n);
            defer a.free(prompt);
            for (prompt, ids[0..pre_n]) |*d, t| d.* = @intCast(t);

            // 1. Cold load: full dry probes + writes .plan.bin + manifest.bin.
            reg.resetForTest();
            var cold_narrow: plan_region.Need = undefined;
            var cold_encode: plan_region.Need = undefined;
            var cold_region: plan_region.Need = undefined;
            var cold_region_rows: usize = 0;
            var cold_layout: plan_region.Layout = undefined;
            var cold_hash: u64 = 0;
            {
                var pp = cooler_pipelines.beginScope(a, testing.io, scope);
                defer pp.deinit();
                try testing.expect(!pp.settle());
                try testing.expect(!cooler_pipelines.planEnvelopeReadAllowed());

                try qwen4_arch.planRecord(xfm, null);
                _ = try qwen4_arch.planArena(xfm, chunk);
                try qwen4_arch.planBuild(xfm);

                const p = qs.plans orelse return error.MissingPlans;
                cold_narrow = p.narrow;
                cold_encode = p.encode;
                cold_region = p.region;
                cold_region_rows = p.region_rows;
                cold_layout = p.layoutWith(p.region);

                const slot = try Slot.initWith(a, xfm.config.num_hidden_layers, p.kv);
                defer slot.deinit(a);
                try @import("qwen4_store.zig").reserveFor(xfm, &slot.cache, slot.entries, pre_n + 1, null);
                mlx.engine.close();
                const pre = try slot.forward(xfm, prompt);
                _ = mlx.mlx_array_free(pre);
                const tok = [_]i32{prompt[0]};
                const lg = try slot.forward(xfm, &tok);
                defer _ = mlx.mlx_array_free(lg);
                cold_hash = try bytesHash(lg, xfm.s);

                reg.record(seed_recipe);
                pp.store();
            }

            // Tear down plans to simulate a fresh process.
            if (qs.plans) |p| {
                p.deinit();
                a.destroy(p);
                qs.plans = null;
            }
            reg.resetForTest();
            stock.forget(seed_recipe.key);

            // 2. Warm load: trusted .same manifest hit -> restores from cached envelope (skipping dry probes).
            {
                var pp = cooler_pipelines.beginScope(a, testing.io, scope);
                defer pp.deinit();
                try testing.expect(pp.settle());
                try testing.expect(cooler_pipelines.planEnvelopeReadAllowed());

                try qwen4_arch.planRecord(xfm, null);
                const rec_p = qs.recorded orelse return error.MissingPlans;
                try testing.expect(!rec_p.envelope_dirty);
                _ = try qwen4_arch.planArena(xfm, chunk);
                try testing.expect(!rec_p.envelope_dirty);
                try qwen4_arch.planBuild(xfm);

                const p = qs.plans orelse return error.MissingPlans;
                try testing.expectEqual(cold_narrow, p.narrow);
                try testing.expectEqual(cold_encode, p.encode);
                try testing.expectEqual(cold_region, p.region);
                try testing.expectEqual(cold_region_rows, p.region_rows);
                try testing.expectEqual(cold_layout, p.layoutWith(p.region));

                const slot = try Slot.initWith(a, xfm.config.num_hidden_layers, p.kv);
                defer slot.deinit(a);
                try @import("qwen4_store.zig").reserveFor(xfm, &slot.cache, slot.entries, pre_n + 1, null);
                mlx.engine.close();
                mlx.engine.trim();

                const prev_gate = core.poolGate();
                try core.closePool(.refuse);
                defer core.closePool(prev_gate) catch {};

                const before = core.stats();
                const pre = try slot.forward(xfm, prompt);
                _ = mlx.mlx_array_free(pre);
                const tok = [_]i32{prompt[0]};
                const lg = try slot.forward(xfm, &tok);
                defer _ = mlx.mlx_array_free(lg);
                try testing.expect(core.stats().executions > before.executions);
                try testing.expectEqual(cold_hash, try bytesHash(lg, xfm.s));
            }
        }
    }.run);
}
