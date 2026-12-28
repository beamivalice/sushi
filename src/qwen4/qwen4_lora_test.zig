//! GPU parity and Cooler integration tests for Qwen4 regular (`T=1`, non-recurrent) LoRA
//! (`--lora <dir>`, `src/qwen4/qwen4_lora.zig`, `src/qwen4/qwen4_lora_rt.zig`).
//!
//! Covers:
//!   1. `0`-ULP bit-exact identity vs stock on zero-`B` `--lora` (prefill + decode + `0` late PSOs).
//!   2. All **14** dense Qwen4 targets (`5` GDN + `4` QSA + `5` MoE including `mlp.gate` and
//!      `mlp.shared_expert_gate`) at non-unit `scale = 2.0` (`alpha = 8.0, rank = 4`), verifying
//!      both `mlp.gate` and `mlp.shared_expert_gate` actively shift logits vs ablated controls.
//!   3. `0` late Metal PSOs across narrow prefill, wide prefill (`L = 72 > joined_rows_cap = 64`),
//!      solo decode (`L = 1`), joined batched decode (`forwardQwen4DecodeRows`), grouped verify
//!      (`forwardQwen4VerifyRows`), and packed multi-prompt prefill (`forwardQwen4PrefillRows`).
//!   4. 3-D `[B, S, 1]` `shared_expert_gate` reshape safety at `B = 2, S = 2` (`moeMlpWithLora`).
//!   5. `qwen4_sched.batchArm` (`arm_rows` only), `forwardMoeBatchedDecode` refusal
//!      (`error.LoraUnsupportedInBatchedDecode`), `diskLayoutKey` `-lora-v1-` isolation, and
//!      `EnvelopeKeyInput.lora` isolation.

const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const tensor_core = @import("../tensor/core.zig");
const model_mod = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const trunk_mod = @import("../trunk.zig");
const arch_handle = @import("../arch/handle.zig");
const arch_sched = @import("../arch/sched.zig");
const prefix_arch = @import("../arch/prefix.zig");
const contract = @import("../cooler_contract_test.zig");
const qwen4_lora = @import("qwen4_lora.zig");
const qwen4_state = @import("qwen4_state.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const qwen4_plan = @import("qwen4_plan.zig");
const qwen4_sched = @import("qwen4_sched.zig");
const expectError = @import("../test_expect.zig").expectError;
const Slot = @import("qwen4_test_support.zig").Qwen4TestSlot;

const io = std.Io.Threaded.global_single_threaded.io();

const SyntheticLoraOpts = struct {
    seed: u64 = 0x514C_0A14,
    rank: u32 = 4,
    alpha: f32 = 8.0,
    scale: f32 = 2.0,
    zero_all_b: bool = false,
    zero_router_b: bool = false,
    zero_shared_gate_b: bool = false,
    weight_dtype: []const u8 = "float32",
    lora_round: []const u8 = "sushi",
};

fn nextUnit(rng: *std.Random.SplitMix64, scale: f32) f32 {
    const u = rng.next();
    const frac: f32 = @as(f32, @floatFromInt(u & 0xFFFF)) / 65536.0;
    return (frac * 2.0 - 1.0) * scale;
}

fn writeSyntheticLoraDir(
    gpa: std.mem.Allocator,
    parent_dir: std.Io.Dir,
    sub: []const u8,
    cfg: *const model_mod.ModelConfig,
    opts: SyntheticLoraOpts,
) ![]u8 {
    try parent_dir.createDirPath(io, sub);
    var sub_dir = try parent_dir.openDir(io, sub, .{});
    defer sub_dir.close(io);

    var rng = std.Random.SplitMix64.init(opts.seed);

    const Entry = struct {
        name: []u8,
        shape: [2]usize,
        bytes: []u8,
    };
    var entries = std.ArrayList(Entry).empty;
    defer {
        for (entries.items) |e| {
            gpa.free(e.name);
            gpa.free(e.bytes);
        }
        entries.deinit(gpa);
    }

    var adapted_layers = std.ArrayList(u32).empty;
    defer adapted_layers.deinit(gpa);
    var targets_seen: [qwen4_lora.Target.count]bool = @splat(false);

    const rank: usize = opts.rank;
    for (0..cfg.num_hidden_layers) |li_u| {
        const li: u32 = @intCast(li_u);
        const is_lin = cfg.isLinearLayer(li);
        var layer_used = false;
        for (std.enums.values(qwen4_lora.Target)) |tgt| {
            if (tgt.isGdn() and !is_lin) continue;
            if (tgt.isFullAttn() and is_lin) continue;
            if (tgt == .moe_gate and cfg.num_experts == 0) continue;
            if ((tgt == .shared_expert_gate or tgt == .shared_gate or tgt == .shared_up or tgt == .shared_down) and
                cfg.shared_expert_intermediate_size == 0) continue;

            const dims = try qwen4_lora.targetDims(cfg, li, tgt);
            layer_used = true;
            targets_seen[@backingInt(tgt)] = true;

            const mag: f32 = if (tgt == .moe_gate or tgt == .shared_expert_gate) 0.40 else 0.08;
            const force_zero_b = opts.zero_all_b or
                (tgt == .moe_gate and opts.zero_router_b) or
                (tgt == .shared_expert_gate and opts.zero_shared_gate_b);

            const a_elems = dims[0] * rank;
            const a_bytes = try gpa.alloc(u8, a_elems * 4);
            errdefer gpa.free(a_bytes);
            for (0..a_elems) |k| {
                const v = nextUnit(&rng, mag);
                std.mem.writeInt(u32, a_bytes[k * 4 ..][0..4], @bitCast(v), .little);
            }
            const a_name = try std.fmt.allocPrint(gpa, "blocks.{d}.{s}.lora_a", .{ li, tgt.suffix() });
            errdefer gpa.free(a_name);
            try entries.append(gpa, .{ .name = a_name, .shape = .{ dims[0], rank }, .bytes = a_bytes });

            const b_elems = rank * dims[1];
            const b_bytes = try gpa.alloc(u8, b_elems * 4);
            errdefer gpa.free(b_bytes);
            for (0..b_elems) |k| {
                // Always advance `rng` so ablated controls keep identical weights on all non-ablated targets!
                const drawn = nextUnit(&rng, mag);
                const v: f32 = if (force_zero_b) 0.0 else drawn;
                std.mem.writeInt(u32, b_bytes[k * 4 ..][0..4], @bitCast(v), .little);
            }
            const b_name = try std.fmt.allocPrint(gpa, "blocks.{d}.{s}.lora_b", .{ li, tgt.suffix() });
            errdefer gpa.free(b_name);
            try entries.append(gpa, .{ .name = b_name, .shape = .{ rank, dims[1] }, .bytes = b_bytes });
        }
        if (layer_used) try adapted_layers.append(gpa, li);
    }

    var hdr_buf = std.ArrayList(u8).empty;
    defer hdr_buf.deinit(gpa);
    try hdr_buf.append(gpa, '{');
    var offset: usize = 0;
    for (entries.items, 0..) |e, idx| {
        if (idx > 0) try hdr_buf.append(gpa, ',');
        try hdr_buf.print(
            gpa,
            "\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}",
            .{ e.name, e.shape[0], e.shape[1], offset, offset + e.bytes.len },
        );
        offset += e.bytes.len;
    }
    try hdr_buf.append(gpa, '}');

    var sf_bytes = std.ArrayList(u8).empty;
    defer sf_bytes.deinit(gpa);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, hdr_buf.items.len, .little);
    try sf_bytes.appendSlice(gpa, &len_le);
    try sf_bytes.appendSlice(gpa, hdr_buf.items);
    for (entries.items) |e| try sf_bytes.appendSlice(gpa, e.bytes);

    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(sf_bytes.items, &sha, .{});
    const sha_hex = std.fmt.bytesToHex(sha, .lower);

    var jbuf = std.ArrayList(u8).empty;
    defer jbuf.deinit(gpa);
    try jbuf.print(
        gpa,
        \\{{"format":"layerstream-sushi-wide1","base_model":"qwen4_tiny","boundary_layer":0,"rank":{d},"alpha":{d},"scale":{d},"lora_round":"{s}","weight_dtype":"{s}","adapter_sha256":"{s}","sushi_compatible":true,"unsupported_sushi_targets":[],"adapter_layers":[
    ,
        .{ opts.rank, opts.alpha, opts.scale, opts.lora_round, opts.weight_dtype, &sha_hex },
    );
    for (adapted_layers.items, 0..) |li, idx| {
        if (idx > 0) try jbuf.append(gpa, ',');
        try jbuf.print(gpa, "{d}", .{li});
    }
    try jbuf.appendSlice(gpa, "],\"targets\":[");
    var first_t = true;
    for (std.enums.values(qwen4_lora.Target)) |tgt| {
        if (!targets_seen[@backingInt(tgt)]) continue;
        if (!first_t) try jbuf.append(gpa, ',');
        first_t = false;
        try jbuf.print(gpa, "\"{s}\"", .{tgt.suffix()});
    }
    try jbuf.appendSlice(gpa, "]}");

    try sub_dir.writeFile(io, .{ .sub_path = qwen4_lora.manifest_filename, .data = jbuf.items });
    try sub_dir.writeFile(io, .{ .sub_path = qwen4_lora.weights_filename, .data = sf_bytes.items });

    var rp_buf: [std.fs.max_path_bytes]u8 = undefined;
    const rp_len = try sub_dir.realPath(io, &rp_buf);
    return gpa.dupe(u8, rp_buf[0..rp_len]);
}

fn readF32Owned(gpa: std.mem.Allocator, arr: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n: usize = @intCast(mlx.mlx_array_size(wide));
    const out = try gpa.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(wide).?[0..n]);
    return out;
}

fn readBf16BitsHash(arr: mlx.mlx_array, s: mlx.mlx_stream) !u64 {
    const owned_wide = mlx.engine.widePhase();
    defer owned_wide.end();
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    try mlx.check(mlx.mlx_astype(&wide, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(wide));
    const n: usize = @intCast(mlx.mlx_array_size(wide));
    const slice = mlx.mlx_array_data_float32(wide).?[0..n];
    for (slice) |v| try testing.expect(std.math.isFinite(v));
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(slice));
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var m: f32 = 0;
    for (a, b) |x, y| {
        const d = @abs(x - y);
        if (d > m) m = d;
    }
    return m;
}

test "qwen4_lora GPU: 0-ULP zero-B identity, 14-target Cooler seal (0 late PSOs), wide prefill, batched decode, verify rows, packed prefill, and B>1 shared_expert_gate" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, ids: []const u32) !void {
            const a = testing.allocator;
            var tmp = testing.tmpDir(.{ .iterate = true });
            defer tmp.cleanup();

            const prompt_len: usize = @min(ids.len, 16);
            const prompt = try a.alloc(i32, prompt_len);
            defer a.free(prompt);
            for (prompt, ids[0..prompt_len]) |*d, t| d.* = @intCast(t);
            const dec_toks = [4]i32{
                prompt[1 % prompt_len],
                prompt[3 % prompt_len],
                prompt[5 % prompt_len],
                prompt[7 % prompt_len],
            };

            // 1. Stock Cooler served load -> baseline prefill + 4 decode hashes.
            var stock_prefill_hash: u64 = 0;
            var stock_decode_hashes: [4]u64 = undefined;
            var base_cfg: model_mod.ModelConfig = undefined;
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                base_cfg = ld.config;
                try ld.loadServed(dir);
                defer ld.close();

                try testing.expect(!ld.config.lora.active);
                try testing.expect((try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)) == null);

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                const h = try slot.forward(ld.xfm, prompt);
                defer _ = mlx.mlx_array_free(h);
                stock_prefill_hash = try readBf16BitsHash(h, ld.xfm.s);
                slot.ctx.skip_lm_head = false;
                for (dec_toks, 0..) |tok, i| {
                    const logits = try slot.forward(ld.xfm, &.{tok});
                    defer _ = mlx.mlx_array_free(logits);
                    stock_decode_hashes[i] = try readBf16BitsHash(logits, ld.xfm.s);
                }
            }

            const zero_b_dir = try writeSyntheticLoraDir(a, tmp.dir, "zero_b", &base_cfg, .{ .zero_all_b = true });
            defer a.free(zero_b_dir);
            const full_dir = try writeSyntheticLoraDir(a, tmp.dir, "full_14", &base_cfg, .{});
            defer a.free(full_dir);
            const no_router_dir = try writeSyntheticLoraDir(a, tmp.dir, "no_router", &base_cfg, .{ .zero_router_b = true });
            defer a.free(no_router_dir);
            const no_shgate_dir = try writeSyntheticLoraDir(a, tmp.dir, "no_shgate", &base_cfg, .{ .zero_shared_gate_b = true });
            defer a.free(no_shgate_dir);

            // 2. Zero-B `--lora` -> 0-ULP bit-exact match vs stock + 0 late PSOs!
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.lora.spec = .{ .dir = zero_b_dir };
                try ld.loadServed(dir);
                defer ld.close();

                try testing.expect(ld.config.lora.active);
                try testing.expectEqual(@as(u64, 0), ld.config.lora.resident_bytes);
                const key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
                defer a.free(key);
                try testing.expect(std.mem.indexOf(u8, key, "-lora-v1-") != null);

                const late0 = tensor_core.testPtrs().pipelines_late.*;
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                const h = try slot.forward(ld.xfm, prompt);
                defer _ = mlx.mlx_array_free(h);
                try testing.expectEqual(stock_prefill_hash, try readBf16BitsHash(h, ld.xfm.s));
                slot.ctx.skip_lm_head = false;
                for (dec_toks, 0..) |tok, i| {
                    const logits = try slot.forward(ld.xfm, &.{tok});
                    defer _ = mlx.mlx_array_free(logits);
                    try testing.expectEqual(stock_decode_hashes[i], try readBf16BitsHash(logits, ld.xfm.s));
                }
                try testing.expectEqual(late0, tensor_core.testPtrs().pipelines_late.*);
            }

            // 3. Ablated controls (`no_router` and `no_shgate`) -> grab decode[0] hashes to prove
            //    `mlp.gate` and `mlp.shared_expert_gate` both actively steer the forward pass!
            var no_router_hash: u64 = 0;
            {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.lora.spec = .{ .dir = no_router_dir };
                try ld.loadServed(dir);
                defer ld.close();

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try slot.forward(ld.xfm, prompt));
                slot.ctx.skip_lm_head = false;
                const lg = try slot.forward(ld.xfm, &.{dec_toks[0]});
                defer _ = mlx.mlx_array_free(lg);
                no_router_hash = try readBf16BitsHash(lg, ld.xfm.s);
            }

            var no_shgate_hash: u64 = 0;
            if (base_cfg.shared_expert_intermediate_size > 0) {
                var ld: contract.Load = undefined;
                try ld.prepare(Q, dir, true);
                ld.config.lora.spec = .{ .dir = no_shgate_dir };
                try ld.loadServed(dir);
                defer ld.close();

                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                const slot = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer slot.deinit(a);
                slot.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try slot.forward(ld.xfm, prompt));
                slot.ctx.skip_lm_head = false;
                const lg = try slot.forward(ld.xfm, &.{dec_toks[0]});
                defer _ = mlx.mlx_array_free(lg);
                no_shgate_hash = try readBf16BitsHash(lg, ld.xfm.s);
            }

            // 4. Full 14-target `--lora` (`scale = 2.0`) served Cooler load!
            var ld: contract.Load = undefined;
            try ld.prepare(Q, dir, true);
            ld.config.lora.spec = .{ .dir = full_dir };
            try ld.loadServed(dir);
            defer ld.close();

            try testing.expect(ld.isCoolerStream());
            try testing.expect(ld.config.lora.active);
            try testing.expectEqual(@as(u32, 4), ld.config.lora.rank);
            try testing.expectApproxEqAbs(@as(f32, 2.0), ld.config.lora.scale, 1e-6);
            try testing.expect(ld.config.lora.resident_bytes > 0);

            const full_key = (try prefix_arch.diskLayoutKey(a, &ld.config, dir, ld.xfm)).?;
            defer a.free(full_key);
            try testing.expect(std.mem.indexOf(u8, full_key, "-lora-v1-") != null);

            // EnvelopeKeyInput.lora isolation check.
            {
                const k_none = qwen4_plan.envelopeKey(.{
                    .manifest_key = .{ .scope = @splat('0'), .build = @splat('0') },
                    .reach = 128,
                    .joined = 2,
                    .kv = ld.xfm.cache.config,
                });
                const k_lora = qwen4_plan.envelopeKey(.{
                    .manifest_key = .{ .scope = @splat('0'), .build = @splat('0') },
                    .reach = 128,
                    .joined = 2,
                    .kv = ld.xfm.cache.config,
                    .lora = .{ .rank = 4, .w_dtype_tag = 3, .round_tag = 0, .digest = ld.config.lora.digest },
                });
                try testing.expect(!std.mem.eql(u8, &k_none, &k_lora));
            }

            const late_before = tensor_core.testPtrs().pipelines_late.*;

            {
                const turn = arch_handle.turnFor(ld.h, &ld.config);
                defer turn.end();
                defer arch_sched.endRequest(&ld.config);

                // 4a. Solo prefill + decode -> shifts from stock, `no_router`, and `no_shgate`!
                const solo_a = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer solo_a.deinit(a);
                solo_a.ctx.skip_lm_head = true;
                const h_a = try solo_a.forward(ld.xfm, prompt);
                const full_prefill_hash = try readBf16BitsHash(h_a, ld.xfm.s);
                _ = mlx.mlx_array_free(h_a);
                try testing.expect(full_prefill_hash != stock_prefill_hash);
                solo_a.ctx.skip_lm_head = false;

                const solo_lg0 = try solo_a.forward(ld.xfm, &.{dec_toks[0]});
                const solo_lg0_hash = try readBf16BitsHash(solo_lg0, ld.xfm.s);
                const solo_a_f32 = try readF32Owned(a, solo_lg0, ld.xfm.s);
                defer a.free(solo_a_f32);
                _ = mlx.mlx_array_free(solo_lg0);

                try testing.expect(solo_lg0_hash != stock_decode_hashes[0]);
                try testing.expect(solo_lg0_hash != no_router_hash);
                if (base_cfg.shared_expert_intermediate_size > 0) {
                    try testing.expect(solo_lg0_hash != no_shgate_hash);
                }

                // Second distinct prompt for 2-row batched decode & packed prefill parity!
                var prompt_b: [16]i32 = undefined;
                const pb_len: usize = @min(prompt_len, 12);
                for (0..pb_len) |i| prompt_b[i] = prompt[(i + 2) % prompt_len];

                const solo_b = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                defer solo_b.deinit(a);
                solo_b.ctx.skip_lm_head = true;
                _ = mlx.mlx_array_free(try solo_b.forward(ld.xfm, prompt_b[0..pb_len]));
                solo_b.ctx.skip_lm_head = false;
                const solo_lg_b = try solo_b.forward(ld.xfm, &.{dec_toks[1]});
                const solo_b_f32 = try readF32Owned(a, solo_lg_b, ld.xfm.s);
                defer a.free(solo_b_f32);
                _ = mlx.mlx_array_free(solo_lg_b);

                // 4b. `forwardMoeBatchedDecode` refuses `--lora`, while `forwardQwen4DecodeRows` matches solo 0-ULP!
                {
                    const j0 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer j0.deinit(a);
                    const j1 = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer j1.deinit(a);

                    const dummy_ctxs = [_]*trunk_mod.ForwardCtx{ &j0.ctx, &j1.ctx };
                    const dummy_toks = [_]u32{ @intCast(dec_toks[0]), @intCast(dec_toks[1]) };
                    const dummy_offs = [_]u32{ 0, 0 };
                    try expectError(
                        error.LoraUnsupportedInBatchedDecode,
                        qwen4_forward.forwardMoeBatchedDecode(ld.xfm, &dummy_toks, &dummy_ctxs, &dummy_offs, null),
                    );
                    if (qwen4_sched.batchArm(ld.xfm, &dummy_ctxs)) |arm| {
                        try testing.expectEqual(@as(u8, 1), arm.arm); // arm_rows, never arm_padded
                    }

                    // Packed prefill (`forwardQwen4PrefillRows`) over `[prompt, prompt_b]` + 2-row `forwardQwen4DecodeRows`!
                    var pf_rows: [2]model_handle.PrefilledRow = @splat(.{});
                    defer for (&pf_rows) |*r| r.deinit();
                    const pf_ptrs = [_]*model_handle.PrefilledRow{ &pf_rows[0], &pf_rows[1] };
                    j0.ctx.skip_lm_head = true;
                    j1.ctx.skip_lm_head = true;
                    j0.bindPass(prompt.len);
                    j1.bindPass(pb_len);
                    const t0 = blk_t0: {
                        const h_s = mlx.engine.enter(ld.xfm.s);
                        defer h_s.end();
                        break :blk_t0 try mlx.newData(prompt.ptr, &.{ 1, @intCast(prompt.len) }, .int32);
                    };
                    defer _ = mlx.mlx_array_free(t0);
                    const t1 = blk_t1: {
                        const h_s = mlx.engine.enter(ld.xfm.s);
                        defer h_s.end();
                        break :blk_t1 try mlx.newData(&prompt_b, &.{ 1, @intCast(pb_len) }, .int32);
                    };
                    defer _ = mlx.mlx_array_free(t1);
                    try qwen4_forward.forwardQwen4PrefillRows(ld.xfm, &.{ t0, t1 }, &dummy_ctxs, &pf_ptrs);

                    j0.ctx.skip_lm_head = false;
                    j1.ctx.skip_lm_head = false;
                    j0.bindPass(1);
                    j1.bindPass(1);
                    const joined_out = try qwen4_forward.forwardQwen4DecodeRows(ld.xfm, &dummy_toks, &dummy_ctxs, null);
                    defer {
                        for (joined_out) |v| _ = mlx.mlx_array_free(v);
                        a.free(joined_out);
                    }
                    const j0_f32 = try readF32Owned(a, joined_out[0], ld.xfm.s);
                    defer a.free(j0_f32);
                    const j1_f32 = try readF32Owned(a, joined_out[1], ld.xfm.s);
                    defer a.free(j1_f32);
                    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(solo_a_f32, j0_f32));
                    try testing.expectEqual(@as(f32, 0.0), maxAbsDiff(solo_b_f32, j1_f32));

                    // 4c. Grouped verify rows (`forwardQwen4VerifyRows`, 2 slots x 3 tokens = 6 rows) vs solo verify!
                    const v_ids0 = [3]i32{ dec_toks[1], dec_toks[2], dec_toks[3] };
                    const v_ids1 = [3]i32{ dec_toks[2], dec_toks[3], dec_toks[0] };

                    // Solo verify reference on `solo_a` and `solo_b`:
                    const sv_a = try solo_a.forward(ld.xfm, &v_ids0);
                    const sv_a_f32 = try readF32Owned(a, sv_a, ld.xfm.s);
                    defer a.free(sv_a_f32);
                    _ = mlx.mlx_array_free(sv_a);

                    const sv_b = try solo_b.forward(ld.xfm, &v_ids1);
                    const sv_b_f32 = try readF32Owned(a, sv_b, ld.xfm.s);
                    defer a.free(sv_b_f32);
                    _ = mlx.mlx_array_free(sv_b);

                    j0.bindPass(3);
                    j1.bindPass(3);
                    const vt0 = blk_v0: {
                        const h_s = mlx.engine.enter(ld.xfm.s);
                        defer h_s.end();
                        break :blk_v0 try mlx.newData(&v_ids0, &.{ 1, 3 }, .int32);
                    };
                    defer _ = mlx.mlx_array_free(vt0);
                    const vt1 = blk_v1: {
                        const h_s = mlx.engine.enter(ld.xfm.s);
                        defer h_s.end();
                        break :blk_v1 try mlx.newData(&v_ids1, &.{ 1, 3 }, .int32);
                    };
                    defer _ = mlx.mlx_array_free(vt1);
                    const v_toks = [_]mlx.mlx_array{ vt0, vt1 };
                    try testing.expect(qwen4_forward.qwen4VerifyRowsEligible(ld.xfm, &v_toks, &dummy_ctxs));
                    {
                        var out_lg: [2]mlx.mlx_array = undefined;
                        var out_last: [2]mlx.mlx_array = undefined;
                        var out_all: [2]mlx.mlx_array = undefined;
                        try qwen4_forward.forwardQwen4VerifyRows(ld.xfm, &v_toks, &dummy_ctxs, &out_lg, &out_last, &out_all);
                        defer for (0..2) |k| {
                            _ = mlx.mlx_array_free(out_lg[k]);
                            _ = mlx.mlx_array_free(out_last[k]);
                            _ = mlx.mlx_array_free(out_all[k]);
                        };
                        const gv0_f32 = try readF32Owned(a, out_lg[0], ld.xfm.s);
                        defer a.free(gv0_f32);
                        const gv1_f32 = try readF32Owned(a, out_lg[1], ld.xfm.s);
                        defer a.free(gv1_f32);
                        try testing.expect(maxAbsDiff(sv_a_f32, gv0_f32) <= 1e-3);
                        try testing.expect(maxAbsDiff(sv_b_f32, gv1_f32) <= 1e-3);
                    }
                }

                // 4d. Wide prefill (`L = 72 > joined_rows_cap = 64`) -> 0 late PSOs!
                {
                    var wide72: [72]i32 = undefined;
                    for (&wide72, 0..) |*dst, idx| dst.* = prompt[idx % prompt.len];
                    const sl_wide = try Slot.initWith(a, ld.xfm.config.num_hidden_layers, ld.xfm.cache.config);
                    defer sl_wide.deinit(a);
                    const lg_wide = try sl_wide.forward(ld.xfm, &wide72);
                    defer _ = mlx.mlx_array_free(lg_wide);
                    _ = try readBf16BitsHash(lg_wide, ld.xfm.s);
                }

                // 4e. 3-D `[B = 2, S = 2, hidden]` `moeMlpWithLora` exercises `[B, S, 1]` `shared_expert_gate` reshape!
                if (ld.xfm.moe_layers) |ml| {
                    if (ml.len > 0 and ml[0].mlp == .moe) {
                        const wp = mlx.engine.widePhase();
                        defer wp.end();
                        const lr = qwen4_state.ofConst(ld.xfm).lora.?;
                        const h_dim: usize = ld.xfm.config.hidden_size;
                        const x_buf = try a.alloc(f32, 2 * 2 * h_dim);
                        defer a.free(x_buf);
                        for (x_buf, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
                        const x3_f32 = blk_x3: {
                            const hs = mlx.engine.enter(ld.xfm.s);
                            defer hs.end();
                            break :blk_x3 try mlx.newData(x_buf.ptr, &.{ 2, 2, @intCast(h_dim) }, .float32);
                        };
                        defer _ = mlx.mlx_array_free(x3_f32);
                        var x3 = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(x3);
                        try mlx.check(mlx.mlx_astype(&x3, x3_f32, .bfloat16, ld.xfm.s));
                        try mlx.check(mlx.mlx_array_eval(x3));

                        const y3 = try qwen4_moe.moeMlpWithLora(ld.xfm, x3, &ml[0].mlp.moe, null, lr.layerAt(0));
                        defer _ = mlx.mlx_array_free(y3);
                        const ysh = mlx.getShape(y3);
                        try testing.expectEqual(@as(usize, 3), ysh.len);
                        try testing.expectEqual(@as(c_int, 2), ysh[0]);
                        try testing.expectEqual(@as(c_int, 2), ysh[1]);
                        try testing.expectEqual(@as(c_int, @intCast(h_dim)), ysh[2]);
                        _ = try readBf16BitsHash(y3, ld.xfm.s);
                    }
                }
            }

            // ZERO late Metal PSOs compiled across narrow prefill, wide prefill (L=72), solo decode,
            // joined batched decode, grouped verify rows, packed prefill, and B=2 MoE!
            try testing.expectEqual(late_before, tensor_core.testPtrs().pipelines_late.*);
        }
    }.run);
}

test "qwen4_lora: numerical parity against CPU reference across f32/bf16/f16, rank=1, trainer/sushi, and wide prefill" {
    try contract.qwenTinyServed(struct {
        fn run(comptime Q: type, dir: []const u8, _: []const u32) !void {
            const a = testing.allocator;
            var ld: contract.Load = undefined;
            try ld.prepare(Q, dir, true);
            try ld.loadServed(dir);
            defer ld.close();
            const s = ld.xfm.s;
            const loop_ops = @import("../tensor/loop_ops.zig");
            const qwen4_common = @import("qwen4_common.zig");
            const qwen4_lora_rt = @import("qwen4_lora_rt.zig");

            const rows_cases = [_]usize{ 1, 72 };
            const ranks = [_]usize{ 1, 4 };
            const dtypes = [_]mlx.mlx_dtype{ .float32, .bfloat16, .float16 };
            const rounds = [_]loop_ops.Round{ .sushi, .trainer };
            const in_dim: usize = 32;
            const out_dim: usize = 24;
            const scale: f32 = 2.5;

            for (dtypes) |w_dt| {
                for (rounds) |rnd| {
                    var rt_dummy: qwen4_common.Qwen4LoraRuntime = .{
                        .gpa = a,
                        .rank = 1,
                        .scale = scale,
                        .w_dtype = w_dt,
                        .w_dtype_tag = 0,
                        .round = rnd,
                        .round_tag = 0,
                        .digest = 0,
                        .resident_bytes = 0,
                        .active_layers = 0,
                        .active_pairs = 0,
                        .layers = &.{},
                    };
                    try qwen4_lora_rt.warmPipelines(&rt_dummy, s, .bfloat16);

                    for (ranks) |r| {
                        for (rows_cases) |rows| {
                            const x_f32 = try a.alloc(f32, rows * in_dim);
                            defer a.free(x_f32);
                            const base_f32 = try a.alloc(f32, rows * out_dim);
                            defer a.free(base_f32);
                            const at_f32 = try a.alloc(f32, r * in_dim);
                            defer a.free(at_f32);
                            const b_f32 = try a.alloc(f32, r * out_dim);
                            defer a.free(b_f32);
                            for (x_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.125;
                            for (base_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
                            for (at_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.0625;
                            for (b_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.0625;

                            // CPU oracle: y = base + scale * (x @ A) @ B
                            const ref = try a.alloc(f32, rows * out_dim);
                            defer a.free(ref);
                            for (0..rows) |row_i| {
                                var mid_cpu: [4]f32 = @splat(0);
                                for (0..r) |ri| {
                                    var acc: f32 = 0;
                                    for (0..in_dim) |k| acc += x_f32[row_i * in_dim + k] * at_f32[ri * in_dim + k];
                                    mid_cpu[ri] = acc;
                                }
                                for (0..out_dim) |j| {
                                    var acc: f32 = 0;
                                    for (0..r) |ri| acc += mid_cpu[ri] * b_f32[ri * out_dim + j];
                                    ref[row_i * out_dim + j] = base_f32[row_i * out_dim + j] + scale * acc;
                                }
                            }

                            const mk = struct {
                                fn f(st: mlx.mlx_stream, data: []const f32, sh: []const c_int, dt: mlx.mlx_dtype) !mlx.mlx_array {
                                    const raw = blk: {
                                        const hs = mlx.engine.enter(st);
                                        defer hs.end();
                                        break :blk try mlx.newData(data.ptr, sh, .float32);
                                    };
                                    if (dt == .float32) return raw;
                                    defer _ = mlx.mlx_array_free(raw);
                                    var cast = mlx.mlx_array_new();
                                    errdefer _ = mlx.mlx_array_free(cast);
                                    try mlx.check(mlx.mlx_astype(&cast, raw, dt, st));
                                    return cast;
                                }
                            }.f;

                            const x_arr = try mk(s, x_f32, &.{ @intCast(rows), @intCast(in_dim) }, .bfloat16);
                            defer _ = mlx.mlx_array_free(x_arr);
                            const base_arr = try mk(s, base_f32, &.{ @intCast(rows), @intCast(out_dim) }, .bfloat16);
                            defer _ = mlx.mlx_array_free(base_arr);
                            const at_arr = try mk(s, at_f32, &.{ @intCast(r), @intCast(in_dim) }, w_dt);
                            defer _ = mlx.mlx_array_free(at_arr);
                            const b_arr = try mk(s, b_f32, &.{ @intCast(r), @intCast(out_dim) }, w_dt);
                            defer _ = mlx.mlx_array_free(b_arr);

                            const mid_gpu = try loop_ops.loraDown(s, x_arr, at_arr);
                            defer _ = mlx.mlx_array_free(mid_gpu);
                            const y_gpu = try loop_ops.loraUpAdd(s, base_arr, mid_gpu, b_arr, scale, rnd, .bfloat16);
                            defer _ = mlx.mlx_array_free(y_gpu);
                            const got = try readF32Owned(a, y_gpu, s);
                            defer a.free(got);

                            try testing.expect(maxAbsDiff(ref, got) <= 0.03);
                        }
                    }
                }
            }
        }
    }.run);
}
