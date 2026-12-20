//! Unit and metallib completeness tests for `src/tensor/stock.zig`.

const std = @import("std");
const testing = std.testing;
const metal = @import("../metal.zig");
const core = @import("core.zig");
const ops = @import("ops.zig");
const stock = @import("stock.zig");
const matmul = @import("matmul.zig");
const registry = @import("pipeline_registry.zig");
const manifest = @import("../pipeline_manifest.zig");
const device = @import("sushi_device");
const expectError = @import("../test_expect.zig").expectError;

const Tensor = core.Tensor;
const Dtype = core.Dtype;

/// Collects resolved or raw FC PSO specialization checks and compiles them in parallel across worker threads.
const PsoBatch = struct {
    const catalog = @import("../metallib_catalog.zig");

    const Item = struct {
        fn_name: [512]u8 = undefined,
        fn_len: usize = 0,
        flags: [catalog.max_fc_bools]metal.Flag = undefined,
        n_flags: usize = 0,
        ints: [catalog.max_fc_ints]metal.IntConstant = undefined,
        n_ints: usize = 0,
        min_threads: usize = 0,
        exact: bool = false,

        fn zname(self: *const @This()) [:0]const u8 {
            return self.fn_name[0..self.fn_len :0];
        }
    };

    items: std.ArrayList(Item) = .empty,

    fn deinit(self: *@This(), alloc: std.mem.Allocator) void {
        self.items.deinit(alloc);
    }

    fn addResolved(self: *@This(), alloc: std.mem.Allocator, r: *const catalog.Resolved, min_threads: usize) !void {
        var it: Item = .{ .min_threads = min_threads };
        const name = r.fnName();
        if (name.len >= it.fn_name.len) return error.TensorShape;
        @memcpy(it.fn_name[0..name.len], name);
        it.fn_name[name.len] = 0;
        it.fn_len = name.len;
        for (r.flagSlice(), 0..) |f, i| it.flags[i] = .{ .index = f.index, .value = f.value };
        it.n_flags = r.n_flags;
        for (r.intSlice(), 0..) |c, i| it.ints[i] = .{ .index = c.index, .value = c.value };
        it.n_ints = r.n_ints;
        try self.items.append(alloc, it);
    }

    fn addRaw(self: *@This(), alloc: std.mem.Allocator, fn_name: []const u8, flags: []const metal.Flag, ints: []const metal.IntConstant, min_threads: usize, exact: bool) !void {
        var it: Item = .{ .min_threads = min_threads, .exact = exact };
        if (fn_name.len >= it.fn_name.len or flags.len > it.flags.len or ints.len > it.ints.len) return error.TensorShape;
        @memcpy(it.fn_name[0..fn_name.len], fn_name);
        it.fn_name[fn_name.len] = 0;
        it.fn_len = fn_name.len;
        @memcpy(it.flags[0..flags.len], flags);
        it.n_flags = flags.len;
        @memcpy(it.ints[0..ints.len], ints);
        it.n_ints = ints.len;
        try self.items.append(alloc, it);
    }

    fn verify(self: *const @This(), dev: *const metal.Device, mlib: metal.Library) !void {
        if (self.items.items.len == 0) return;
        const Ctx = struct {
            dev: *const metal.Device,
            mlib: metal.Library,
            items: []const Item,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(usize) = .init(0),
            first_bad: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
            first_tg: std.atomic.Value(usize) = .init(0),

            fn run(c: *@This()) void {
                while (true) {
                    const i = c.next.fetchAdd(1, .monotonic);
                    if (i >= c.items.len) return;
                    const it = &c.items[i];
                    const p = c.dev.pipelineOfConstants(c.mlib, it.zname(), it.flags[0..it.n_flags], it.ints[0..it.n_ints]) catch {
                        _ = c.failed.fetchAdd(1, .monotonic);
                        _ = c.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic);
                        continue;
                    };
                    defer p.release();
                    const ok = if (it.exact) p.max_threads == it.min_threads else p.max_threads >= it.min_threads;
                    if (!ok) {
                        _ = c.failed.fetchAdd(1, .monotonic);
                        if (c.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic) == null) {
                            c.first_tg.store(p.max_threads, .release);
                        }
                    }
                }
            }
        };
        var ctx: Ctx = .{ .dev = dev, .mlib = mlib, .items = self.items.items };
        const n_workers: usize = @min(@min(std.Thread.getCpuCount() catch 8, 16), self.items.items.len);
        var workers: [16]std.Thread = undefined;
        var started: usize = 0;
        for (workers[0..n_workers]) |*w| {
            w.* = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
            started += 1;
        }
        if (started == 0) ctx.run();
        for (workers[0..started]) |w| w.join();
        errdefer {
            const bad = ctx.first_bad.load(.acquire);
            if (bad < self.items.items.len) {
                std.debug.print("PSO batch fail #{d}: {s} max_threads={d} want>={d}\n", .{
                    bad, self.items.items[bad].zname(), ctx.first_tg.load(.acquire), self.items.items[bad].min_threads,
                });
            }
        }
        try testing.expectEqual(@as(usize, 0), ctx.failed.load(.acquire));
    }
};

fn readU16(t: *const Tensor) ![]const u16 {
    const b = try core.hostRead(t);
    return std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(b)));
}

/// An identity matmul accumulates into `+0.0f`, so IEEE-754 `+0.0f + 1.0 * (-0.0f)` yields `+0.0h` (`0x0000`)
/// even when a codebook codeword decodes `-0.0h` (`0x8000`). Every nonzero half matches bit-for-bit.
fn canonF16Zero(bits: u16) u16 {
    return if (bits == 0x8000) 0 else bits;
}

fn expectMatmulU16(want: []const u16, got: []const u16) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqual(canonF16Zero(w), g);
}

test "stock metallib: metallibPath resolves sushi.metallib and never mlx.metallib" {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try stock.metallibPath(&buf);
    try testing.expect(std.mem.endsWith(u8, path, "/sushi.metallib"));
    try testing.expect(!std.mem.endsWith(u8, path, "/mlx.metallib"));
    try testing.expect(std.c.access(path.ptr, std.c.F_OK) == 0);
}

test "stock metallib: every kernel src/tensor can construct across all GPU classes exists in sushi.metallib" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});

    var missing: usize = 0;
    var first_buf: [192]u8 = undefined;
    var first_len: usize = 0;
    const Check = struct {
        map: *const std.StringHashMapUnmanaged(void),
        missing: *usize,
        first_buf: *[192]u8,
        first_len: *usize,
        fn has(self: @This(), name: []const u8) void {
            if (!self.map.contains(name)) {
                if (self.first_len.* == 0) {
                    const n = @min(name.len, self.first_buf.len);
                    @memcpy(self.first_buf[0..n], name[0..n]);
                    self.first_len.* = n;
                }
                self.missing.* += 1;
            }
        }
        fn fmt(self: @This(), comptime pattern: []const u8, args: anytype) void {
            var buf: [192]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, pattern, args) catch unreachable;
            self.has(s);
        }
    };
    const check: Check = .{ .map = &have, .missing = &missing, .first_buf = &first_buf, .first_len = &first_len };
    const floats = [_][]const u8{ "float16", "bfloat16", "float32" };
    const c_floats = [_][]const u8{ "float", "float16_t", "bfloat16_t" };
    const c_halfs = [_][]const u8{ "float16_t", "bfloat16_t" };
    const sortable = [_][]const u8{ "uint32", "int32", "float16", "float32", "bfloat16" };
    const argmax_types = [_][]const u8{ "bool_", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float16", "float32", "bfloat16" };

    // stock.zig: norms, softmax, logsumexp, conv1d, rope
    for (floats) |t| {
        check.fmt("rms{s}", .{t});
        check.fmt("rms_looped{s}", .{t});
        check.fmt("layer_norm{s}", .{t});
        check.fmt("layer_norm_looped{s}", .{t});
        check.fmt("block_softmax_{s}", .{t});
        check.fmt("looped_softmax_{s}", .{t});
        check.fmt("block_logsumexp_{s}", .{t});
        check.fmt("looped_logsumexp_{s}", .{t});
        check.fmt("depthwise_conv_1d_{s}", .{t});
        for ([_][]const u8{ "", "single_" }) |s| for ([_][]const u8{ "", "freqs_" }) |f| {
            check.fmt("rope_{s}{s}{s}", .{ s, f, t });
        };
    }
    for ([_][]const u8{ "float16", "bfloat16" }) |t| {
        check.fmt("block_softmax_precise_{s}", .{t});
        check.fmt("looped_softmax_precise_{s}", .{t});
    }

    // matmul.zig: dot, gemv, gemv_wide, steel_gemm_fused{,_nax}, steel_gemm_splitk{,_nax}
    for (floats) |t| {
        check.fmt("dot_product_{s}_it32_tg512_sg16", .{t});
        check.fmt("steel_gemm_splitk_accum_{s}_float32", .{t});
    }
    for ([_][]const u8{ "float16", "bfloat16" }) |t| for ([_]usize{ 16, 32 }) |kl| {
        check.fmt("gemv_wide_fc_{s}_kl{d}", .{ t, kl });
    };
    const gemv_blocks = [_][6]usize{
        .{ 1, 8, 1, 32, 4, 4 }, .{ 1, 8, 1, 32, 1, 4 }, .{ 1, 1, 8, 4, 4, 4 },  .{ 1, 1, 8, 4, 1, 4 },
        .{ 4, 1, 1, 32, 1, 4 }, .{ 4, 1, 1, 32, 4, 4 }, .{ 8, 1, 1, 32, 4, 4 },
    };
    const gemv_gather_blocks = [_][6]usize{
        .{ 4, 1, 1, 32, 1, 4 }, .{ 4, 1, 1, 32, 4, 4 }, .{ 8, 1, 1, 32, 4, 4 },
    };
    const gemv_t_blocks = [_][6]usize{
        .{ 1, 2, 8, 4, 4, 1 }, .{ 1, 2, 8, 4, 4, 4 }, .{ 1, 4, 8, 4, 4, 4 }, .{ 1, 16, 8, 4, 4, 4 }, .{ 1, 16, 4, 8, 4, 4 },
    };
    for (floats) |t| {
        for (gemv_blocks) |b| {
            check.fmt("gemv_fc_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_axpby0", .{ t, b[0], b[1], b[2], b[3], b[4], b[5] });
        }
        for (gemv_gather_blocks) |b| {
            check.fmt("gemv_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{ t, b[0], b[1], b[2], b[3], b[4], b[5] });
        }
        for (gemv_t_blocks) |b| {
            check.fmt("gemv_t_fc_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_axpby0", .{ t, b[0], b[1], b[2], b[3], b[4], b[5] });
            check.fmt("gemv_t_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{ t, b[0], b[1], b[2], b[3], b[4], b[5] });
        }
    }
    const classes = [_]device.Class{ .g, .p, .s, .c, .d };
    const edge_sizes = [_]usize{ 16, 32, 64, 512, 1024, 2048, 2049, 4096, 8192, 12288, 1 << 20 };
    const dtypes = [_]Dtype{ .float16, .bfloat16, .float32 };
    for (classes) |class| {
        const g: matmul.Gpu = .{ .class = class, .gen = 17, .nax = true, .tf32 = true };
        for (dtypes) |dt| {
            const tn = try stock.typeName(dt);
            for ([_]bool{ false, true }) |ta| for ([_]bool{ false, true }) |tb| {
                const ca: u8 = if (ta) 't' else 'n';
                const cb: u8 = if (tb) 't' else 'n';
                for (edge_sizes) |m| for (edge_sizes) |n| for (edge_sizes) |k| {
                    const ft = matmul.gemmTile(g, dt, ta, tb, 1, m, n, k);
                    check.fmt("steel_gemm_fused_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{ ca, cb, tn, tn, ft.bm, ft.bn, ft.bk, ft.wm, ft.wn });
                    const nt = matmul.fusedNaxTileFor(class, m, m, n, k).t;
                    check.fmt("steel_gemm_fused_nax_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{ ca, cb, tn, tn, nt.bm, nt.bn, nt.bk, nt.wm, nt.wn });
                    const sk = matmul.splitKNaxTileFor(class, m, n, k).t;
                    check.fmt("steel_gemm_splitk_nax_{c}{c}_{s}_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{ ca, cb, tn, sk.bm, sk.bn, sk.bk, sk.wm, sk.wn });
                };
            };
        }
    }
    for (floats) |t| for ([_][2]u8{ .{ 'n', 'n' }, .{ 'n', 't' }, .{ 't', 'n' }, .{ 't', 't' } }) |tr| {
        for ([_]usize{ 16, 32 }) |bm| for ([_]usize{ 16, 32 }) |bn| {
            check.fmt("steel_gemm_splitk_fc_{c}{c}_{s}_float32_bm{d}_bn{d}_bk16_wm2_wn2", .{ tr[0], tr[1], t, bm, bn });
        };
    };

    // quantized.zig + stock.zig quantize/dequantize
    check.has("gather_mm_offsets");
    for (c_floats) |ct| {
        check.fmt("affine_quantize_fc_{s}", .{ct});
        check.fmt("affine_dequantize_fc_{s}", .{ct});
        check.fmt("fp_dequantize_fc_{s}", .{ct});
    }
    for (c_halfs) |ct| {
        check.fmt("affine_gather_qmv_fc_{s}", .{ct});
        check.fmt("affine_gather_qmv_fast_fc_{s}", .{ct});
        check.fmt("affine_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct});
        for ([_]usize{ 32, 64 }) |bm| {
            check.fmt("affine_gather_qmm_rhs_nax_fc_nt_{s}_bm_{d}_bn_64_bk_64_wm_2_wn_2", .{ ct, bm });
        }
        check.fmt("affine_qmv_fc_{s}", .{ct});
        check.fmt("affine_qmv_fast_fc_{s}", .{ct});
        check.fmt("affine_qmv_quad_fc_{s}", .{ct});
        check.fmt("affine_qmv_wide_fc_{s}_kl_8", .{ct});
        check.fmt("affine_qmm_t_splitk_fc_{s}", .{ct});
        check.fmt("affine_qmm_t_fc_{s}", .{ct});
        for ([_]usize{ 32, 64 }) |bm| {
            check.fmt("affine_qmm_t_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm });
            check.fmt("affine_qmm_t_splitk_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm });
        }
        check.fmt("fp_gather_qmv_fc_{s}", .{ct});
        check.fmt("fp_gather_qmv_fast_fc_{s}", .{ct});
        check.fmt("fp_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct});
        for ([_]usize{ 32, 64 }) |bm| {
            check.fmt("fp_gather_qmm_rhs_nax_fc_nt_{s}_bm_{d}_bn_64_bk_64_wm_2_wn_2", .{ ct, bm });
        }
        check.fmt("fp_qmv_fc_{s}", .{ct});
        check.fmt("fp_qmv_fast_fc_{s}", .{ct});
        check.fmt("fp_qmv_quad_fc_{s}", .{ct});
        check.fmt("fp_qmv_wide_fc_{s}_kl_16", .{ct});
        check.fmt("fp_qmm_t_splitk_fc_{s}", .{ct});
        check.fmt("fp_qmm_t_fc_{s}", .{ct});
        for ([_]usize{ 32, 64 }) |bm| {
            check.fmt("fp_qmm_t_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm });
            check.fmt("fp_qmm_t_splitk_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm });
        }
    }

    // attention.zig: SIMD & NAX full attention + vector & 2-pass attention
    for (floats) |t| {
        check.fmt("steel_attention_{s}_bq32_bk32_bd64_bv64_wm4_wn1_mask{s}", .{ t, t });
        check.fmt("steel_attention_{s}_bq32_bk32_bd96_bv96_wm4_wn1_mask{s}", .{ t, t });
        check.fmt("steel_attention_{s}_bq32_bk16_bd192_bv192_wm4_wn2_mask{s}", .{ t, t });
        check.fmt("steel_attention_{s}_bq64_bk32_bd64_bv64_wm4_wn1_mask{s}", .{ t, t });
        check.fmt("steel_attention_{s}_bq64_bk32_bd96_bv96_wm4_wn1_mask{s}", .{ t, t });
        check.fmt("steel_attention_dsplit_{s}_bq64_bk32_bd192_bv192_wm4_wn2_mask{s}", .{ t, t });
        check.fmt("steel_attention_dsplit_{s}_bq64_bk32_bd256_bv256_wm4_wn2_mask{s}", .{ t, t });
    }
    for (c_floats) |ct| {
        for ([_]usize{ 64, 96, 128, 192, 256 }) |d| {
            check.fmt("sdpa_vector_{s}_{d}_{d}", .{ ct, d, d });
            check.fmt("sdpa_vector_2pass_1_{s}_{d}_{d}", .{ ct, d, d });
            check.fmt("sdpa_vector_2pass_2_{s}_{d}", .{ ct, d });
        }
        for ([_][2]usize{ .{ 8, 64 }, .{ 8, 128 }, .{ 12, 128 }, .{ 16, 128 }, .{ 16, 192 } }) |gd| {
            check.fmt("sdpa_vector_2pass_1_gqa_{d}_{s}_{d}_{d}", .{ gd[0], ct, gd[1], gd[1] });
        }
    }

    // reduce.zig: sum, max, argmax
    for ([_][]const u8{ "sum", "max" }) |op| for (floats) |t| {
        check.fmt("all_reduce_{s}{s}", .{ op, t });
        check.fmt("row_reduce_simple_{s}{s}", .{ op, t });
        check.fmt("row_reduce_small_1_reduce_{s}{s}", .{ op, t });
        check.fmt("row_reduce_looped_1_reduce_{s}{s}", .{ op, t });
        check.fmt("col_reduce_small_1_reduce_{s}{s}", .{ op, t });
        check.fmt("col_reduce_longcolumn_1_reduce_{s}{s}", .{ op, t });
        check.fmt("col_reduce_2pass_1_32_32_reduce_{s}{s}", .{ op, t });
        check.fmt("col_reduce_looped_1_32_32_reduce_{s}{s}", .{ op, t });
    };
    for (argmax_types) |t| check.fmt("argmax_{s}", .{t});

    // scan.zig
    for (sortable) |t| for ([_][]const u8{ "inclusive", "exclusive" }) |inc| {
        check.fmt("contig_scan_{s}_sum_{s}_{s}", .{ inc, t, t });
    };

    // sort.zig
    for (sortable) |t| {
        for ([_]usize{ 32, 64, 128, 256, 512 }) |bn| {
            check.fmt("c_block_sort_fc_{s}_bn{d}_tn4", .{ t, bn });
        }
        check.fmt("sort_mbsort_{s}_uint32_bn512_tn4", .{t});
        check.fmt("partition_mbsort_{s}_uint32_bn512_tn4", .{t});
        check.fmt("merge_mbsort_{s}_uint32_bn512_tn4", .{t});
    }
    check.has("searchsorted_float32_right");

    // random.zig
    check.has("rbitsc");

    // ops.zig + chains.zig (derived by construction from metallib_spec.visitOps — never a hand list)
    const spec = @import("metallib_spec.zig");
    try spec.visitOps(&check, struct {
        fn onKernel(c: *const Check, _: spec.OpsUnit, name: []const u8, _: spec.OpKernel) !void {
            c.has(name);
        }
    }.onKernel);

    // Every precompiled custom kernel (shared, EXL3, and all built archs) — by construction from metallib_catalog.
    const catalog = @import("../metallib_catalog.zig");
    try catalog.visitAll(&check, struct {
        fn onName(c: *const Check, name: []const u8) !void {
            c.has(name);
        }
    }.onName);

    try testing.expectEqualStrings("", first_buf[0..first_len]);
    try testing.expectEqual(@as(usize, 0), missing);
    // Trimmed Phases 1-6 kernels stay absent while retained DS41 mxfp8 batch_1 remains present.
    for ([_][]const u8{
        "no_such_sushi_kernel",
        "steel_gemm_fused_nn_float16_float16_bm64_bn32_bk32_wm2_wn2",
        "steel_gemm_fused_nt_float32_float32_bm64_bn64_bk16_wm1_wn2",
        "argmin_float32",
        "vjp_rmsfloat32",
        "vjp_layer_normfloat32",
        "rope_large_float32",
        "depthwise_conv_2d_float32",
        "rbits",
        "searchsorted_float32_left",
        "v_Absfloat32float32",
        "v_Floorbfloat16bfloat16",
        "gemv_wide_float16_nv2_kl16",
        "gemv_wide_gather_bfloat16_nv2_kl16",
        "gemv_wide_gather_bfloat16_nv4_kl32",
        "gemv_wide_gather_float16_nv3_kl16",
        "steel_gather_mm_nt_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2",
        "nvfp4_dequantize_float_gs_16_b_4_hgs_false",
        "affine_qmm_t_nax_float_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0",
        "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_1",
        "mxfp4_qmm_t_nax_bfloat16_t_gs_32_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_1",
        "affine_gather_qmm_t_bfloat16_t_gs_64_b_4_alN_true",
        "mxfp4_gather_qmm_t_nax_bfloat16_t_gs_32_b_4_bm64_bn64_bk64_wm2_wn2_alN_true",
        "c_block_sort_uint8_uint8_bn32_tn4",
        "c_block_sort_int16_int16_bn512_tn4",
        "nc_block_sort_float32_float32_bn32_tn4",
        "ncarg_block_sort_bfloat16_uint32_bn512_tn4",
        "strided_scan_inclusive_sum_float32_float32",
        "contig_scan_reverse_exclusive_sum_float32_float32",
        "contig_scan_inclusive_sum_uint8_uint8",
        "sushi_k_sushi_test_scale_f32__f32_f32s__f32",
        "sushi_k_sushi_test_scale__f32__f32",
        "sushi_k_sushi_test_native_probe__f32__f32",
        "sushi_k_sushi_engine_bfloat_math__f32__bf16__bf16",
        // Folded affine Cartesian templates are replaced by the 32 affine_*_fc_* functions.
        "affine_quantize_float_gs_64_b_4",
        "affine_dequantize_bfloat16_t_gs_64_b_4",
        "affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0",
        "affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_4_kl_8_batch_0",
        "affine_qmm_t_bfloat16_t_gs_64_b_4_alN_true_batch_0",
        "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true_batch_0",
        "affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_64_b_4_bm_64_bn_64_bk_64_wm_2_wn_2",
    }) |absent| try testing.expect(!have.contains(absent));
    try expectError(error.MetalCompile, dev.pipelineOf(l, "no_such_sushi_kernel"));

    // An unregistered custom kernel launched on the engine is refused by name, never source-compiled.
    const kernel_mod = @import("kernel.zig");
    const bogus = try kernel_mod.Def.create("no_such_sushi_custom_kernel", &.{"x"}, &.{"out"}, "out[thread_position_in_grid.x] = x[thread_position_in_grid.x];", "", true, false);
    const x = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4 }), .float32, &.{4});
    defer core.release(x);
    var cfg: kernel_mod.Config = .{};
    try cfg.addOutput(&.{4}, .float32);
    cfg.grid = .{ 4, 1, 1 };
    cfg.group = .{ 4, 1, 1 };
    var out: [1]*Tensor = undefined;
    try expectError(error.MetalCompile, kernel_mod.launch(bogus, &.{x}, &cfg, &out));
    try testing.expect(std.mem.indexOf(u8, metal.lastError(), "no_such_sushi_custom_kernel") != null);
}

test "stock metallib: all 57 admitted scalar rates and 21 PAIR1 rates resolve to precompiled FC_NHW functions" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});

    const catalog = @import("../metallib_catalog.zig");
    const gemm_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float16, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "eids", .dtype = .uint32, .scalar = false },
        .{ .name = "wstarts", .dtype = .uint32, .scalar = false },
        .{ .name = "wnlive", .dtype = .uint32, .scalar = false },
    };
    const rows_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "suh", .dtype = .float16, .scalar = false },
        .{ .name = "svh", .dtype = .float16, .scalar = false },
    };
    const pair_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16, .scalar = false },
        .{ .name = "suhg", .dtype = .float16, .scalar = false },
        .{ .name = "suhu", .dtype = .float16, .scalar = false },
        .{ .name = "tg", .dtype = .uint16, .scalar = false },
        .{ .name = "tu", .dtype = .uint16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
    };

    const scalar_cases = [_]struct { suf: []const u8, min_n: i32, max_n: i32 }{
        .{ .suf = "", .min_n = 16, .max_n = 128 },
        .{ .suf = "_mcg", .min_n = 16, .max_n = 128 },
        .{ .suf = "_alpha", .min_n = 16, .max_n = 128 },
        .{ .suf = "_spec1_w15_t37f72431", .min_n = 16, .max_n = 128 },
        .{ .suf = "_spec1_ta8acacfc", .min_n = 16, .max_n = 128 },
        .{ .suf = "_std1_tc5dba171", .min_n = 24, .max_n = 64 },
    };

    var res: catalog.Resolved = undefined;
    var n: i32 = 16;
    while (n <= 128) : (n += 2) {
        const gemm_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "WIN", .value = .{ .int = 32 } },
        };
        const rows_nax_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "KPH", .value = .{ .int = 1 } },
            .{ .name = "UNR", .value = .{ .int = 2 } },
            .{ .name = "NHW", .value = .{ .int = n } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "ROWS", .value = .{ .int = 8 } },
            .{ .name = "GROUPS", .value = .{ .int = 1 } },
            .{ .name = "TGRP", .value = .{ .int = 4 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "CHUNK", .value = .{ .int = 128 } },
            .{ .name = "FOLD", .value = .{ .int = 1 } },
            .{ .name = "R32", .value = .{ .int = 0 } },
            .{ .name = "SW", .value = .{ .int = 0 } },
            .{ .name = "SB1", .value = .{ .int = 512 } },
            .{ .name = "SB2", .value = .{ .int = 512 } },
            .{ .name = "SB3", .value = .{ .int = 512 } },
        };
        const rows_simd_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TGRP", .value = .{ .int = 4 } },
            .{ .name = "KPH", .value = .{ .int = 2 } },
            .{ .name = "NHW", .value = .{ .int = n } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "ROWS", .value = .{ .int = 4 } },
            .{ .name = "GROUPS", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "CHUNK", .value = .{ .int = 128 } },
            .{ .name = "FOLD", .value = .{ .int = 1 } },
            .{ .name = "SB1", .value = .{ .int = 512 } },
            .{ .name = "SB2", .value = .{ .int = 512 } },
            .{ .name = "SB3", .value = .{ .int = 512 } },
        };
        const pair_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n } },
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        };

        var nbuf: [128]u8 = undefined;
        for (scalar_cases) |sc| {
            const want = n >= sc.min_n and n <= sc.max_n;

            const g_nax = try std.fmt.bufPrint(&nbuf, "sushi_exl3_k4_gemm_nax{s}", .{sc.suf});
            try testing.expectEqual(want, catalog.resolve(g_nax, &gemm_ins, &.{.float16}, &gemm_targs, &res));
            if (want) try testing.expect(have.contains(res.fnName()));

            const g_smat = try std.fmt.bufPrint(&nbuf, "sushi_exl3_k4_gemm_simdmat{s}", .{sc.suf});
            try testing.expectEqual(want, catalog.resolve(g_smat, &gemm_ins, &.{.float16}, &gemm_targs, &res));
            if (want) try testing.expect(have.contains(res.fnName()));

            const r_nax = try std.fmt.bufPrint(&nbuf, "sushi_exl3_rows_nax{s}", .{sc.suf});
            try testing.expectEqual(want, catalog.resolve(r_nax, &rows_ins, &.{.bfloat16}, &rows_nax_targs, &res));
            if (want) try testing.expect(have.contains(res.fnName()));

            const r_simd = try std.fmt.bufPrint(&nbuf, "sushi_exl3_rows{s}", .{sc.suf});
            try testing.expectEqual(want, catalog.resolve(r_simd, &rows_ins, &.{.bfloat16}, &rows_simd_targs, &res));
            if (want) try testing.expect(have.contains(res.fnName()));

            const p_gemv = try std.fmt.bufPrint(&nbuf, "sushi_exl3_pair_gemv{s}", .{sc.suf});
            try testing.expectEqual(want, catalog.resolve(p_gemv, &pair_ins, &.{ .float32, .float32 }, &pair_targs, &res));
            if (want) try testing.expect(have.contains(res.fnName()));
        }

        // PAIR1 admits 24..64 even only.
        const p1_ok = n >= 24 and n <= 64;
        try testing.expectEqual(p1_ok, catalog.resolve("sushi_exl3_k4_gemm_nax_pair1_w15", &gemm_ins, &.{.float16}, &gemm_targs, &res));
        if (p1_ok) try testing.expect(have.contains(res.fnName()));
        try testing.expectEqual(p1_ok, catalog.resolve("sushi_exl3_pair_gemv_pair1_w15", &pair_ins, &.{ .float32, .float32 }, &pair_targs, &res));
        if (p1_ok) try testing.expect(have.contains(res.fnName()));
    }

    // Out-of-range and odd rates are refused.
    for ([_]i32{ 14, 17, 65, 130 }) |bad_n| {
        const bad_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = bad_n } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "WIN", .value = .{ .int = 32 } },
        };
        try testing.expect(!catalog.resolve("sushi_exl3_k4_gemm_nax_spec1_w15_t37f72431", &gemm_ins, &.{.float16}, &bad_targs, &res));
    }

    // Removed test-only spec1-test-per-rate (`a2f2fe40`) is never resolved.
    const removed_targs = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 32 } },
        .{ .name = "IDIM", .value = .{ .int = 512 } },
        .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "WIN", .value = .{ .int = 32 } },
    };
    try testing.expect(!catalog.resolve("sushi_exl3_k4_gemm_nax_spec1_w12_ta2f2fe40", &gemm_ins, &.{.float16}, &removed_targs, &res));

    // `_unfolded` test-seam names resolve to the same precompiled functions with FC_B12 = false.
    const unfold_targs = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "IDIM", .value = .{ .int = 512 } },
        .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "WIN", .value = .{ .int = 32 } },
    };
    for ([_][]const u8{
        "sushi_exl3_k4_gemm_nax_spec1_unfolded_w15_t37f72431",
        "sushi_exl3_k4_gemm_nax_tm_spec1_unfolded_w15_t37f72431",
        "sushi_exl3_k4_gemm_nax_ref_spec1_unfolded_w15_t37f72431",
        "sushi_exl3_k4_gemm_simdmat_spec1_unfolded_w15_t37f72431",
        "sushi_exl3_k4_gemm_nax_pair1_unfolded",
        "sushi_exl3_k4_gemm_nax_tm_pair1_unfolded",
    }) |uname| {
        try testing.expect(catalog.resolve(uname, &gemm_ins, &.{.float16}, &unfold_targs, &res));
        try testing.expect(have.contains(res.fnName()));
        var saw_b12 = false;
        for (res.flagSlice()) |fl| {
            if (fl.index == 60) {
                try testing.expect(!fl.value);
                saw_b12 = true;
            }
        }
        try testing.expect(saw_b12);
    }

    // Specialize live PSOs across one rate per structural leaf arm (scalar & PAIR1) and verify threadgroup headroom.
    const down_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32, .scalar = false },
        .{ .name = "iu", .dtype = .float32, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "svhg", .dtype = .float16, .scalar = false },
        .{ .name = "svhu", .dtype = .float16, .scalar = false },
        .{ .name = "suhd", .dtype = .float16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
    };
    const has_nax = device.current().has(.matrix_g17);
    const coop_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float16, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
    };
    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    // One rate per distinct smat_group_fc leaf arm (7 scalar + 3 PAIR1).
    for ([_]i32{ 16, 38, 58, 64, 86, 110, 126 }) |n_smat| {
        const smat_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n_smat } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "WIN", .value = .{ .int = 32 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_k4_gemm_simdmat_spec1_w15_t37f72431", &gemm_ins, &.{.float16}, &smat_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 256);
    }
    // One rate per distinct exl3_lane_fc arm + exl3_lane_word_fc shift bucket (6 scalar).
    for ([_]i32{ 16, 38, 42, 80, 110, 126 }) |n_lane| {
        const rsimd_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "TGRP", .value = .{ .int = 4 } },
            .{ .name = "KPH", .value = .{ .int = 2 } },
            .{ .name = "NHW", .value = .{ .int = n_lane } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "ROWS", .value = .{ .int = 4 } },
            .{ .name = "GROUPS", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "CHUNK", .value = .{ .int = 128 } },
            .{ .name = "FOLD", .value = .{ .int = 1 } },
            .{ .name = "SB1", .value = .{ .int = 512 } },
            .{ .name = "SB2", .value = .{ .int = 512 } },
            .{ .name = "SB3", .value = .{ .int = 512 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_rows_spec1_w15_t37f72431", &rows_ins, &.{.bfloat16}, &rsimd_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 256);

        const p_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n_lane } },
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "TOPK", .value = .{ .int = 8 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_pair_gemv_spec1_w15_t37f72431", &pair_ins, &.{ .float32, .float32 }, &p_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 256);

        const d_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n_lane } },
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_k4_down_fused_spec1_w15_t37f72431", &down_ins, &.{.float16}, &d_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 256);

        const coop_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n_lane } },
            .{ .name = "TILES", .value = .{ .int = 1 } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "NSLOTS", .value = .{ .int = 16 } },
            .{ .name = "SERIAL_REDUCTION", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_group2_spec1_w15_t37f72431", &coop_ins, &.{.float16}, &coop_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 256);
    }
    // One rate per distinct nax_wfrag_fc leaf arm (9 scalar + 5 PAIR1).
    if (has_nax) {
        for ([_]i32{ 16, 32, 60, 64, 66, 80, 96, 110, 128 }) |n_nax| {
            const nax_targs = [_]catalog.RuntimeTarg{
                .{ .name = "NHW", .value = .{ .int = n_nax } },
                .{ .name = "IDIM", .value = .{ .int = 512 } },
                .{ .name = "ODIM", .value = .{ .int = 512 } },
                .{ .name = "WIN", .value = .{ .int = 32 } },
            };
            try testing.expect(catalog.resolve("sushi_exl3_k4_gemm_nax_spec1_w15_t37f72431", &gemm_ins, &.{.float16}, &nax_targs, &res));
            try pso_batch.addResolved(testing.allocator, &res, 256);
        }
    }
    // `sushi_exl3_k4_gemm_simdmat` launches 128 threads; non-NAX GPUs (M1 Max) grant 576 on PAIR1.
    const min_smat_p1: usize = if (has_nax) 640 else 256;
    for ([_]i32{ 24, 56, 64 }) |n_p1| {
        const smat_targs = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = n_p1 } },
            .{ .name = "IDIM", .value = .{ .int = 512 } },
            .{ .name = "ODIM", .value = .{ .int = 512 } },
            .{ .name = "WIN", .value = .{ .int = 32 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_k4_gemm_simdmat_pair1", &gemm_ins, &.{.float16}, &smat_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, min_smat_p1);
    }
    if (has_nax) {
        for ([_]i32{ 24, 32, 36, 56, 64 }) |n_p1| {
            const nax_targs = [_]catalog.RuntimeTarg{
                .{ .name = "NHW", .value = .{ .int = n_p1 } },
                .{ .name = "IDIM", .value = .{ .int = 512 } },
                .{ .name = "ODIM", .value = .{ .int = 512 } },
                .{ .name = "WIN", .value = .{ .int = 32 } },
            };
            try testing.expect(catalog.resolve("sushi_exl3_k4_gemm_nax_pair1", &gemm_ins, &.{.float16}, &nax_targs, &res));
            try pso_batch.addResolved(testing.allocator, &res, 640);
        }
    }
    try pso_batch.verify(dev, l);
}

test "stock metallib: precompiled FC_NHW readers match host bit-for-bit across scalar and PAIR1 leaf arms" {
    try @import("../mlx.zig").requireGpu();
    const kernel_mod = @import("kernel.zig");
    const exl3_mod = @import("sushi_exl3");
    const format = exl3_mod.format;
    const has_nax = device.current().has(.matrix_g17);

    // 16x16 identity in f16 for GEMM (y = I * W = W bit-for-bit) and lane-ordered [16, 128] identity prefix for down_prepared.
    var eye16: [16 * 16]u16 = @splat(0);
    var eye128: [16 * 128]u16 = @splat(0);
    for (0..16) |r| {
        eye16[r * 16 + r] = 0x3C00; // 1.0h
        const half_i = r >> 3;
        const q = (r & 7) >> 1;
        const p = r & 1;
        eye128[r * 128 + q * 4 + half_i * 2 + p] = 0x3C00; // 1.0h in LANE_ORDER_SLOT
    }
    const x_eye16 = try core.fromHost(std.mem.sliceAsBytes(&eye16), .float16, &.{ 16, 16 });
    defer core.release(x_eye16);
    const x_eye128 = try core.fromHost(std.mem.sliceAsBytes(&eye128), .float16, &.{ 16, 128 });
    defer core.release(x_eye128);
    const zeros16: [16]u32 = @splat(0);
    const eids_t = try core.fromHost(std.mem.sliceAsBytes(&zeros16), .uint32, &.{16});
    defer core.release(eids_t);
    const wstarts_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{0}), .uint32, &.{1});
    defer core.release(wstarts_t);
    const wnlive_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{16}), .uint32, &.{1});
    defer core.release(wnlive_t);

    const gemm_in_names = &[_][]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const dp_in_names = &[_][]const u8{ "middle", "trellis", "slots" };
    const dense_in_names = &[_][]const u8{"trellis"};
    const rows_in_names = &[_][]const u8{ "x", "trellis", "suh", "svh" };

    const Case = struct {
        suf: []const u8,
        unfolded_suf: ?[]const u8,
        dec: format.Decode,
        rates: []const u32,
        min_n: u32,
        max_n: u32,
    };
    const cases = [_]Case{
        // Every structural leaf arm of exl3_lane_fc, exl3_lane_word_fc, smat_group_fc, and nax_wfrag_fc.
        .{ .suf = "_spec1_w15_t37f72431", .unfolded_suf = "_spec1_unfolded_w15_t37f72431", .dec = format.Decode.tabled(.spec1, .w15), .rates = &.{ 16, 32, 38, 42, 58, 60, 64, 80, 86, 96, 110, 126, 128 }, .min_n = 16, .max_n = 128 },
        // Representative w16 (unmasked 16-bit) rates across narrow, funnel, K4, and wide tiers.
        .{ .suf = "_mcg", .unfolded_suf = null, .dec = .{ .codebook = .mcg, .window = .w16 }, .rates = &.{ 16, 42, 64, 128 }, .min_n = 16, .max_n = 128 },
        // Every PAIR1 leaf-arm boundary across exl3_lane_fc (incl. simd_shuffle at n=56), smat_group_fc, and nax_wfrag_fc.
        .{ .suf = "_pair1", .unfolded_suf = "_pair1_unfolded", .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{ 24, 32, 36, 38, 42, 44, 56, 64 }, .min_n = 24, .max_n = 64 },
    };

    var prng = std.Random.DefaultPrng.init(0x5EC1_FC01);
    const rnd = prng.random();
    var trellis_buf: [8 * 128]u16 = undefined;
    var want_tiles: [8][format.TILE_VALUES]u16 = undefined;
    var name_buf: [128]u8 = undefined;

    for (cases) |cs| {
        const smat_def = try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_k4_gemm_simdmat{s}", .{cs.suf}), gemm_in_names, &.{"y"}, exl3_mod.kernels_source_f16.GEMM_SIMDMAT_SOURCE, "", true, false);
        const dp_def = try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_down_prepared{s}", .{cs.suf}), dp_in_names, &.{"y"}, exl3_mod.kernels_source_fused.DOWN_PREPARED_SOURCE, "", true, false);
        const nax_def = if (has_nax) try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_k4_gemm_nax{s}", .{cs.suf}), gemm_in_names, &.{"y"}, exl3_mod.kernels_source_f16.GEMM_NAX_SOURCE, "", true, false) else null;
        const dense_def = if (has_nax) try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_trunk_dense_nax{s}", .{cs.suf}), dense_in_names, &.{"y"}, exl3_mod.trunk_gemm.DENSE_SOURCE, "", true, false) else null;
        const nax_u_def = if (has_nax and cs.unfolded_suf != null) try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_k4_gemm_nax{s}", .{cs.unfolded_suf.?}), gemm_in_names, &.{"y"}, exl3_mod.kernels_source_f16.GEMM_NAX_SOURCE, "", true, false) else null;

        for (cs.rates) |n| {
            const rate: format.Rate = .{ .n = n };
            const n_c: c_int = @intCast(n);
            const slice = trellis_buf[0 .. 8 * n];
            for (slice) |*w| w.* = rnd.int(u16);
            for (0..8) |t_idx| format.decodeTile(slice[t_idx * n .. (t_idx + 1) * n], rate, cs.dec, &want_tiles[t_idx]);

            const tr_gemm = try core.fromHost(std.mem.sliceAsBytes(slice), .uint16, &.{ 1, 1, 8, n_c });
            defer core.release(tr_gemm);
            const tr_dp = try core.fromHost(std.mem.sliceAsBytes(slice), .uint16, &.{ 1, 8, 1, n_c });
            defer core.release(tr_dp);

            // 1. smat_group_fc (sushi_exl3_k4_gemm_simdmat): folded MMA + exl3_out matches decodeTile bit-for-bit.
            {
                var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 16, 128 }, .float16);
                try cfg.addTemplate("NHW", .{ .int = n_c });
                try cfg.addTemplate("IDIM", .{ .int = 16 });
                try cfg.addTemplate("ODIM", .{ .int = 128 });
                try cfg.addTemplate("WIN", .{ .int = 16 });
                var out: [1]*Tensor = undefined;
                try kernel_mod.launch(smat_def, &.{ x_eye16, tr_gemm, eids_t, wstarts_t, wnlive_t }, &cfg, &out);
                defer core.release(out[0]);
                const got = try readU16(out[0]);
                for (0..16) |r| {
                    for (0..8) |t_idx| {
                        for (0..16) |c| {
                            try testing.expectEqual(canonF16Zero(want_tiles[t_idx][r * 16 + c]), got[r * 128 + t_idx * 16 + c]);
                        }
                    }
                }
            }

            // 2. exl3_lane_fc + exl3_lane_word_fc (sushi_exl3_down_prepared): matches decodeTile bit-for-bit
            //    at every rate including n=64 and PAIR1 n=56 (simd_shuffle).
            {
                var cfg: kernel_mod.Config = .{ .grid = .{ 128, 16, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 16, 16 }, .float16);
                try cfg.addTemplate("NHW", .{ .int = n_c });
                try cfg.addTemplate("OTPT", .{ .int = 1 });
                try cfg.addTemplate("IDIM", .{ .int = 128 });
                try cfg.addTemplate("ODIM", .{ .int = 16 });
                try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                var out: [1]*Tensor = undefined;
                try kernel_mod.launch(dp_def, &.{ x_eye128, tr_dp, eids_t }, &cfg, &out);
                defer core.release(out[0]);
                const got = try readU16(out[0]);
                try expectMatmulU16(&want_tiles[0], got);
            }

            if (has_nax) {
                // 3. nax_wfrag_fc<true> (sushi_exl3_trunk_dense_nax): scaled dense decode matches decodeTile bit-for-bit.
                {
                    const tr_dense = try core.fromHost(std.mem.sliceAsBytes(slice[0 .. 2 * n]), .uint16, &.{ 1, 1, 2, n_c });
                    defer core.release(tr_dense);
                    var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 32, 16 }, .float16);
                    try cfg.addTemplate("NHW", .{ .int = n_c });
                    try cfg.addTemplate("IDIM", .{ .int = 16 });
                    try cfg.addTemplate("ODIM", .{ .int = 32 });
                    var out: [1]*Tensor = undefined;
                    try kernel_mod.launch(dense_def.?, &.{tr_dense}, &cfg, &out);
                    defer core.release(out[0]);
                    const got = try readU16(out[0]);
                    for (0..2) |t_idx| {
                        for (0..16) |r| {
                            for (0..16) |c| {
                                try testing.expectEqual(want_tiles[t_idx][r * 16 + c], got[(t_idx * 16 + c) * 16 + r]);
                            }
                        }
                    }
                }

                // 4. nax_wfrag_fc<false> (sushi_exl3_k4_gemm_nax): folded MMA + exl3_out matches decodeTile bit-for-bit.
                {
                    var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 16, 128 }, .float16);
                    try cfg.addTemplate("NHW", .{ .int = n_c });
                    try cfg.addTemplate("IDIM", .{ .int = 16 });
                    try cfg.addTemplate("ODIM", .{ .int = 128 });
                    try cfg.addTemplate("WIN", .{ .int = 16 });
                    var out: [1]*Tensor = undefined;
                    try kernel_mod.launch(nax_def.?, &.{ x_eye16, tr_gemm, eids_t, wstarts_t, wnlive_t }, &cfg, &out);
                    defer core.release(out[0]);
                    const got = try readU16(out[0]);
                    for (0..16) |r| {
                        for (0..8) |t_idx| {
                            for (0..16) |c| {
                                try testing.expectEqual(canonF16Zero(want_tiles[t_idx][r * 16 + c]), got[r * 128 + t_idx * 16 + c]);
                            }
                        }
                    }
                    // Also verify _unfolded (FC_B12 = false) on boundary rates matches bit-for-bit.
                    if (nax_u_def != null and (n == cs.min_n or n == 32 or n == 56 or n == 64 or n == 80 or n == 96 or n == cs.max_n)) {
                        var out_u: [1]*Tensor = undefined;
                        try kernel_mod.launch(nax_u_def.?, &.{ x_eye16, tr_gemm, eids_t, wstarts_t, wnlive_t }, &cfg, &out_u);
                        defer core.release(out_u[0]);
                        const got_u = try readU16(out_u[0]);
                        try testing.expectEqualSlices(u16, got, got_u);
                    }
                }
            }
        }

        // 5. rows_wfrag_fc (sushi_exl3_rows_nax, FOLD=1): folded vs unfolded bit-exact on boundary rates.
        if (has_nax and cs.unfolded_suf != null) {
            const rn_f = try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_rows_nax{s}", .{cs.suf}), rows_in_names, &.{"y"}, exl3_mod.project_rows.ROWS_NAX_SOURCE, "", true, false);
            const rn_u = try kernel_mod.Def.create(try std.fmt.bufPrint(&name_buf, "sushi_exl3_rows_nax{s}", .{cs.unfolded_suf.?}), rows_in_names, &.{"y"}, exl3_mod.project_rows.ROWS_NAX_SOURCE, "", true, false);
            var rx_data: [128]u16 = undefined;
            const ones128: [128]u16 = @splat(0x3C00);
            for (&rx_data, 0..) |*v, i| v.* = if ((i & 1) == 0) 0x3F80 else 0xBF00; // bf16 +1.0 / -0.5
            const rx = try core.fromHost(std.mem.sliceAsBytes(&rx_data), .bfloat16, &.{ 1, 128 });
            defer core.release(rx);
            const suh_t = try core.fromHost(std.mem.sliceAsBytes(&ones128), .float16, &.{128});
            defer core.release(suh_t);
            const svh_t = try core.fromHost(std.mem.sliceAsBytes(&ones128), .float16, &.{128});
            defer core.release(svh_t);
            var r_tr: [64 * 128]u16 = undefined;
            for ([_]u32{ 32, 56, 80, 128 }) |rn| {
                if (rn < cs.min_n or rn > cs.max_n) continue;
                const rslice = r_tr[0 .. 64 * rn];
                for (rslice) |*w| w.* = rnd.int(u16);
                const rtr_t = try core.fromHost(std.mem.sliceAsBytes(rslice), .uint16, &.{ 8, 8, @intCast(rn) });
                defer core.release(rtr_t);
                var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 1, 128 }, .bfloat16);
                try cfg.addTemplate("OutT", .{ .dtype = .bfloat16 });
                try cfg.addTemplate("KPH", .{ .int = 1 });
                try cfg.addTemplate("UNR", .{ .int = 2 });
                try cfg.addTemplate("NHW", .{ .int = @intCast(rn) });
                try cfg.addTemplate("IDIM", .{ .int = 128 });
                try cfg.addTemplate("ODIM", .{ .int = 128 });
                try cfg.addTemplate("ROWS", .{ .int = 1 });
                try cfg.addTemplate("GROUPS", .{ .int = 1 });
                try cfg.addTemplate("TGRP", .{ .int = 4 });
                try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try cfg.addTemplate("CHUNK", .{ .int = 128 });
                try cfg.addTemplate("FOLD", .{ .int = 1 });
                try cfg.addTemplate("R32", .{ .int = 0 });
                try cfg.addTemplate("SW", .{ .int = 0 });
                try cfg.addTemplate("SB1", .{ .int = 128 });
                try cfg.addTemplate("SB2", .{ .int = 128 });
                try cfg.addTemplate("SB3", .{ .int = 128 });
                var out_f: [1]*Tensor = undefined;
                var out_u: [1]*Tensor = undefined;
                try kernel_mod.launch(rn_f, &.{ rx, rtr_t, suh_t, svh_t }, &cfg, &out_f);
                defer core.release(out_f[0]);
                try kernel_mod.launch(rn_u, &.{ rx, rtr_t, suh_t, svh_t }, &cfg, &out_u);
                defer core.release(out_u[0]);
                const gf = try readU16(out_f[0]);
                const gu = try readU16(out_u[0]);
                try testing.expectEqualSlices(u16, gu, gf);
            }
        }
    }
}

test "stock metallib: shared SIMD FC specs resolve valid parameters, reject OOB, and hold PSO occupancy" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const catalog = @import("../metallib_catalog.zig");
    const has_nax = device.current().has(.matrix_g17);
    const min_threads: usize = if (has_nax) 1024 else 640;
    // Kernels whose launches ask at most 256 threads a group (QSA's split core, the FP8 block gemvs, the gathered
    // down-reduce): an M1 Max grants them 384 to 576, so a GPU without matrix units holds them to what they ask.
    const min_narrow: usize = if (has_nax) 1024 else 256;

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    const checkPso = struct {
        fn run(batch: *PsoBatch, r: *const catalog.Resolved, floor: usize) !void {
            try batch.addResolved(testing.allocator, r, floor);
        }
    }.run;

    var res: catalog.Resolved = undefined;

    // 1. sushi_hc_mix & hc_ident_mix_expand: valid R/M/HC/TG + OOB rejection.
    const hc_mix_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const hc_mix_ok = [_]catalog.RuntimeTarg{
        .{ .name = "TG", .value = .{ .int = 1024 } },
        .{ .name = "R", .value = .{ .int = 2 } },
        .{ .name = "M", .value = .{ .int = 12 } },
        .{ .name = "HC", .value = .{ .int = 4 } },
    };
    try testing.expect(catalog.resolve("sushi_hc_mix", &hc_mix_ins, &.{.float32}, &hc_mix_ok, &res));
    try checkPso(&pso_batch, &res, min_threads);
    const hc_ident_ins = [_]catalog.RuntimeInput{
        .{ .name = "h", .dtype = .float32 },
        .{ .name = "y", .dtype = .bfloat16 },
        .{ .name = "post", .dtype = .float32 },
        .{ .name = "fn", .dtype = .float32 },
        .{ .name = "scale", .dtype = .float32 },
        .{ .name = "base", .dtype = .float32 },
        .{ .name = "eps", .dtype = .float32 },
    };
    try testing.expect(catalog.resolve("hc_ident_mix_expand", &hc_ident_ins, &.{ .float32, .float32 }, &hc_mix_ok, &res));
    try checkPso(&pso_batch, &res, min_threads);
    for ([_][4]i32{ .{ 1024, 5, 12, 4 }, .{ 1024, 2, 16, 4 }, .{ 1024, 2, 12, 9 }, .{ 2048, 2, 12, 4 }, .{ 32, 4, 12, 4 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "TG", .value = .{ .int = bad[0] } },
            .{ .name = "R", .value = .{ .int = bad[1] } },
            .{ .name = "M", .value = .{ .int = bad[2] } },
            .{ .name = "HC", .value = .{ .int = bad[3] } },
        };
        try testing.expect(!catalog.resolve("sushi_hc_mix", &hc_mix_ins, &.{.float32}, &targs, &res));
        try testing.expect(!catalog.resolve("hc_ident_mix_expand", &hc_ident_ins, &.{ .float32, .float32 }, &targs, &res));
    }

    // 2. sushi_index_scores: valid QS_CAP/IH/IHD + OOB rejection.
    const idx_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "keys", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "wsc", .dtype = .float32 },
    };
    const idx_ok = [_]catalog.RuntimeTarg{
        .{ .name = "QS_CAP", .value = .{ .int = 4096 } },
        .{ .name = "IH", .value = .{ .int = 32 } },
        .{ .name = "IHD", .value = .{ .int = 128 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("sushi_index_scores", &idx_ins, &.{.float32}, &idx_ok, &res));
    try checkPso(&pso_batch, &res, min_threads);
    for ([_][3]i32{ .{ 2048, 32, 128 }, .{ 8192, 65, 128 }, .{ 8192, 32, 136 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "QS_CAP", .value = .{ .int = bad[0] } },
            .{ .name = "IH", .value = .{ .int = bad[1] } },
            .{ .name = "IHD", .value = .{ .int = bad[2] } },
            .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        };
        try testing.expect(!catalog.resolve("sushi_index_scores", &idx_ins, &.{.float32}, &targs, &res));
    }

    // 3. sushi_attn_qsa256_qsplit: valid BITS ∈ {2,3,4,6,8}, BK ∈ {16,32}, DK/DV + OOB rejection.
    const qsplit_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "scl", .dtype = .float32 },
        .{ .name = "blocks", .dtype = .int32 },
        .{ .name = "kq", .dtype = .uint32 },
        .{ .name = "ksc", .dtype = .bfloat16 },
        .{ .name = "kbi", .dtype = .bfloat16 },
        .{ .name = "vq", .dtype = .uint32 },
        .{ .name = "vsc", .dtype = .bfloat16 },
        .{ .name = "vbi", .dtype = .bfloat16 },
    };
    const qsplit_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "NSG", .value = .{ .int = 2 } },
        .{ .name = "NSGT", .value = .{ .int = 2 } },
        .{ .name = "BK", .value = .{ .int = 16 } },
        .{ .name = "RATIO", .value = .{ .int = 4 } },
        .{ .name = "BITS", .value = .{ .int = 8 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "QUANT", .value = .{ .int = 1 } },
        .{ .name = "DK", .value = .{ .int = 256 } },
        .{ .name = "DV", .value = .{ .int = 256 } },
        .{ .name = "SPARSE", .value = .{ .int = 1 } },
    };
    for ([_]i32{ 2, 3, 4, 6, 8 }) |bits| {
        var t = qsplit_ok;
        t[5] = .{ .name = "BITS", .value = .{ .int = bits } };
        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_ins, &.{ .float32, .float32 }, &t, &res));
        try checkPso(&pso_batch, &res, min_narrow);
    }
    var qsplit_bk32 = qsplit_ok;
    qsplit_bk32[3] = .{ .name = "BK", .value = .{ .int = 32 } };
    qsplit_bk32[8] = .{ .name = "DK", .value = .{ .int = 64 } };
    qsplit_bk32[9] = .{ .name = "DV", .value = .{ .int = 64 } };
    try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_ins, &.{ .float32, .float32 }, &qsplit_bk32, &res));
    try checkPso(&pso_batch, &res, min_narrow);
    {
        const checkQsplitTgMem = struct {
            fn run(d: *const metal.Device, lib: metal.Library, r: *const catalog.Resolved, max_tg: usize) !void {
                var fc_ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
                for (r.intSlice(), 0..) |ci, ii| fc_ints[ii] = .{ .index = ci.index, .value = ci.value };
                var fc_flags: [catalog.max_fc_bools]metal.Flag = undefined;
                for (r.flagSlice(), 0..) |fi, ii| fc_flags[ii] = .{ .index = fi.index, .value = fi.value };
                var fn_z_buf: [256]u8 = undefined;
                const fn_s = r.fnName();
                @memcpy(fn_z_buf[0..fn_s.len], fn_s);
                fn_z_buf[fn_s.len] = 0;
                const pso = try d.pipelineOfConstants(lib, fn_z_buf[0..fn_s.len :0], fc_flags[0..r.n_flags], fc_ints[0..r.n_ints]);
                defer pso.release();
                try testing.expect(pso.max_threads >= 256);
                try testing.expect(pso.static_tg_mem > 0 and pso.static_tg_mem <= max_tg);
            }
        }.run;

        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_ins, &.{ .float32, .float32 }, &qsplit_ok, &res));
        try checkQsplitTgMem(dev, l, &res, 8192);

        const qsplit_dense_ins = [_]catalog.RuntimeInput{
            .{ .name = "q", .dtype = .bfloat16 },
            .{ .name = "scl", .dtype = .float32 },
            .{ .name = "blocks", .dtype = .int32 },
            .{ .name = "kq", .dtype = .bfloat16 },
            .{ .name = "ksc", .dtype = .bfloat16 },
            .{ .name = "kbi", .dtype = .bfloat16 },
            .{ .name = "vq", .dtype = .bfloat16 },
            .{ .name = "vsc", .dtype = .bfloat16 },
            .{ .name = "vbi", .dtype = .bfloat16 },
        };
        var qsplit_dense_ok = qsplit_ok;
        qsplit_dense_ok[7] = .{ .name = "QUANT", .value = .{ .int = 0 } };
        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_dense_ins, &.{ .float32, .float32 }, &qsplit_dense_ok, &res));
        try checkQsplitTgMem(dev, l, &res, 8192);

        var qsplit_bk32_256 = qsplit_ok;
        qsplit_bk32_256[3] = .{ .name = "BK", .value = .{ .int = 32 } };
        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_ins, &.{ .float32, .float32 }, &qsplit_bk32_256, &res));
        try checkQsplitTgMem(dev, l, &res, 16384);

        const qsplit_slots_ins = comptime blk: {
            @setEvalBranchQuota(12000);
            var ins: [28]catalog.RuntimeInput = undefined;
            ins[0..3].* = .{
                .{ .name = "q", .dtype = .bfloat16 },
                .{ .name = "scl", .dtype = .float32 },
                .{ .name = "blocks", .dtype = .int32 },
            };
            const trip = [_][]const u8{ "kq", "ksc", "kbi", "vq", "vsc", "vbi" };
            for (0..24) |i| {
                const nm = std.fmt.comptimePrint("{s}{d}", .{ trip[i % 6], i / 6 });
                ins[3 + i] = .{ .name = nm, .dtype = if (i % 3 == 0) .uint32 else .bfloat16 };
            }
            ins[27] = .{ .name = "meta", .dtype = .int32 };
            break :blk ins;
        };
        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit_slots", &qsplit_slots_ins, &.{ .float32, .float32 }, &qsplit_ok, &res));
        try checkQsplitTgMem(dev, l, &res, 8192);

        const qsplit_bf16_slots_ins = comptime blk: {
            @setEvalBranchQuota(20000);
            var ins: [20]catalog.RuntimeInput = undefined;
            ins[0..3].* = .{
                .{ .name = "q", .dtype = .bfloat16 },
                .{ .name = "scl", .dtype = .float32 },
                .{ .name = "blocks", .dtype = .int32 },
            };
            const kv_pair = [_][]const u8{ "k", "v" };
            for (0..16) |i| {
                const nm = std.fmt.comptimePrint("{s}{d}", .{ kv_pair[i % 2], i / 2 });
                ins[3 + i] = .{ .name = nm, .dtype = .bfloat16 };
            }
            ins[19] = .{ .name = "meta", .dtype = .int32 };
            break :blk ins;
        };
        try testing.expect(catalog.resolve("sushi_attn_qsa256_qsplit_bf16_slots", &qsplit_bf16_slots_ins, &.{ .float32, .float32 }, &qsplit_dense_ok, &res));
        try checkQsplitTgMem(dev, l, &res, 8192);

        // 5b. sushi_qmv_rows (f16/bf16, BITS 3/4/8, RPT 2/4), mtp_coarse_pairs (RPT 2/4), and verify_expert_reduce PSO checks.
        for ([_]@import("metallib_spec.zig").Dtype{ .bfloat16, .float16 }) |dt| {
            const qmv_rows_ins = [_]catalog.RuntimeInput{
                .{ .name = "x", .dtype = dt },
                .{ .name = "w_q", .dtype = .uint32 },
                .{ .name = "scales", .dtype = dt },
                .{ .name = "biases", .dtype = dt },
                .{ .name = "K_size", .dtype = .int32, .scalar = true },
                .{ .name = "N_size", .dtype = .int32, .scalar = true },
            };
            for ([_]i32{ 3, 4, 8 }) |bits| {
                for ([_]i32{ 2, 4 }) |rpt| {
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BITS", .value = .{ .int = bits } },
                        .{ .name = "GS", .value = .{ .int = 64 } },
                        .{ .name = "RPT", .value = .{ .int = rpt } },
                    };
                    try testing.expect(catalog.resolve("sushi_qmv_rows", &qmv_rows_ins, &.{dt}, &targs, &res));
                    try checkPso(&pso_batch, &res, min_narrow);
                }
                for ([_]i32{ 1, 3 }) |bad_rpt| {
                    const bad_targs = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BITS", .value = .{ .int = bits } },
                        .{ .name = "GS", .value = .{ .int = 64 } },
                        .{ .name = "RPT", .value = .{ .int = bad_rpt } },
                    };
                    try testing.expect(!catalog.resolve("sushi_qmv_rows", &qmv_rows_ins, &.{dt}, &bad_targs, &res));
                }
                const omit_rpt = [_]catalog.RuntimeTarg{
                    .{ .name = "T", .value = .{ .dtype = dt } },
                    .{ .name = "BITS", .value = .{ .int = bits } },
                    .{ .name = "GS", .value = .{ .int = 64 } },
                };
                try testing.expect(!catalog.resolve("sushi_qmv_rows", &qmv_rows_ins, &.{dt}, &omit_rpt, &res));
            }
        }
        const mtp_coarse_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w", .dtype = .uint32 },
            .{ .name = "sc", .dtype = .bfloat16 },
            .{ .name = "bi", .dtype = .bfloat16 },
            .{ .name = "K_size", .dtype = .int32, .scalar = true },
            .{ .name = "N_size", .dtype = .int32, .scalar = true },
        };
        for ([_]i32{ 2, 4 }) |rpt| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "RPT", .value = .{ .int = rpt } },
            };
            try testing.expect(catalog.resolve("mtp_coarse_pairs", &mtp_coarse_ins, &.{.bfloat16}, &targs, &res));
            try checkPso(&pso_batch, &res, min_narrow);
        }
        for ([_]i32{ 1, 3 }) |bad_rpt| {
            const bad_targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "RPT", .value = .{ .int = bad_rpt } },
            };
            try testing.expect(!catalog.resolve("mtp_coarse_pairs", &mtp_coarse_ins, &.{.bfloat16}, &bad_targs, &res));
        }
        try testing.expect(!catalog.resolve("mtp_coarse_pairs", &mtp_coarse_ins, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &res));
        const ver_ins = [_]catalog.RuntimeInput{
            .{ .name = "down", .dtype = .bfloat16 },
            .{ .name = "inverse", .dtype = .uint32 },
            .{ .name = "scores", .dtype = .bfloat16 },
        };
        try testing.expect(catalog.resolve("verify_expert_reduce", &ver_ins, &.{.bfloat16}, &.{.{ .name = "T", .value = .{ .dtype = .bfloat16 } }}, &res));
        try checkPso(&pso_batch, &res, min_narrow);
    }
    for ([_][4]i32{ .{ 5, 64, 256, 256 }, .{ 8, 64, 320, 256 }, .{ 8, 64, 256, 264 }, .{ 8, 12, 256, 256 }, .{ 8, 64, 252, 256 } }) |bad| {
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "NSG", .value = .{ .int = 2 } },
            .{ .name = "NSGT", .value = .{ .int = 2 } },
            .{ .name = "BK", .value = .{ .int = 16 } },
            .{ .name = "RATIO", .value = .{ .int = 4 } },
            .{ .name = "BITS", .value = .{ .int = bad[0] } },
            .{ .name = "GS", .value = .{ .int = bad[1] } },
            .{ .name = "QUANT", .value = .{ .int = 1 } },
            .{ .name = "DK", .value = .{ .int = bad[2] } },
            .{ .name = "DV", .value = .{ .int = bad[3] } },
            .{ .name = "SPARSE", .value = .{ .int = 1 } },
        };
        try testing.expect(!catalog.resolve("sushi_attn_qsa256_qsplit", &qsplit_ins, &.{ .float32, .float32 }, &targs, &res));
    }

    // 6. sushi_fp8_block_gemv{,_staged}: valid M/NR + OOB rejection.
    const fp8_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .uint8 },
        .{ .name = "scales", .dtype = .float32 },
    };
    const fp8_ok = [_]catalog.RuntimeTarg{
        .{ .name = "M", .value = .{ .int = 4 } },
        .{ .name = "NR", .value = .{ .int = 2 } },
        .{ .name = "SGS", .value = .{ .int = 8 } },
        .{ .name = "S", .value = .{ .int = 0 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = 4096 } },
        .{ .name = "TP", .value = .{ .int = 1 } },
        .{ .name = "P0", .value = .{ .int = 4096 } },
        .{ .name = "P1", .value = .{ .int = 0 } },
        .{ .name = "P2", .value = .{ .int = 0 } },
        .{ .name = "BPR", .value = .{ .int = 32 } },
        .{ .name = "VSB", .value = .{ .int = 0 } },
    };
    try testing.expect(catalog.resolve("sushi_fp8_block_gemv", &fp8_ins, &.{.bfloat16}, &fp8_ok, &res));
    try checkPso(&pso_batch, &res, min_narrow);
    const fp8_bad_m = [_]catalog.RuntimeTarg{
        .{ .name = "M", .value = .{ .int = 9 } },
        .{ .name = "NR", .value = .{ .int = 2 } },
        .{ .name = "SGS", .value = .{ .int = 8 } },
        .{ .name = "S", .value = .{ .int = 0 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = 4096 } },
        .{ .name = "TP", .value = .{ .int = 1 } },
        .{ .name = "P0", .value = .{ .int = 4096 } },
        .{ .name = "P1", .value = .{ .int = 0 } },
        .{ .name = "P2", .value = .{ .int = 0 } },
        .{ .name = "BPR", .value = .{ .int = 32 } },
        .{ .name = "VSB", .value = .{ .int = 0 } },
    };
    try testing.expect(!catalog.resolve("sushi_fp8_block_gemv", &fp8_ins, &.{.bfloat16}, &fp8_bad_m, &res));
    var fp8_bad_p = fp8_ok;
    fp8_bad_p[7] = .{ .name = "P0", .value = .{ .int = 0 } };
    try testing.expect(!catalog.resolve("sushi_fp8_block_gemv", &fp8_ins, &.{.bfloat16}, &fp8_bad_p, &res));
    const fp8_st_ok = [_]catalog.RuntimeTarg{
        .{ .name = "M", .value = .{ .int = 16 } },
        .{ .name = "NR", .value = .{ .int = 4 } },
        .{ .name = "SGS", .value = .{ .int = 8 } },
        .{ .name = "S", .value = .{ .int = 1 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "K", .value = .{ .int = 4096 } },
        .{ .name = "TP", .value = .{ .int = 1 } },
        .{ .name = "P0", .value = .{ .int = 4096 } },
        .{ .name = "P1", .value = .{ .int = 0 } },
        .{ .name = "P2", .value = .{ .int = 0 } },
        .{ .name = "BPR", .value = .{ .int = 32 } },
        .{ .name = "VSB", .value = .{ .int = 0 } },
    };
    try testing.expect(catalog.resolve("sushi_fp8_block_gemv_staged", &fp8_ins, &.{.bfloat16}, &fp8_st_ok, &res));
    try checkPso(&pso_batch, &res, min_narrow);
    var fp8_st_bad = fp8_st_ok;
    fp8_st_bad[0] = .{ .name = "M", .value = .{ .int = 17 } };
    try testing.expect(!catalog.resolve("sushi_fp8_block_gemv_staged", &fp8_ins, &.{.bfloat16}, &fp8_st_bad, &res));

    // 7. sushi_moe_gather_qmv_downred, sushi_expert_bf16_down_reduce, mtp_serial_qmv8_rows{,_stream}: valid + OOB.
    const dr_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w_q", .dtype = .uint32 },
        .{ .name = "scales", .dtype = .bfloat16 },
        .{ .name = "biases", .dtype = .bfloat16 },
        .{ .name = "inds", .dtype = .uint32 },
        .{ .name = "scores", .dtype = .bfloat16 },
        .{ .name = "K_size", .dtype = .int32, .scalar = true },
        .{ .name = "N_size", .dtype = .int32, .scalar = true },
    };
    const dr_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 4 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "ROWS", .value = .{ .int = 4 } },
        .{ .name = "LPR", .value = .{ .int = 8 } },
        .{ .name = "KP", .value = .{ .int = 256 } },
    };
    try testing.expect(catalog.resolve("sushi_moe_gather_qmv_downred", &dr_ins, &.{.bfloat16}, &dr_ok, &res));
    try checkPso(&pso_batch, &res, min_narrow);
    var dr_bad = dr_ok;
    dr_bad[2] = .{ .name = "BITS", .value = .{ .int = 5 } };
    try testing.expect(!catalog.resolve("sushi_moe_gather_qmv_downred", &dr_ins, &.{.bfloat16}, &dr_bad, &res));
    dr_bad = dr_ok;
    dr_bad[3] = .{ .name = "TOPK", .value = .{ .int = 33 } };
    try testing.expect(!catalog.resolve("sushi_moe_gather_qmv_downred", &dr_ins, &.{.bfloat16}, &dr_bad, &res));
    dr_bad = dr_ok;
    dr_bad[6] = .{ .name = "KP", .value = .{ .int = 513 } }; // ceil(513/8)=65 > pw[64]
    try testing.expect(!catalog.resolve("sushi_moe_gather_qmv_downred", &dr_ins, &.{.bfloat16}, &dr_bad, &res));
    dr_bad = dr_ok;
    dr_bad[6] = .{ .name = "KP", .value = .{ .int = std.math.maxInt(i32) } };
    try testing.expect(!catalog.resolve("sushi_moe_gather_qmv_downred", &dr_ins, &.{.bfloat16}, &dr_bad, &res));

    const bf16_dr_ins = [_]catalog.RuntimeInput{
        .{ .name = "h", .dtype = .bfloat16 },
        .{ .name = "down", .dtype = .bfloat16 },
        .{ .name = "slots", .dtype = .int32 },
        .{ .name = "weights", .dtype = .float32 },
    };
    const bf16_dr_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "NDIM", .value = .{ .int = 2560 } },
        .{ .name = "KDIM", .value = .{ .int = 640 } },
        .{ .name = "LPR", .value = .{ .int = 8 } },
        .{ .name = "NPT", .value = .{ .int = 4 } },
        .{ .name = "SSG", .value = .{ .int = 4 } },
        .{ .name = "STAGE", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_expert_bf16_down_reduce", &bf16_dr_ins, &.{.bfloat16}, &bf16_dr_ok, &res));
    try checkPso(&pso_batch, &res, min_threads);
    var bf16_dr_npt3 = bf16_dr_ok;
    bf16_dr_npt3[5] = .{ .name = "NPT", .value = .{ .int = 3 } };
    try testing.expect(catalog.resolve("sushi_expert_bf16_down_reduce", &bf16_dr_ins, &.{.bfloat16}, &bf16_dr_npt3, &res));
    try checkPso(&pso_batch, &res, min_threads);
    var bf16_dr_bad = bf16_dr_ok;
    bf16_dr_bad[5] = .{ .name = "NPT", .value = .{ .int = 16 } };
    try testing.expect(!catalog.resolve("sushi_expert_bf16_down_reduce", &bf16_dr_ins, &.{.bfloat16}, &bf16_dr_bad, &res));
    bf16_dr_bad = bf16_dr_ok;
    bf16_dr_bad[3] = .{ .name = "KDIM", .value = .{ .int = 4104 } }; // STAGE=1 exceeds hstage[512]
    try testing.expect(!catalog.resolve("sushi_expert_bf16_down_reduce", &bf16_dr_ins, &.{.bfloat16}, &bf16_dr_bad, &res));

    const mtp_tile_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .uint32 },
        .{ .name = "sc", .dtype = .bfloat16 },
        .{ .name = "bi", .dtype = .bfloat16 },
        .{ .name = "K_size", .dtype = .int32, .scalar = true },
        .{ .name = "N_size", .dtype = .int32, .scalar = true },
    };
    const mtp_tile_bad = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "M", .value = .{ .int = 4 } },
        .{ .name = "GS", .value = .{ .int = 12 } }, // FAST=1 requires GS % 8 == 0
        .{ .name = "NV", .value = .{ .int = 4 } },
        .{ .name = "FAST", .value = .{ .int = 1 } },
        .{ .name = "RPS", .value = .{ .int = 2 } },
    };
    try testing.expect(!catalog.resolve("mtp_serial_qmv8_rows", &mtp_tile_ins, &.{.bfloat16}, &mtp_tile_bad, &res));

    const mtp_st_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .uint32 },
        .{ .name = "scales", .dtype = .bfloat16 },
        .{ .name = "biases", .dtype = .bfloat16 },
    };
    const mtp_st_ok = [_]catalog.RuntimeTarg{
        .{ .name = "M", .value = .{ .int = 7 } },
        .{ .name = "N", .value = .{ .int = 2560 } },
        .{ .name = "K", .value = .{ .int = 2560 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "O", .value = .{ .int = 2 } },
        .{ .name = "SG", .value = .{ .int = 8 } },
        .{ .name = "MT", .value = .{ .int = 4 } },
        .{ .name = "SPLIT", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("mtp_serial_qmv8_rows_stream", &mtp_st_ins, &.{.bfloat16}, &mtp_st_ok, &res));
    try checkPso(&pso_batch, &res, min_threads);
    var mtp_st_bad = mtp_st_ok;
    mtp_st_bad[6] = .{ .name = "MT", .value = .{ .int = 8 } };
    try testing.expect(!catalog.resolve("mtp_serial_qmv8_rows_stream", &mtp_st_ins, &.{.bfloat16}, &mtp_st_bad, &res));
    mtp_st_bad = mtp_st_ok;
    mtp_st_bad[5] = .{ .name = "SG", .value = .{ .int = 1 } }; // SPLIT=1 requires even SG >= 2
    try testing.expect(!catalog.resolve("mtp_serial_qmv8_rows_stream", &mtp_st_ins, &.{.bfloat16}, &mtp_st_bad, &res));
    try pso_batch.verify(dev, l);
}

test "stock metallib: fused EXL3 FC resolution, slot disjointness, PSO headroom, and GPU bit-exact decode" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});
    const catalog = @import("../metallib_catalog.zig");

    const assertDisjointFcs = struct {
        fn check(r: *const catalog.Resolved) !void {
            if (r.n_ints > 1) for (1..r.n_ints) |i| try testing.expect(r.ints[i - 1].index < r.ints[i].index);
            if (r.n_flags > 1) for (1..r.n_flags) |i| try testing.expect(r.flags[i - 1].index < r.flags[i].index);
        }
    }.check;

    const has_nax = device.current().has(.matrix_g17);
    var res: catalog.Resolved = undefined;
    var nbuf: [192]u8 = undefined;

    // 1. Resolution + disjoint FC slots + live PSO headroom across all 4 (Part A, Part B) codebook pairings,
    //    all SIMD modes (lane/one/shared_rows 2..4/smat), snax (UNR 1 & 2), and rg_fold/gated_fold (affine & trellis).
    const fz_down_ins = [_]catalog.RuntimeInput{
        .{ .name = "middle", .dtype = .float16, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
        .{ .name = "meta", .dtype = .uint32, .scalar = false },
        .{ .name = "s_x", .dtype = .float16, .scalar = false },
        .{ .name = "s_trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "s_slots", .dtype = .uint32, .scalar = false },
    };
    const fz_down_snax_ins = [_]catalog.RuntimeInput{
        .{ .name = "middle", .dtype = .float16, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
        .{ .name = "meta", .dtype = .uint32, .scalar = false },
        .{ .name = "s_x", .dtype = .float16, .scalar = false },
        .{ .name = "s_trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "s_svh", .dtype = .float16, .scalar = false },
    };
    const gated_down_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32, .scalar = false },
        .{ .name = "iu", .dtype = .float32, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "svhg", .dtype = .float16, .scalar = false },
        .{ .name = "svhu", .dtype = .float16, .scalar = false },
        .{ .name = "suhd", .dtype = .float16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
        .{ .name = "s_x", .dtype = .bfloat16, .scalar = false },
        .{ .name = "s_w", .dtype = .uint32, .scalar = false },
        .{ .name = "s_sc", .dtype = .bfloat16, .scalar = false },
        .{ .name = "s_bi", .dtype = .bfloat16, .scalar = false },
    };
    const gated_down_tr_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32, .scalar = false },
        .{ .name = "iu", .dtype = .float32, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "svhg", .dtype = .float16, .scalar = false },
        .{ .name = "svhu", .dtype = .float16, .scalar = false },
        .{ .name = "suhd", .dtype = .float16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
        .{ .name = "s_x", .dtype = .bfloat16, .scalar = false },
        .{ .name = "s_trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "s_suh", .dtype = .float16, .scalar = false },
        .{ .name = "s_svh", .dtype = .float16, .scalar = false },
        .{ .name = "s_g1", .dtype = .float32, .scalar = false },
        .{ .name = "s_g1svh", .dtype = .float16, .scalar = false },
        .{ .name = "s_sigmoid", .dtype = .bfloat16, .scalar = false },
    };
    const rg_down_tr_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32, .scalar = false },
        .{ .name = "iu", .dtype = .float32, .scalar = false },
        .{ .name = "trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "svhg", .dtype = .float16, .scalar = false },
        .{ .name = "svhu", .dtype = .float16, .scalar = false },
        .{ .name = "suhd", .dtype = .float16, .scalar = false },
        .{ .name = "slots", .dtype = .uint32, .scalar = false },
        .{ .name = "meta", .dtype = .uint32, .scalar = false },
        .{ .name = "s_x", .dtype = .bfloat16, .scalar = false },
        .{ .name = "s_trellis", .dtype = .uint16, .scalar = false },
        .{ .name = "s_suh", .dtype = .float16, .scalar = false },
        .{ .name = "s_svh", .dtype = .float16, .scalar = false },
        .{ .name = "s_g1", .dtype = .float32, .scalar = false },
        .{ .name = "s_g1svh", .dtype = .float16, .scalar = false },
        .{ .name = "s_sigmoid", .dtype = .bfloat16, .scalar = false },
    };

    const AbPair = struct { a_tag: []const u8, a_cls: []const u8, b_tag: []const u8, b_is_p1: bool, b_rates: []const i32 };
    const ab_pairs = [_]AbPair{
        // All 4 (Part A, Part B) pairings across boundary scalar (incl. previously-unserved 34) & PAIR1 rates.
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0_64x0", .b_tag = "spec1_w15", .b_is_p1 = false, .b_rates = &.{ 16, 34, 64, 80, 128 } },
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0_64x0", .b_tag = "pair1_w16", .b_is_p1 = true, .b_rates = &.{ 24, 42, 56, 64 } },
        .{ .a_tag = "pair1_w16", .a_cls = "24x0_32x0_40x0", .b_tag = "spec1_w15", .b_is_p1 = false, .b_rates = &.{ 16, 34, 64, 128 } },
        .{ .a_tag = "pair1_w16", .a_cls = "24x0_32x0_40x0", .b_tag = "pair1_w16", .b_is_p1 = true, .b_rates = &.{ 24, 42, 56, 64 } },
    };

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    for (ab_pairs) |ab| {
        const b_dig = if (ab.b_is_p1) "" else "_t37f72431";
        for (ab.b_rates) |bn| {
            // Check fz_down SIMD modes: lane, one, shared_rows(2, 3, 4)
            for ([_]struct { suf: []const u8, sr: i32 }{
                .{ .suf = "", .sr = 2 },
                .{ .suf = "_one", .sr = 2 },
                .{ .suf = "_shared_rows", .sr = 2 },
                .{ .suf = "_shared_rows", .sr = 3 },
                .{ .suf = "_shared_rows", .sr = 4 },
            }) |m| {
                const nm = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0{s}_tm", .{ ab.a_tag, ab.b_tag, bn, b_dig, ab.a_cls, m.suf });
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "OTPT", .value = .{ .int = 2 } },
                    .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                    .{ .name = "IDIM", .value = .{ .int = 2304 } },
                    .{ .name = "ODIM", .value = .{ .int = 5120 } },
                    .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                    .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
                    .{ .name = "S_ODIM", .value = .{ .int = 5120 } },
                    .{ .name = "S_NHW", .value = .{ .int = bn } },
                    .{ .name = "S_ROWS", .value = .{ .int = 6 } },
                    .{ .name = "S_SHARED_ROWS", .value = .{ .int = m.sr } },
                    .{ .name = "FZ_AX", .value = .{ .int = 160 } },
                    .{ .name = "FZ_AY", .value = .{ .int = 6 } },
                    .{ .name = "FZ_BX", .value = .{ .int = 160 } },
                    .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                    .{ .name = "FZ_NA", .value = .{ .int = 960 } },
                    .{ .name = "FZ_NB", .value = .{ .int = 320 } },
                    .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                };
                try testing.expect(catalog.resolve(nm, &fz_down_ins, &.{ .float16, .float16 }, &targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try assertDisjointFcs(&res);
                if (bn == ab.b_rates[0] or (m.suf.len == 0 and bn == ab.b_rates[ab.b_rates.len - 1])) {
                    try pso_batch.addResolved(testing.allocator, &res, 640);
                }
            }

            // Check fz_down_smat (UNR=1 & UNR=2)
            for ([_]i32{ 1, 2 }) |unr| {
                const nm = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g2_smat_tm", .{ ab.a_tag, ab.b_tag, bn, b_dig, ab.a_cls });
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "GROUP", .value = .{ .int = 2 } },
                    .{ .name = "OTPT", .value = .{ .int = 2 } },
                    .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                    .{ .name = "IDIM", .value = .{ .int = 2304 } },
                    .{ .name = "ODIM", .value = .{ .int = 5120 } },
                    .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                    .{ .name = "NSLOTS", .value = .{ .int = 96 } },
                    .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
                    .{ .name = "S_ODIM", .value = .{ .int = 5120 } },
                    .{ .name = "S_ROWS", .value = .{ .int = 16 } },
                    .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                    .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                    .{ .name = "S_KPH", .value = .{ .int = 1 } },
                    .{ .name = "S_NSPLIT", .value = .{ .int = 4 } },
                    .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                    .{ .name = "S_NHW", .value = .{ .int = bn } },
                    .{ .name = "S_UNR", .value = .{ .int = unr } },
                    .{ .name = "FZ_AX", .value = .{ .int = 160 } },
                    .{ .name = "FZ_AY", .value = .{ .int = 48 } },
                    .{ .name = "FZ_BX", .value = .{ .int = 40 } },
                    .{ .name = "FZ_BY", .value = .{ .int = 4 } },
                    .{ .name = "FZ_NA", .value = .{ .int = 7680 } },
                    .{ .name = "FZ_NB", .value = .{ .int = 160 } },
                    .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                };
                try testing.expect(catalog.resolve(nm, fz_down_snax_ins[0..6], &.{ .float16, .float32 }, &targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try assertDisjointFcs(&res);
                if (bn == ab.b_rates[0] or (unr == 2 and bn == ab.b_rates[ab.b_rates.len - 1])) {
                    try pso_batch.addResolved(testing.allocator, &res, 640);
                }
            }

            // Check fz_down_snax (UNR=1 & UNR=2) and rg_fold_down_tr + gated_fold_down_tr
            if (has_nax) {
                for ([_]i32{ 1, 2 }) |unr| {
                    const nm = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g2_snax_tm", .{ ab.a_tag, ab.b_tag, bn, b_dig, ab.a_cls });
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "GROUP", .value = .{ .int = 2 } },
                        .{ .name = "OTPT", .value = .{ .int = 2 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
                        .{ .name = "IDIM", .value = .{ .int = 2304 } },
                        .{ .name = "ODIM", .value = .{ .int = 5120 } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "NSLOTS", .value = .{ .int = 36 } },
                        .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
                        .{ .name = "S_ODIM", .value = .{ .int = 5120 } },
                        .{ .name = "S_ROWS", .value = .{ .int = 6 } },
                        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                        .{ .name = "S_KPH", .value = .{ .int = 1 } },
                        .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
                        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                        .{ .name = "S_NHW", .value = .{ .int = bn } },
                        .{ .name = "S_SB1", .value = .{ .int = 5120 } },
                        .{ .name = "S_SB2", .value = .{ .int = 5120 } },
                        .{ .name = "S_SB3", .value = .{ .int = 5120 } },
                        .{ .name = "S_UNR", .value = .{ .int = unr } },
                        .{ .name = "S_R32", .value = .{ .int = 1 } },
                        .{ .name = "S_SW", .value = .{ .int = 1 } },
                        .{ .name = "FZ_AX", .value = .{ .int = 160 } },
                        .{ .name = "FZ_AY", .value = .{ .int = 18 } },
                        .{ .name = "FZ_BX", .value = .{ .int = 40 } },
                        .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                        .{ .name = "FZ_NA", .value = .{ .int = 2880 } },
                        .{ .name = "FZ_NB", .value = .{ .int = 80 } },
                        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                    };
                    try testing.expect(catalog.resolve(nm, &fz_down_snax_ins, &.{ .float16, .float32 }, &targs, &res));
                    try testing.expect(have.contains(res.fnName()));
                    try assertDisjointFcs(&res);
                    if (bn == ab.b_rates[0] or (unr == 2 and bn == ab.b_rates[ab.b_rates.len - 1])) {
                        try pso_batch.addResolved(testing.allocator, &res, 640);
                    }
                }

                // rg_fold_down_tr (mixed A + single-rate B)
                {
                    const nm = try std.fmt.bufPrint(&nbuf, "sushi_rg_fold_down_{s}_{s}_tm_tr_{s}_n{d}_{d}{s}", .{ ab.a_tag, ab.a_cls, ab.b_tag, bn, bn, b_dig });
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "OTPT", .value = .{ .int = 2 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "IDIM", .value = .{ .int = 640 } },
                        .{ .name = "ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "S_IDIM", .value = .{ .int = 640 } },
                        .{ .name = "S_ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
                        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                        .{ .name = "S_KPH", .value = .{ .int = 1 } },
                        .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_CHUNK", .value = .{ .int = 256 } },
                        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                        .{ .name = "S_NHW", .value = .{ .int = bn } },
                        .{ .name = "S_SB1", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB2", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB3", .value = .{ .int = 2560 } },
                        .{ .name = "S_UNR", .value = .{ .int = 2 } },
                        .{ .name = "S_R32", .value = .{ .int = 1 } },
                        .{ .name = "S_SW", .value = .{ .int = 1 } },
                        .{ .name = "S_GNSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_GODIM", .value = .{ .int = 1280 } },
                        .{ .name = "S_GWIDTH", .value = .{ .int = 640 } },
                        .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                        .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                        .{ .name = "FZ_BX", .value = .{ .int = 20 } },
                        .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                        .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                        .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                    };
                    try testing.expect(catalog.resolve(nm, &rg_down_tr_ins, &.{ .float16, .float32 }, &targs, &res));
                    try testing.expect(have.contains(res.fnName()));
                    try assertDisjointFcs(&res);
                    if (bn == ab.b_rates[0]) {
                        try pso_batch.addResolved(testing.allocator, &res, 640);
                    }
                }

                // gated_fold_down_tr (single-rate A + single-rate B)
                {
                    const an: i32 = if (std.mem.startsWith(u8, ab.a_tag, "pair1")) 40 else 34;
                    const nm = try std.fmt.bufPrint(&nbuf, "sushi_gated_fold_down_{s}_tr_{s}_n{d}_{d}{s}", .{ ab.a_tag, ab.b_tag, bn, bn, b_dig });
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "OTPT", .value = .{ .int = 2 } },
                        .{ .name = "IDIM", .value = .{ .int = 640 } },
                        .{ .name = "ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "NHW", .value = .{ .int = an } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "S_IDIM", .value = .{ .int = 640 } },
                        .{ .name = "S_ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
                        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                        .{ .name = "S_KPH", .value = .{ .int = 1 } },
                        .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_CHUNK", .value = .{ .int = 256 } },
                        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                        .{ .name = "S_NHW", .value = .{ .int = bn } },
                        .{ .name = "S_SB1", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB2", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB3", .value = .{ .int = 2560 } },
                        .{ .name = "S_UNR", .value = .{ .int = 2 } },
                        .{ .name = "S_R32", .value = .{ .int = 1 } },
                        .{ .name = "S_SW", .value = .{ .int = 1 } },
                        .{ .name = "S_GNSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_GODIM", .value = .{ .int = 1280 } },
                        .{ .name = "S_GWIDTH", .value = .{ .int = 640 } },
                        .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                        .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                        .{ .name = "FZ_BX", .value = .{ .int = 20 } },
                        .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                        .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                        .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                    };
                    try testing.expect(catalog.resolve(nm, &gated_down_tr_ins, &.{ .float16, .float32 }, &targs, &res));
                    try testing.expect(have.contains(res.fnName()));
                    try assertDisjointFcs(&res);
                    if (bn == ab.b_rates[0]) {
                        try pso_batch.addResolved(testing.allocator, &res, 640);
                    }

                    const gated_down_prep_ins = [_]catalog.RuntimeInput{
                        .{ .name = "middle", .dtype = .float16 },
                        .{ .name = "trellis", .dtype = .uint16 },
                        .{ .name = "slots", .dtype = .uint32 },
                        .{ .name = "s_x", .dtype = .bfloat16 },
                        .{ .name = "s_trellis", .dtype = .uint16 },
                        .{ .name = "s_suh", .dtype = .float16 },
                        .{ .name = "s_svh", .dtype = .float16 },
                        .{ .name = "s_g1", .dtype = .float32 },
                        .{ .name = "s_g1svh", .dtype = .float16 },
                        .{ .name = "s_sigmoid", .dtype = .bfloat16 },
                    };
                    const nm_p_nax = try std.fmt.bufPrint(&nbuf, "sushi_gated_fold_down_prepared_{s}_tr_{s}_n{d}_{d}{s}", .{ ab.a_tag, ab.b_tag, bn, bn, b_dig });
                    try testing.expect(catalog.resolve(nm_p_nax, &gated_down_prep_ins, &.{ .float16, .float32 }, &targs, &res));
                    try testing.expect(have.contains(res.fnName()));
                    try assertDisjointFcs(&res);
                    if (bn == ab.b_rates[0]) {
                        try pso_batch.addResolved(testing.allocator, &res, 640);
                    }
                }
            }

            // Pure-SIMD `gated_fold_down_prepared_*_tr_simd_*` resolves on ALL Apple GPUs (`!has_nax` M1-M4 included)
            // and must specialize `fz_tg_slab` to <= 8,192 B (`4 TGs/core`), plus admit `IDIM > 4096` (`6144`).
            {
                const an_s: i32 = if (std.mem.startsWith(u8, ab.a_tag, "pair1")) 40 else 34;
                const gated_down_prep_ins = [_]catalog.RuntimeInput{
                    .{ .name = "middle", .dtype = .float16 },
                    .{ .name = "trellis", .dtype = .uint16 },
                    .{ .name = "slots", .dtype = .uint32 },
                    .{ .name = "s_x", .dtype = .bfloat16 },
                    .{ .name = "s_trellis", .dtype = .uint16 },
                    .{ .name = "s_suh", .dtype = .float16 },
                    .{ .name = "s_svh", .dtype = .float16 },
                    .{ .name = "s_g1", .dtype = .float32 },
                    .{ .name = "s_g1svh", .dtype = .float16 },
                    .{ .name = "s_sigmoid", .dtype = .bfloat16 },
                };
                for ([_]i32{ 640, 6144 }) |idim_v| {
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "OTPT", .value = .{ .int = 2 } },
                        .{ .name = "IDIM", .value = .{ .int = idim_v } },
                        .{ .name = "ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "NHW", .value = .{ .int = an_s } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "S_IDIM", .value = .{ .int = 640 } },
                        .{ .name = "S_ODIM", .value = .{ .int = 2560 } },
                        .{ .name = "S_ROWS", .value = .{ .int = 4 } },
                        .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                        .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                        .{ .name = "S_KPH", .value = .{ .int = 1 } },
                        .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_CHUNK", .value = .{ .int = 256 } },
                        .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                        .{ .name = "S_NHW", .value = .{ .int = bn } },
                        .{ .name = "S_SB1", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB2", .value = .{ .int = 2560 } },
                        .{ .name = "S_SB3", .value = .{ .int = 2560 } },
                        .{ .name = "S_UNR", .value = .{ .int = 2 } },
                        .{ .name = "S_R32", .value = .{ .int = 1 } },
                        .{ .name = "S_SW", .value = .{ .int = 1 } },
                        .{ .name = "S_GNSPLIT", .value = .{ .int = 2 } },
                        .{ .name = "S_GODIM", .value = .{ .int = 1280 } },
                        .{ .name = "S_GWIDTH", .value = .{ .int = 640 } },
                        .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                        .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                        .{ .name = "FZ_BX", .value = .{ .int = 20 } },
                        .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                        .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                        .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                    };
                    const nm_p = try std.fmt.bufPrint(&nbuf, "sushi_gated_fold_down_prepared_{s}_tr_simd_{s}_n{d}_{d}{s}", .{ ab.a_tag, ab.b_tag, bn, bn, b_dig });
                    try testing.expect(catalog.resolve(nm_p, &gated_down_prep_ins, &.{ .float16, .float32 }, &targs, &res));
                    try testing.expect(have.contains(res.fnName()));
                    try assertDisjointFcs(&res);
                    if (bn == ab.b_rates[0] and idim_v == 640) {
                        var fc_ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
                        for (res.intSlice(), 0..) |ci, ii| fc_ints[ii] = .{ .index = ci.index, .value = ci.value };
                        var fc_flags: [catalog.max_fc_bools]metal.Flag = undefined;
                        for (res.flagSlice(), 0..) |fi, ii| fc_flags[ii] = .{ .index = fi.index, .value = fi.value };
                        var fn_z_buf: [256]u8 = undefined;
                        const fn_s = res.fnName();
                        @memcpy(fn_z_buf[0..fn_s.len], fn_s);
                        fn_z_buf[fn_s.len] = 0;
                        const fn_z: [:0]const u8 = fn_z_buf[0..fn_s.len :0];
                        const pso = try dev.pipelineOfConstants(l, fn_z, fc_flags[0..res.n_flags], fc_ints[0..res.n_ints]);
                        defer pso.release();
                        try testing.expect(pso.max_threads >= 640);
                        try testing.expect(pso.static_tg_mem <= 8192);
                    }
                }
            }
        }
    }

    // Check gated_fold affine across previously-unserved scalar rate (n=34) and all 21 PAIR1 rates (24..64)
    {
        var p1_n: i32 = 24;
        while (p1_n <= 64) : (p1_n += 2) {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "OTPT", .value = .{ .int = 2 } },
                .{ .name = "IDIM", .value = .{ .int = 640 } },
                .{ .name = "ODIM", .value = .{ .int = 2560 } },
                .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                .{ .name = "NHW", .value = .{ .int = p1_n } },
                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                .{ .name = "S_K", .value = .{ .int = 640 } },
                .{ .name = "S_N", .value = .{ .int = 2560 } },
                .{ .name = "S_GS", .value = .{ .int = 64 } },
                .{ .name = "S_FAST", .value = .{ .int = 1 } },
                .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                .{ .name = "FZ_BX", .value = .{ .int = 160 } },
                .{ .name = "FZ_BY", .value = .{ .int = 1 } },
                .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                .{ .name = "FZ_NB", .value = .{ .int = 160 } },
                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("sushi_gated_fold_down_pair1_w16", &gated_down_ins, &.{ .float16, .bfloat16 }, &targs, &res));
            try testing.expect(have.contains(res.fnName()));
            try assertDisjointFcs(&res);
            if (p1_n == 24 or p1_n == 42 or p1_n == 56 or p1_n == 64) {
                try pso_batch.addResolved(testing.allocator, &res, 640);
            }
            const gated_aff_prep_ins = [_]catalog.RuntimeInput{
                .{ .name = "middle", .dtype = .float16 },
                .{ .name = "trellis", .dtype = .uint16 },
                .{ .name = "slots", .dtype = .uint32 },
                .{ .name = "s_x", .dtype = .bfloat16 },
                .{ .name = "s_w", .dtype = .uint32 },
                .{ .name = "s_sc", .dtype = .bfloat16 },
                .{ .name = "s_bi", .dtype = .bfloat16 },
            };
            try testing.expect(catalog.resolve("sushi_gated_fold_down_prepared_pair1_w16", &gated_aff_prep_ins, &.{ .float16, .bfloat16 }, &targs, &res));
            try testing.expect(have.contains(res.fnName()));
            try assertDisjointFcs(&res);
            if (p1_n == 24 or p1_n == 64) {
                try pso_batch.addResolved(testing.allocator, &res, 640);
            }
        }
    }

    // Verify `fz_tg_slab` FC-tiered DCE on `sushi_gated_fold_pair_*_tr_simd_*` (`<= 8192 B` at KSPAN<=1920,
    // `<= 15872 B` at KSPAN=2048) and `sushi_gated_fold_down_*_tr_simd_*` (`<= 8192 B` at IDIM<=3840).
    {
        const pair_tr_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "suhg", .dtype = .float16 },
            .{ .name = "suhu", .dtype = .float16 },
            .{ .name = "tg", .dtype = .uint16 },
            .{ .name = "tu", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "s_x", .dtype = .bfloat16 },
            .{ .name = "s_trellis", .dtype = .uint16 },
            .{ .name = "s_suh", .dtype = .float16 },
            .{ .name = "s_svh", .dtype = .float16 },
        };
        for ([_]struct { idim: i32, nsplit: i32, max_tg: usize }{
            .{ .idim = 2048, .nsplit = 2, .max_tg = 8192 },
            .{ .idim = 2048, .nsplit = 1, .max_tg = 15872 },
        }) |tc| {
            const p_targs = [_]catalog.RuntimeTarg{
                .{ .name = "OTPT", .value = .{ .int = 2 } },
                .{ .name = "IDIM", .value = .{ .int = tc.idim } },
                .{ .name = "ODIM", .value = .{ .int = 512 } },
                .{ .name = "NSPLIT", .value = .{ .int = tc.nsplit } },
                .{ .name = "NHW", .value = .{ .int = 40 } },
                .{ .name = "TOPK", .value = .{ .int = 8 } },
                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                .{ .name = "S_IDIM", .value = .{ .int = 2048 } },
                .{ .name = "S_ODIM", .value = .{ .int = 1024 } },
                .{ .name = "S_ROWS", .value = .{ .int = 4 } },
                .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                .{ .name = "S_KPH", .value = .{ .int = 1 } },
                .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
                .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                .{ .name = "S_NHW", .value = .{ .int = 64 } },
                .{ .name = "S_SB1", .value = .{ .int = 1024 } },
                .{ .name = "S_SB2", .value = .{ .int = 1024 } },
                .{ .name = "S_SB3", .value = .{ .int = 1024 } },
                .{ .name = "S_UNR", .value = .{ .int = 2 } },
                .{ .name = "S_R32", .value = .{ .int = 1 } },
                .{ .name = "S_SW", .value = .{ .int = 1 } },
                .{ .name = "FZ_AX", .value = .{ .int = 16 } },
                .{ .name = "FZ_AY", .value = .{ .int = 8 } },
                .{ .name = "FZ_BX", .value = .{ .int = 8 } },
                .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                .{ .name = "FZ_NA", .value = .{ .int = 128 } },
                .{ .name = "FZ_NB", .value = .{ .int = 16 } },
                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
            };
            try testing.expect(catalog.resolve("sushi_gated_fold_pair_pair1_w16_tr_simd_mcg_w16_n64_64", &pair_tr_ins, &.{ .float32, .float32, .float32 }, &p_targs, &res));
            var fc_ints: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (res.intSlice(), 0..) |ci, ii| fc_ints[ii] = .{ .index = ci.index, .value = ci.value };
            var fc_flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (res.flagSlice(), 0..) |fi, ii| fc_flags[ii] = .{ .index = fi.index, .value = fi.value };
            var fn_z_buf: [256]u8 = undefined;
            const fn_s = res.fnName();
            @memcpy(fn_z_buf[0..fn_s.len], fn_s);
            fn_z_buf[fn_s.len] = 0;
            const fn_z: [:0]const u8 = fn_z_buf[0..fn_s.len :0];
            const pso = try dev.pipelineOfConstants(l, fn_z, fc_flags[0..res.n_flags], fc_ints[0..res.n_ints]);
            defer pso.release();
            try testing.expect(pso.max_threads >= 640);
            try testing.expect(pso.static_tg_mem <= tc.max_tg);
        }
    }

    // Negative guards: mismatched S_NHW, bad S_SHARED_ROWS, odd/OOB rates, out-of-table std1/spec1-w16 rates,
    // codebook/digest mismatches, and SNAX geometry / TG SRAM overflow caps.
    {
        var bad_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "IDIM", .value = .{ .int = 128 } },
            .{ .name = "ODIM", .value = .{ .int = 128 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_IDIM", .value = .{ .int = 128 } },
            .{ .name = "S_ODIM", .value = .{ .int = 128 } },
            .{ .name = "S_NHW", .value = .{ .int = 32 } },
            .{ .name = "S_ROWS", .value = .{ .int = 6 } },
            .{ .name = "S_SHARED_ROWS", .value = .{ .int = 2 } },
            .{ .name = "FZ_AX", .value = .{ .int = 1 } },
            .{ .name = "FZ_AY", .value = .{ .int = 1 } },
            .{ .name = "FZ_BX", .value = .{ .int = 1 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 1 } },
            .{ .name = "FZ_NB", .value = .{ .int = 1 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        // S_NHW=32 mismatches name _n64
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_spair1_w16_n64_32x0_g0_shared_rows", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        // Bad S_SHARED_ROWS=5
        bad_targs[7].value = .{ .int = 64 };
        bad_targs[9].value = .{ .int = 5 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_spair1_w16_n64_32x0_g0_shared_rows", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        // Out-of-range PAIR1 rate n=66
        bad_targs[7].value = .{ .int = 66 };
        bad_targs[9].value = .{ .int = 2 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_spair1_w16_n66_32x0_g0_shared_rows", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        // Odd scalar rate n=33 and out-of-range scalar rates n=14, n=130
        bad_targs[7].value = .{ .int = 33 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n33_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 14 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n14_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 130 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n130_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        // std1 (`c5dba171`) only covers 24..64; spec1-w16 (`a8acacfc`) covers 16..128 (old `753ffa03` rejected)
        bad_targs[7].value = .{ .int = 16 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sstd1_w15_n16_tc5dba171_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n16_ta8acacfc_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n16_t753ffa03_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 66 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sstd1_w15_n66_tc5dba171_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n66_ta8acacfc_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 14 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n14_ta8acacfc_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 130 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n130_ta8acacfc_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        bad_targs[7].value = .{ .int = 32 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_std1_w15_tc5dba171_smcg_w16_n32_16x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_std1_w15_tc5dba171_smcg_w16_n32_80x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(catalog.resolve("sushi_exl3_fz_down_spec1_w16_ta8acacfc_smcg_w16_n32_16x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(catalog.resolve("sushi_exl3_fz_down_spec1_w16_ta8acacfc_smcg_w16_n32_80x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_spec1_w16_t753ffa03_smcg_w16_n32_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        // Codebook/digest mismatches (spec1 + std1 digest, std1 + spec1 digest, spec1 + pair1 digest)
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_spec1_w15_tc5dba171_smcg_w16_n32_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_std1_w15_t37f72431_smcg_w16_n32_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w16_n32_tc089b4eb_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_sspec1_w15_n32_tc5dba171_32x0_g0", &fz_down_ins, &.{ .float16, .float16 }, &bad_targs, &res));

        // SNAX geometry guards: S_ROWS=17, S_UNR=3, S_GROUPS=2 on fz_down_snax, and PREP_F TG overflow on fz_pair_snax / rg_fold_down_tr
        var bad_snax = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "IDIM", .value = .{ .int = 128 } },
            .{ .name = "ODIM", .value = .{ .int = 128 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_IDIM", .value = .{ .int = 128 } },
            .{ .name = "S_ODIM", .value = .{ .int = 128 } },
            .{ .name = "S_ROWS", .value = .{ .int = 17 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
            .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "S_CHUNK", .value = .{ .int = 128 } },
            .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 32 } },
            .{ .name = "S_SB1", .value = .{ .int = 128 } },
            .{ .name = "S_SB2", .value = .{ .int = 128 } },
            .{ .name = "S_SB3", .value = .{ .int = 128 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },
            .{ .name = "S_R32", .value = .{ .int = 1 } },
            .{ .name = "S_SW", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 1 } },
            .{ .name = "FZ_AY", .value = .{ .int = 1 } },
            .{ .name = "FZ_BX", .value = .{ .int = 1 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 1 } },
            .{ .name = "FZ_NB", .value = .{ .int = 1 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        // S_ROWS=17 > ROW_CAP(16)
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n32_32x0_g0_snax", &fz_down_snax_ins, &.{ .float16, .float32 }, &bad_snax, &res));
        // S_UNR=3 > 2
        bad_snax[7].value = .{ .int = 16 };
        bad_snax[18].value = .{ .int = 3 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n32_32x0_g0_snax", &fz_down_snax_ins, &.{ .float16, .float32 }, &bad_snax, &res));
        // S_GROUPS=2 on fz_down_snax (ignored in ROWS_NAX_PREPPED_SOURCE)
        bad_snax[18].value = .{ .int = 2 };
        bad_snax[8].value = .{ .int = 2 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_down_pair1_w16_smcg_w16_n32_32x0_g0_snax", &fz_down_snax_ins, &.{ .float16, .float32 }, &bad_snax, &res));
        // S_ROWS=17 > ROW_CAP(16) on fz_pair_snax (now using ROWS_NAX_PREPPED_SOURCE inputs `s_xg, s_xu, s_tg, s_tu`)
        const fz_pair_snax_ins = [_]catalog.RuntimeInput{
            .{ .name = "prep", .dtype = .float16, .scalar = false },
            .{ .name = "tg", .dtype = .uint16, .scalar = false },
            .{ .name = "tu", .dtype = .uint16, .scalar = false },
            .{ .name = "slots", .dtype = .uint32, .scalar = false },
            .{ .name = "meta", .dtype = .uint32, .scalar = false },
            .{ .name = "s_xg", .dtype = .float16, .scalar = false },
            .{ .name = "s_xu", .dtype = .float16, .scalar = false },
            .{ .name = "s_tg", .dtype = .uint16, .scalar = false },
            .{ .name = "s_tu", .dtype = .uint16, .scalar = false },
        };
        var bad_pair_snax = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "TOPK", .value = .{ .int = 1 } },
            .{ .name = "IDIM", .value = .{ .int = 128 } },
            .{ .name = "ODIM", .value = .{ .int = 128 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_IDIM", .value = .{ .int = 128 } },
            .{ .name = "S_ODIM", .value = .{ .int = 128 } },
            .{ .name = "S_ROWS", .value = .{ .int = 17 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
            .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "S_CHUNK", .value = .{ .int = 128 } },
            .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 32 } },
            .{ .name = "S_SB1", .value = .{ .int = 128 } },
            .{ .name = "S_SB2", .value = .{ .int = 128 } },
            .{ .name = "S_SB3", .value = .{ .int = 128 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },
            .{ .name = "S_R32", .value = .{ .int = 1 } },
            .{ .name = "S_SW", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 1 } },
            .{ .name = "FZ_AY", .value = .{ .int = 1 } },
            .{ .name = "FZ_BX", .value = .{ .int = 1 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 1 } },
            .{ .name = "FZ_NB", .value = .{ .int = 1 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_pair_pair1_w16_smcg_w16_n32_32x32_g0_snax", &fz_pair_snax_ins, &.{ .float32, .float32, .float32, .float32 }, &bad_pair_snax, &res));
        // Odd KT (`S_IDIM / S_NSPLIT / 16 = 9`) with `S_UNR = 2` on fz_pair_snax must be rejected.
        bad_pair_snax[6].value = .{ .int = 144 };
        bad_pair_snax[8].value = .{ .int = 6 };
        try testing.expect(!catalog.resolve("sushi_exl3_fz_pair_pair1_w16_smcg_w16_n32_32x32_g0_snax", &fz_pair_snax_ins, &.{ .float32, .float32, .float32, .float32 }, &bad_pair_snax, &res));
        // Valid fz_pair_snax with asymmetric Part A `gate != up` rates (`24x32_40x56`) resolves and meets >= 640 headroom.
        bad_pair_snax[6].value = .{ .int = 5120 };
        bad_pair_snax[7].value = .{ .int = 2304 };
        bad_pair_snax[12].value = .{ .int = 4 };
        bad_pair_snax[15].value = .{ .int = 80 };
        try testing.expect(catalog.resolve("sushi_exl3_fz_pair_pair1_w16_sspec1_w15_n80_t37f72431_24x32_40x56_g0_snax_tm", &fz_pair_snax_ins, &.{ .float32, .float32, .float32, .float32 }, &bad_pair_snax, &res));
        try testing.expect(have.contains(res.fnName()));
        try assertDisjointFcs(&res);
        if (has_nax) try pso_batch.addResolved(testing.allocator, &res, 640);
        // PREP_F TG overflow on rg_fold_down_tr (`S_ROWS * S_CHUNK = 16 * 512 > 4096`)
        const bad_rg_tr = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 640 } },
            .{ .name = "ODIM", .value = .{ .int = 2560 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_IDIM", .value = .{ .int = 640 } },
            .{ .name = "S_ODIM", .value = .{ .int = 2560 } },
            .{ .name = "S_ROWS", .value = .{ .int = 16 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
            .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "S_CHUNK", .value = .{ .int = 512 } },
            .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 32 } },
            .{ .name = "S_SB1", .value = .{ .int = 2560 } },
            .{ .name = "S_SB2", .value = .{ .int = 2560 } },
            .{ .name = "S_SB3", .value = .{ .int = 2560 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },
            .{ .name = "S_R32", .value = .{ .int = 1 } },
            .{ .name = "S_SW", .value = .{ .int = 1 } },
            .{ .name = "S_GNSPLIT", .value = .{ .int = 2 } },
            .{ .name = "S_GODIM", .value = .{ .int = 1280 } },
            .{ .name = "S_GWIDTH", .value = .{ .int = 640 } },
            .{ .name = "FZ_AX", .value = .{ .int = 80 } },
            .{ .name = "FZ_AY", .value = .{ .int = 10 } },
            .{ .name = "FZ_BX", .value = .{ .int = 20 } },
            .{ .name = "FZ_BY", .value = .{ .int = 2 } },
            .{ .name = "FZ_NA", .value = .{ .int = 800 } },
            .{ .name = "FZ_NB", .value = .{ .int = 40 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("sushi_rg_fold_down_pair1_w16_32x0_tr_mcg_w16_n32_32", &rg_down_tr_ins, &.{ .float16, .float32 }, &bad_rg_tr, &res));

        // Zero-flag `sortAndFinalize` regression: `fz_mid`, `fz_mid_snax`, and `rg_mid_clamp*` emit `n_flags == 0`.
        const fz_mid_ins = [_]catalog.RuntimeInput{
            .{ .name = "ig", .dtype = .float32, .scalar = false },
            .{ .name = "iu", .dtype = .float32, .scalar = false },
            .{ .name = "svhg", .dtype = .float16, .scalar = false },
            .{ .name = "svhu", .dtype = .float16, .scalar = false },
            .{ .name = "suhd", .dtype = .float16, .scalar = false },
            .{ .name = "slots", .dtype = .uint32, .scalar = false },
            .{ .name = "s_ig", .dtype = .float16, .scalar = false },
            .{ .name = "s_iu", .dtype = .float16, .scalar = false },
            .{ .name = "s_svhg", .dtype = .float16, .scalar = false },
            .{ .name = "s_svhu", .dtype = .float16, .scalar = false },
            .{ .name = "s_suhd", .dtype = .float16, .scalar = false },
            .{ .name = "s_slots", .dtype = .uint32, .scalar = false },
        };
        const fz_mid_targs = [_]catalog.RuntimeTarg{
            .{ .name = "IDIM", .value = .{ .int = 1536 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "S_ODIM", .value = .{ .int = 1536 } },
            .{ .name = "S_CLAMP_LIMIT", .value = .{ .int = 10 } },
            .{ .name = "FZ_AX", .value = .{ .int = 12 } },
            .{ .name = "FZ_AY", .value = .{ .int = 8 } },
            .{ .name = "FZ_BX", .value = .{ .int = 12 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 96 } },
            .{ .name = "FZ_NB", .value = .{ .int = 12 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_fz_mid_pair1_w16_sspec1_w15_n80_t37f72431_clamp10_tm", &fz_mid_ins, &.{ .float16, .float16 }, &fz_mid_targs, &res));
        try testing.expectEqual(@as(usize, 0), res.n_flags);
        try assertDisjointFcs(&res);
        var fz_mid_snax_ins = fz_mid_ins;
        fz_mid_snax_ins[6].dtype = .float32;
        fz_mid_snax_ins[7].dtype = .float32;
        const fz_mid_snax_targs = [_]catalog.RuntimeTarg{
            .{ .name = "IDIM", .value = .{ .int = 1536 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "S_IDIM", .value = .{ .int = 1536 } },
            .{ .name = "S_NSPLIT", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 12 } },
            .{ .name = "FZ_AY", .value = .{ .int = 24 } },
            .{ .name = "FZ_BX", .value = .{ .int = 12 } },
            .{ .name = "FZ_BY", .value = .{ .int = 3 } },
            .{ .name = "FZ_NA", .value = .{ .int = 288 } },
            .{ .name = "FZ_NB", .value = .{ .int = 36 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_fz_mid_pair1_w16_sspec1_w15_n80_t37f72431_clamp10_snax_tm", &fz_mid_snax_ins, &.{ .float16, .float16 }, &fz_mid_snax_targs, &res));
        try testing.expectEqual(@as(usize, 0), res.n_flags);
        try assertDisjointFcs(&res);
        const rg_mid_targs = [_]catalog.RuntimeTarg{
            .{ .name = "IDIM", .value = .{ .int = 1536 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_rg_mid_clamp10", fz_mid_ins[0..6], &.{.float16}, &rg_mid_targs, &res));
        try testing.expectEqual(@as(usize, 0), res.n_flags);
        try assertDisjointFcs(&res);
        try pso_batch.addResolved(testing.allocator, &res, 640);

        // Wave 1 multi-row H128 prep/finish, fz_prep_snax, and split-proj rg_pair_prepared_g2 resolution + headroom.
        const prep_h128_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "suh", .dtype = .float16 },
            .{ .name = "slots", .dtype = .uint32 },
        };
        try testing.expect(catalog.resolve("sushi_exl3_prepare_h128", &prep_h128_ins, &.{.float16}, &.{.{ .name = "IDIM", .value = .{ .int = 5120 } }}, &res));
        try pso_batch.addResolved(testing.allocator, &res, 640);
        const fin_h128_ins = [_]catalog.RuntimeInput{
            .{ .name = "inner", .dtype = .float16 },
            .{ .name = "svh", .dtype = .float16 },
            .{ .name = "slots", .dtype = .uint32 },
        };
        try testing.expect(catalog.resolve("sushi_exl3_finish_h128", &fin_h128_ins, &.{.bfloat16}, &.{ .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } }, .{ .name = "ODIM", .value = .{ .int = 5120 } } }, &res));
        try pso_batch.addResolved(testing.allocator, &res, 640);
        const fz_prep_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "suhg", .dtype = .float16 },
            .{ .name = "suhu", .dtype = .float16 },
            .{ .name = "slots", .dtype = .uint32 },
            .{ .name = "s_x", .dtype = .bfloat16 },
            .{ .name = "s_suhg", .dtype = .float16 },
            .{ .name = "s_suhu", .dtype = .float16 },
            .{ .name = "s_slots", .dtype = .uint32 },
        };
        const fz_prep_targs = [_]catalog.RuntimeTarg{
            .{ .name = "IDIM", .value = .{ .int = 5120 } },
            .{ .name = "TOPK", .value = .{ .int = 6 } },
            .{ .name = "S_IDIM", .value = .{ .int = 5120 } },
            .{ .name = "S_TOPK", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 40 } },
            .{ .name = "FZ_AY", .value = .{ .int = 18 } },
            .{ .name = "FZ_BX", .value = .{ .int = 40 } },
            .{ .name = "FZ_BY", .value = .{ .int = 3 } },
            .{ .name = "FZ_NA", .value = .{ .int = 720 } },
            .{ .name = "FZ_NB", .value = .{ .int = 120 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_fz_prep_snax", &fz_prep_ins, &.{ .float16, .float16, .float16 }, &fz_prep_targs, &res));
        try pso_batch.addResolved(testing.allocator, &res, 640);
        const rg_pp_g2_targs = [_]catalog.RuntimeTarg{
            .{ .name = "GROUP", .value = .{ .int = 2 } },
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "TOPK", .value = .{ .int = 6 } },
            .{ .name = "IDIM", .value = .{ .int = 5120 } },
            .{ .name = "ODIM", .value = .{ .int = 2304 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "NSLOTS", .value = .{ .int = 36 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_rg_pair_prepared_pair1_w16_g2_24x32_40x56_tm", fz_pair_snax_ins[0..5], &.{ .float32, .float32 }, &rg_pp_g2_targs, &res));
        try assertDisjointFcs(&res);
        try pso_batch.addResolved(testing.allocator, &res, 640);
    }
    try pso_batch.verify(dev, l);

    // 2. Live GPU bit-for-bit decode verification on converted fused Part B (SIMD lane/one/shared_rows + NAX snax)
    //    and single-rate Part A (`gated_fold_down`).
    const kernel_mod = @import("kernel.zig");
    const exl3_mod = @import("sushi_exl3");
    const format = exl3_mod.format;

    // Lane-ordered [16, 128] identity prefix: row r places 1.0h at `lane_slot(r)` in k-tile 0.
    var lane_eye128: [16 * 128]u16 = @splat(0);
    var plain_eye128: [16 * 128]u16 = @splat(0);
    for (0..16) |r| {
        const half_i = r >> 3;
        const q = (r & 7) >> 1;
        const p = r & 1;
        lane_eye128[r * 128 + q * 4 + half_i * 2 + p] = 0x3C00; // 1.0h
        plain_eye128[r * 128 + r] = 0x3C00; // 1.0h
    }
    const x_lane16 = try core.fromHost(std.mem.sliceAsBytes(&lane_eye128), .float16, &.{ 16, 128 });
    defer core.release(x_lane16);
    const x_lane6 = try core.fromHost(std.mem.sliceAsBytes(lane_eye128[0 .. 6 * 128]), .float16, &.{ 6, 128 });
    defer core.release(x_lane6);
    const x_lane1 = try core.fromHost(std.mem.sliceAsBytes(lane_eye128[0..128]), .float16, &.{ 1, 128 });
    defer core.release(x_lane1);
    const x_plain16 = try core.fromHost(std.mem.sliceAsBytes(&plain_eye128), .float16, &.{ 16, 128 });
    defer core.release(x_plain16);

    const zeros16_u32: [16]u32 = @splat(0);
    const slots16_t = try core.fromHost(std.mem.sliceAsBytes(&zeros16_u32), .uint32, &.{16});
    defer core.release(slots16_t);
    const meta_dummy_t = try core.fromHost(std.mem.sliceAsBytes(&zeros16_u32), .uint32, &.{16});
    defer core.release(meta_dummy_t);
    const ones128_f16: [128]u16 = @splat(0x3C00);
    const svh128_t = try core.fromHost(std.mem.sliceAsBytes(&ones128_f16), .float16, &.{128});
    defer core.release(svh128_t);

    const readF32 = struct {
        fn f(t: *const Tensor) ![]const f32 {
            const b = try core.hostRead(t);
            return std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(b)));
        }
    }.f;

    var prng = std.Random.DefaultPrng.init(0xF2_E413_01);
    const rnd = prng.random();
    var tr_buf: [64 * 128]u16 = undefined;
    var want_tiles: [8][format.TILE_VALUES]u16 = undefined;
    const fz_in_names = &[_][]const u8{ "middle", "trellis", "slots", "meta", "s_x", "s_trellis", "s_slots" };
    const fz_snax_in_names = &[_][]const u8{ "middle", "trellis", "slots", "meta", "s_x", "s_trellis", "s_svh" };

    const FzCase = struct { a_tag: []const u8, a_cls: []const u8, b_tag: []const u8, b_dig: []const u8, dec: format.Decode, rates: []const u32, full_modes: bool = false };
    const fz_cases = [_]FzCase{
        // All 4 (Part A, Part B) pairings (`ap1_bsc`, `asc_bp1`, `asc_bsc`, `ap1_bp1`) and all 6 Part B codebooks.
        // One representative rate per pairing exercises all 4 FC_I34 SIMD modes + S_UNR={1,2}; remaining rates/codebooks verify _lane + _snax(UNR=2).
        .{ .a_tag = "pair1_w16", .a_cls = "32x0", .b_tag = "spec1_w15", .b_dig = "_t37f72431", .dec = format.Decode.tabled(.spec1, .w15), .rates = &.{ 16, 64, 128 }, .full_modes = true },
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0", .b_tag = "pair1_w16", .b_dig = "", .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{ 56, 24, 42, 64 }, .full_modes = true },
        .{ .a_tag = "pair1_w16", .a_cls = "32x0", .b_tag = "mcg_w16", .b_dig = "", .dec = .{ .codebook = .mcg, .window = .w16 }, .rates = &.{64} },
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0", .b_tag = "mul1_w16", .b_dig = "", .dec = .{ .codebook = .mul1, .window = .w16 }, .rates = &.{64}, .full_modes = true },
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0", .b_tag = "alpha_w16", .b_dig = "", .dec = .{ .codebook = .alpha, .window = .w16 }, .rates = &.{32} },
        .{ .a_tag = "spec1_w15_t37f72431", .a_cls = "32x0", .b_tag = "std1_w15", .b_dig = "_tc5dba171", .dec = format.Decode.tabled(.std1, .w15), .rates = &.{24} },
        .{ .a_tag = "pair1_w16", .a_cls = "32x0", .b_tag = "pair1_w16", .b_dig = "", .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{56}, .full_modes = true },
    };

    for (fz_cases) |fc| {
        for (fc.rates, 0..) |n, ri| {
            const run_all_modes = fc.full_modes and ri == 0;
            const rate: format.Rate = .{ .n = n };
            const n_c: c_int = @intCast(n);
            const slice_8 = tr_buf[0 .. 8 * n];
            for (slice_8) |*w| w.* = rnd.int(u16);
            for (0..8) |ti| format.decodeTile(slice_8[ti * n .. (ti + 1) * n], rate, fc.dec, &want_tiles[ti]);

            // Layout [1, IT=8, OT=1, n] for lane / shared_rows (k=0..7, tile 0 = want_tiles[0])
            const tr_1 = try core.fromHost(std.mem.sliceAsBytes(slice_8), .uint16, &.{ 1, 8, 1, n_c });
            defer core.release(tr_1);
            // Layout [1, IT=8, OT=2, n] for _one (k=0 has tile 0 = want_tiles[0] and tile 1 = want_tiles[1])
            const slice_16 = tr_buf[0 .. 16 * n];
            for (slice_16[8 * n ..]) |*w| w.* = 0;
            const tr_2 = try core.fromHost(std.mem.sliceAsBytes(slice_16), .uint16, &.{ 1, 8, 2, n_c });
            defer core.release(tr_2);

            // (a) Part B `_lane` (FC_I34 = 0)
            {
                const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0", .{ fc.a_tag, fc.b_tag, n, fc.b_dig, fc.a_cls });
                const def = try kernel_mod.Def.create(kn, fz_in_names, &.{ "y", "s_y" }, "", "", true, false);
                var cfg: kernel_mod.Config = .{ .grid = .{ 16 * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 1, 16 }, .float16);
                try cfg.addOutput(&.{ 16, 16 }, .float16);
                try cfg.addTemplate("OTPT", .{ .int = 1 });
                try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try cfg.addTemplate("IDIM", .{ .int = 128 });
                try cfg.addTemplate("ODIM", .{ .int = 16 });
                try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                try cfg.addTemplate("S_ODIM", .{ .int = 16 });
                try cfg.addTemplate("S_NHW", .{ .int = n_c });
                try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                try cfg.addTemplate("S_SHARED_ROWS", .{ .int = 2 });
                try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                try cfg.addTemplate("FZ_AY", .{ .int = 1 });
                try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                try cfg.addTemplate("FZ_BY", .{ .int = 16 });
                try cfg.addTemplate("FZ_NA", .{ .int = 0 });
                try cfg.addTemplate("FZ_NB", .{ .int = 16 });
                try cfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
                var outs: [2]*Tensor = undefined;
                try kernel_mod.launch(def, &.{ x_lane16, tr_1, slots16_t, meta_dummy_t, x_lane16, tr_1, slots16_t }, &cfg, &outs);
                defer core.release(outs[0]);
                defer core.release(outs[1]);
                const got = try readU16(outs[1]);
                try expectMatmulU16(&want_tiles[0], got);
            }

            // (b) Part B `_one` (FC_I34 = 1): 1 row × 2 output tiles (32 cols)
            if (run_all_modes) {
                const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0_one", .{ fc.a_tag, fc.b_tag, n, fc.b_dig, fc.a_cls });
                const def = try kernel_mod.Def.create(kn, fz_in_names, &.{ "y", "s_y" }, "", "", true, false);
                var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 1, 16 }, .float16);
                try cfg.addOutput(&.{ 1, 32 }, .float16);
                try cfg.addTemplate("OTPT", .{ .int = 1 });
                try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try cfg.addTemplate("IDIM", .{ .int = 128 });
                try cfg.addTemplate("ODIM", .{ .int = 16 });
                try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                try cfg.addTemplate("S_ODIM", .{ .int = 32 });
                try cfg.addTemplate("S_NHW", .{ .int = n_c });
                try cfg.addTemplate("S_ROWS", .{ .int = 1 });
                try cfg.addTemplate("S_SHARED_ROWS", .{ .int = 2 });
                try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                try cfg.addTemplate("FZ_AY", .{ .int = 1 });
                try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                try cfg.addTemplate("FZ_BY", .{ .int = 1 });
                try cfg.addTemplate("FZ_NA", .{ .int = 0 });
                try cfg.addTemplate("FZ_NB", .{ .int = 1 });
                try cfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
                var outs: [2]*Tensor = undefined;
                try kernel_mod.launch(def, &.{ x_lane1, tr_2, slots16_t, meta_dummy_t, x_lane1, tr_2, slots16_t }, &cfg, &outs);
                defer core.release(outs[0]);
                defer core.release(outs[1]);
                const got = try readU16(outs[1]);
                try expectMatmulU16(want_tiles[0][0..16], got[0..16]);
                try expectMatmulU16(want_tiles[1][0..16], got[16..32]);
            }

            // (c) Part B `_shared_rows` for S_SHARED_ROWS=2, 3, and 4
            if (run_all_modes) for ([_]struct { sr: i32, by: i32 }{ .{ .sr = 2, .by = 3 }, .{ .sr = 3, .by = 2 }, .{ .sr = 4, .by = 2 } }) |sr| {
                const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0_shared_rows", .{ fc.a_tag, fc.b_tag, n, fc.b_dig, fc.a_cls });
                const def = try kernel_mod.Def.create(kn, fz_in_names, &.{ "y", "s_y" }, "", "", true, false);
                var cfg: kernel_mod.Config = .{ .grid = .{ sr.by * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ 1, 16 }, .float16);
                try cfg.addOutput(&.{ 6, 16 }, .float16);
                try cfg.addTemplate("OTPT", .{ .int = 1 });
                try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try cfg.addTemplate("IDIM", .{ .int = 128 });
                try cfg.addTemplate("ODIM", .{ .int = 16 });
                try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                try cfg.addTemplate("S_ODIM", .{ .int = 16 });
                try cfg.addTemplate("S_NHW", .{ .int = n_c });
                try cfg.addTemplate("S_ROWS", .{ .int = 6 });
                try cfg.addTemplate("S_SHARED_ROWS", .{ .int = sr.sr });
                try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                try cfg.addTemplate("FZ_AY", .{ .int = 1 });
                try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                try cfg.addTemplate("FZ_BY", .{ .int = sr.by });
                try cfg.addTemplate("FZ_NA", .{ .int = 0 });
                try cfg.addTemplate("FZ_NB", .{ .int = sr.by });
                try cfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
                var outs: [2]*Tensor = undefined;
                try kernel_mod.launch(def, &.{ x_lane6, tr_1, slots16_t, meta_dummy_t, x_lane6, tr_1, slots16_t }, &cfg, &outs);
                defer core.release(outs[0]);
                defer core.release(outs[1]);
                const got = try readU16(outs[1]);
                try expectMatmulU16(want_tiles[0][0 .. 6 * 16], got);
            };

            // (c2) Part B `_smat` (`exl3_fz_simd`, S_UNR=1 and S_UNR=2): 11×128 and 16×128 SMAT decode match host bit-for-bit
            {
                const slice_64 = tr_buf[0 .. 64 * n];
                for (slice_64[8 * n ..]) |*w| w.* = 0;
                const tr_smat = try core.fromHost(std.mem.sliceAsBytes(slice_64), .uint16, &.{ 1, 8, 8, n_c });
                defer core.release(tr_smat);
                const unrs: []const i32 = if (run_all_modes) &.{ 1, 2 } else &.{2};
                const s_rows_list: []const i32 = if (run_all_modes) &.{ 11, 16 } else &.{11};
                for (unrs) |unr| for (s_rows_list) |s_rows| {
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0_smat", .{ fc.a_tag, fc.b_tag, n, fc.b_dig, fc.a_cls });
                    const def = try kernel_mod.Def.create(kn, fz_snax_in_names[0..6], &.{ "y", "s_y" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 1, 16 }, .float16);
                    try cfg.addOutput(&.{ s_rows, 128 }, .float32);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ROWS", .{ .int = s_rows });
                    try cfg.addTemplate("S_GROUPS", .{ .int = 1 });
                    try cfg.addTemplate("S_TGRP", .{ .int = 4 });
                    try cfg.addTemplate("S_KPH", .{ .int = 1 });
                    try cfg.addTemplate("S_NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("S_FOLD", .{ .int = 0 });
                    try cfg.addTemplate("S_NHW", .{ .int = n_c });
                    try cfg.addTemplate("S_UNR", .{ .int = unr });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 0 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 1 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
                    var outs: [2]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ x_plain16, tr_1, slots16_t, meta_dummy_t, x_plain16, tr_smat }, &cfg, &outs);
                    defer core.release(outs[0]);
                    defer core.release(outs[1]);
                    const got = try readF32(outs[1]);
                    for (0..@intCast(s_rows)) |r| {
                        for (0..8) |ti| {
                            for (0..16) |c| {
                                const want_f: f32 = @floatCast(@as(f16, @bitCast(want_tiles[ti][r * 16 + c])));
                                try testing.expectEqual(want_f, got[r * 128 + ti * 16 + c]);
                            }
                        }
                    }
                };
            }

            // (d) Part B `_snax` (`exl3_fz_nax`, both S_UNR=1 and S_UNR=2): 16×128 NAX decode matches host bit-for-bit
            if (has_nax) {
                const slice_64 = tr_buf[0 .. 64 * n];
                for (slice_64[8 * n ..]) |*w| w.* = 0;
                const tr_nax = try core.fromHost(std.mem.sliceAsBytes(slice_64), .uint16, &.{ 8, 8, n_c });
                defer core.release(tr_nax);
                const unrs: []const i32 = if (run_all_modes) &.{ 1, 2 } else &.{2};
                for (unrs) |unr| {
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{s}_g0_snax", .{ fc.a_tag, fc.b_tag, n, fc.b_dig, fc.a_cls });
                    const def = try kernel_mod.Def.create(kn, fz_snax_in_names, &.{ "y", "s_y" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 1, 16 }, .float16);
                    try cfg.addOutput(&.{ 16, 128 }, .float32);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                    try cfg.addTemplate("S_GROUPS", .{ .int = 1 });
                    try cfg.addTemplate("S_TGRP", .{ .int = 4 });
                    try cfg.addTemplate("S_KPH", .{ .int = 1 });
                    try cfg.addTemplate("S_NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("S_CHUNK", .{ .int = 128 });
                    try cfg.addTemplate("S_FOLD", .{ .int = 0 });
                    try cfg.addTemplate("S_NHW", .{ .int = n_c });
                    try cfg.addTemplate("S_SB1", .{ .int = 128 });
                    try cfg.addTemplate("S_SB2", .{ .int = 128 });
                    try cfg.addTemplate("S_SB3", .{ .int = 128 });
                    try cfg.addTemplate("S_UNR", .{ .int = unr });
                    try cfg.addTemplate("S_R32", .{ .int = 1 });
                    try cfg.addTemplate("S_SW", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 0 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 1 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
                    var outs: [2]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ x_plain16, tr_1, slots16_t, meta_dummy_t, x_plain16, tr_nax, svh128_t }, &cfg, &outs);
                    defer core.release(outs[0]);
                    defer core.release(outs[1]);
                    const got = try readF32(outs[1]);
                    for (0..16) |r| {
                        for (0..8) |ti| {
                            for (0..16) |c| {
                                const want_f: f32 = @floatCast(@as(f16, @bitCast(want_tiles[ti][r * 16 + c])));
                                try testing.expectEqual(want_f, got[r * 128 + ti * 16 + c]);
                            }
                        }
                    }
                }
            }
        }
    }

    // (e) Part A single-rate `FC_NHW` (`sushi_gated_fold_down`) matches standalone `sushi_exl3_k4_down_fused` bit-for-bit
    //     across both scalar (`spec1`) and `pair1` (direct `fc_pair1_*` constants).
    {
        var ig_buf: [128]f32 = undefined;
        var iu_buf: [128]f32 = undefined;
        for (&ig_buf, &iu_buf) |*g, *u| {
            g.* = (rnd.float(f32) - 0.5) * 2.0;
            u.* = (rnd.float(f32) - 0.5) * 2.0;
        }
        const ig_t = try core.fromHost(std.mem.sliceAsBytes(&ig_buf), .float32, &.{ 1, 128 });
        defer core.release(ig_t);
        const iu_t = try core.fromHost(std.mem.sliceAsBytes(&iu_buf), .float32, &.{ 1, 128 });
        defer core.release(iu_t);
        const slot1_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{0}), .uint32, &.{1});
        defer core.release(slot1_t);
        const bf_dummy: [16]u16 = @splat(0);
        const bf_t = try core.fromHost(std.mem.sliceAsBytes(&bf_dummy), .bfloat16, &.{16});
        defer core.release(bf_t);
        const gf_in_names = &[_][]const u8{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots", "s_x", "s_w", "s_sc", "s_bi" };
        const df_in_names = &[_][]const u8{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots" };

        const GfCase = struct { df_suf: []const u8, gf_tag: []const u8, rates: []const u32 };
        for ([_]GfCase{
            .{ .df_suf = "_spec1_w15_t37f72431", .gf_tag = "spec1_w15_t37f72431", .rates = &.{ 16, 64, 128 } },
            .{ .df_suf = "_pair1", .gf_tag = "pair1_w16", .rates = &.{ 24, 56, 64 } },
        }) |gc| {
            const df_def = try kernel_mod.Def.create(try std.fmt.bufPrint(&nbuf, "sushi_exl3_k4_down_fused{s}", .{gc.df_suf}), df_in_names, &.{"y"}, "", "", true, false);
            var nbuf2: [128]u8 = undefined;
            const gf_def = try kernel_mod.Def.create(try std.fmt.bufPrint(&nbuf2, "sushi_gated_fold_down_{s}", .{gc.gf_tag}), gf_in_names, &.{ "y", "s_y" }, "", "", true, false);
            for (gc.rates) |n| {
                const n_c: c_int = @intCast(n);
                const slice = tr_buf[0 .. 8 * n];
                for (slice) |*w| w.* = rnd.int(u16);
                const tr_t = try core.fromHost(std.mem.sliceAsBytes(slice), .uint16, &.{ 1, 8, 1, n_c });
                defer core.release(tr_t);

                var df_cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try df_cfg.addOutput(&.{ 1, 16 }, .float16);
                try df_cfg.addTemplate("OTPT", .{ .int = 1 });
                try df_cfg.addTemplate("IDIM", .{ .int = 128 });
                try df_cfg.addTemplate("ODIM", .{ .int = 16 });
                try df_cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try df_cfg.addTemplate("NHW", .{ .int = n_c });
                try df_cfg.addTemplate("FUNNEL", .{ .int = 1 });
                var df_out: [1]*Tensor = undefined;
                try kernel_mod.launch(df_def, &.{ ig_t, iu_t, tr_t, svh128_t, svh128_t, svh128_t, slot1_t }, &df_cfg, &df_out);
                defer core.release(df_out[0]);

                var gf_cfg: kernel_mod.Config = .{ .grid = .{ 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                try gf_cfg.addOutput(&.{ 1, 16 }, .float16);
                try gf_cfg.addOutput(&.{ 1, 16 }, .bfloat16);
                try gf_cfg.addTemplate("OTPT", .{ .int = 1 });
                try gf_cfg.addTemplate("IDIM", .{ .int = 128 });
                try gf_cfg.addTemplate("ODIM", .{ .int = 16 });
                try gf_cfg.addTemplate("NSPLIT", .{ .int = 1 });
                try gf_cfg.addTemplate("NHW", .{ .int = n_c });
                try gf_cfg.addTemplate("FUNNEL", .{ .int = 1 });
                try gf_cfg.addTemplate("S_K", .{ .int = 128 });
                try gf_cfg.addTemplate("S_N", .{ .int = 16 });
                try gf_cfg.addTemplate("S_GS", .{ .int = 64 });
                try gf_cfg.addTemplate("S_FAST", .{ .int = 0 });
                try gf_cfg.addTemplate("FZ_AX", .{ .int = 1 });
                try gf_cfg.addTemplate("FZ_AY", .{ .int = 1 });
                try gf_cfg.addTemplate("FZ_BX", .{ .int = 1 });
                try gf_cfg.addTemplate("FZ_BY", .{ .int = 1 });
                try gf_cfg.addTemplate("FZ_NA", .{ .int = 1 });
                try gf_cfg.addTemplate("FZ_NB", .{ .int = 0 });
                try gf_cfg.addTemplate("FZ_B_FIRST", .{ .int = 0 });
                var gf_out: [2]*Tensor = undefined;
                try kernel_mod.launch(gf_def, &.{ ig_t, iu_t, tr_t, svh128_t, svh128_t, svh128_t, slot1_t, bf_t, slots16_t, bf_t, bf_t }, &gf_cfg, &gf_out);
                defer core.release(gf_out[0]);
                defer core.release(gf_out[1]);

                const want_u16 = try readU16(df_out[0]);
                const got_u16 = try readU16(gf_out[0]);
                try testing.expectEqualSlices(u16, want_u16, got_u16);
            }
        }
    }

    // (f) Simultaneous Part A + Part B (`FZ_NA > 0 && FZ_NB > 0`) live GPU bit-exact decode on BOTH
    //     cross-pairings (`ap1_bsc` and `asc_bp1`) for `fz_down` (SIMD), `fz_down_snax` (NAX), and `fz_pair` (SIMD),
    //     proving zero Part A / Part B FC or `EXL3_LANE_FIRST` / `FC_B15` cross-contamination in the same dispatch.
    {
        var prep_lane32: [32 * 128]u16 = @splat(0);
        for (0..16) |r| {
            @memcpy(prep_lane32[(2 * r) * 128 .. (2 * r + 1) * 128], lane_eye128[r * 128 .. (r + 1) * 128]);
            @memcpy(prep_lane32[(2 * r + 1) * 128 .. (2 * r + 2) * 128], lane_eye128[r * 128 .. (r + 1) * 128]);
        }
        const prep_lane32_t = try core.fromHost(std.mem.sliceAsBytes(&prep_lane32), .float16, &.{ 32, 128 });
        defer core.release(prep_lane32_t);

        const CrossCase = struct {
            a_tag: []const u8,
            a_dec: format.Decode,
            a_n_g: u32,
            a_n_u: u32,
            b_tag: []const u8,
            b_dig: []const u8,
            b_dec: format.Decode,
            b_n: u32,
        };
        const cross_cases = [_]CrossCase{
            // Part A = PAIR1 (`EXL3_LANE_FIRST=1`), Part B = scalar (`FC_B15=false`)
            .{ .a_tag = "pair1_w16", .a_dec = .{ .codebook = .pair1, .window = .w16 }, .a_n_g = 40, .a_n_u = 56, .b_tag = "spec1_w15", .b_dig = "_t37f72431", .b_dec = format.Decode.tabled(.spec1, .w15), .b_n = 34 },
            // Part A = scalar (`EXL3_LANE_FIRST=0`), Part B = PAIR1 (`FC_B15=true`)
            .{ .a_tag = "spec1_w15_t37f72431", .a_dec = format.Decode.tabled(.spec1, .w15), .a_n_g = 34, .a_n_u = 80, .b_tag = "pair1_w16", .b_dig = "", .b_dec = .{ .codebook = .pair1, .window = .w16 }, .b_n = 42 },
        };
        const fz_pair_in_names = &[_][]const u8{ "prep", "tg", "tu", "slots", "meta", "s_xg", "s_xu", "s_tg", "s_tu", "s_slots" };

        var tr_ag_buf: [8 * 128]u16 = undefined;
        var tr_au_buf: [8 * 128]u16 = undefined;
        var tr_bg_buf: [64 * 128]u16 = undefined;
        var tr_bu_buf: [8 * 128]u16 = undefined;
        var want_ag: [format.TILE_VALUES]u16 = undefined;
        var want_au: [format.TILE_VALUES]u16 = undefined;
        var want_bg: [8][format.TILE_VALUES]u16 = undefined;
        var want_bu: [format.TILE_VALUES]u16 = undefined;

        for (cross_cases) |cc| {
            const ag_slice = tr_ag_buf[0 .. 8 * cc.a_n_g];
            const au_slice = tr_au_buf[0 .. 8 * cc.a_n_u];
            const bg_slice = tr_bg_buf[0 .. 8 * cc.b_n];
            const bu_slice = tr_bu_buf[0 .. 8 * cc.b_n];
            for (ag_slice) |*w| w.* = rnd.int(u16);
            for (au_slice) |*w| w.* = rnd.int(u16);
            for (bg_slice) |*w| w.* = rnd.int(u16);
            for (bu_slice) |*w| w.* = rnd.int(u16);

            format.decodeTile(ag_slice[0..cc.a_n_g], .{ .n = cc.a_n_g }, cc.a_dec, &want_ag);
            format.decodeTile(au_slice[0..cc.a_n_u], .{ .n = cc.a_n_u }, cc.a_dec, &want_au);
            for (0..8) |ti| format.decodeTile(bg_slice[ti * cc.b_n .. (ti + 1) * cc.b_n], .{ .n = cc.b_n }, cc.b_dec, &want_bg[ti]);
            format.decodeTile(bu_slice[0..cc.b_n], .{ .n = cc.b_n }, cc.b_dec, &want_bu);

            const tr_ag = try core.fromHost(std.mem.sliceAsBytes(ag_slice), .uint16, &.{ 1, 8, 1, @as(c_int, @intCast(cc.a_n_g)) });
            defer core.release(tr_ag);
            const tr_au = try core.fromHost(std.mem.sliceAsBytes(au_slice), .uint16, &.{ 1, 8, 1, @as(c_int, @intCast(cc.a_n_u)) });
            defer core.release(tr_au);
            const tr_bg = try core.fromHost(std.mem.sliceAsBytes(bg_slice), .uint16, &.{ 1, 8, 1, @as(c_int, @intCast(cc.b_n)) });
            defer core.release(tr_bg);
            const tr_bu = try core.fromHost(std.mem.sliceAsBytes(bu_slice), .uint16, &.{ 1, 8, 1, @as(c_int, @intCast(cc.b_n)) });
            defer core.release(tr_bu);

            const meta_words = [_]u32{ cc.a_n_g, cc.a_n_u, cc.a_n_g, 0, 0, 0, 0, 0 };
            const meta_t = try core.fromHost(std.mem.sliceAsBytes(&meta_words), .uint32, &.{8});
            defer core.release(meta_t);

            for ([_]i32{ 0, 1 }) |b_first| {
                // (f.1) Simultaneous `fz_down` (SIMD): Part A [16,16] f16 + Part B [16,16] f16
                {
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{d}x0_g0", .{ cc.a_tag, cc.b_tag, cc.b_n, cc.b_dig, cc.a_n_g });
                    const def = try kernel_mod.Def.create(kn, fz_in_names, &.{ "y", "s_y" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ (16 + 16) * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 16, 16 }, .float16);
                    try cfg.addOutput(&.{ 16, 16 }, .float16);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 16 });
                    try cfg.addTemplate("S_NHW", .{ .int = @as(c_int, @intCast(cc.b_n)) });
                    try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                    try cfg.addTemplate("S_SHARED_ROWS", .{ .int = 2 });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 16 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 16 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = b_first });
                    var outs: [2]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ x_lane16, tr_ag, slots16_t, meta_t, x_lane16, tr_bg, slots16_t }, &cfg, &outs);
                    defer core.release(outs[0]);
                    defer core.release(outs[1]);
                    try expectMatmulU16(&want_ag, try readU16(outs[0]));
                    try expectMatmulU16(&want_bg[0], try readU16(outs[1]));
                }

                // (f.2) Simultaneous `fz_pair` (SIMD): Part A gate+up (split along z, different rates via FC_I46/FC_I47) + Part B gate+up
                {
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_pair_{s}_s{s}_n{d}{s}_{d}x{d}_g0", .{ cc.a_tag, cc.b_tag, cc.b_n, cc.b_dig, cc.a_n_g, cc.a_n_u });
                    const def = try kernel_mod.Def.create(kn, fz_pair_in_names, &.{ "yg", "yu", "s_yg", "s_yu" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ (32 + 32) * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 16, 16 }, .float32);
                    try cfg.addOutput(&.{ 16, 16 }, .float32);
                    try cfg.addOutput(&.{ 16, 16 }, .float16);
                    try cfg.addOutput(&.{ 16, 16 }, .float16);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("TOPK", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 16 });
                    try cfg.addTemplate("S_NHW", .{ .int = @as(c_int, @intCast(cc.b_n)) });
                    try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                    try cfg.addTemplate("S_SHARED_ROWS", .{ .int = 2 });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 32 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 32 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = b_first });
                    var outs: [4]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ prep_lane32_t, tr_ag, tr_au, slots16_t, meta_t, x_lane16, x_lane16, tr_bg, tr_bu, slots16_t }, &cfg, &outs);
                    defer core.release(outs[0]);
                    defer core.release(outs[1]);
                    defer core.release(outs[2]);
                    defer core.release(outs[3]);
                    const got_ag = try readF32(outs[0]);
                    const got_au = try readF32(outs[1]);
                    for (0..format.TILE_VALUES) |idx| {
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_ag[idx])))), got_ag[idx]);
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_au[idx])))), got_au[idx]);
                    }
                    try expectMatmulU16(&want_bg[0], try readU16(outs[2]));
                    try expectMatmulU16(&want_bu, try readU16(outs[3]));
                }

                // (f.3) Simultaneous `fz_down_snax` (NAX): Part A [16,16] f16 + Part B [16,128] f32
                if (has_nax) {
                    const bg_nax_slice = tr_bg_buf[0 .. 64 * cc.b_n];
                    for (bg_nax_slice[8 * cc.b_n ..]) |*w| w.* = 0;
                    const tr_bg_nax = try core.fromHost(std.mem.sliceAsBytes(bg_nax_slice), .uint16, &.{ 8, 8, @as(c_int, @intCast(cc.b_n)) });
                    defer core.release(tr_bg_nax);
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_down_{s}_s{s}_n{d}{s}_{d}x0_g0_snax", .{ cc.a_tag, cc.b_tag, cc.b_n, cc.b_dig, cc.a_n_g });
                    const def = try kernel_mod.Def.create(kn, fz_snax_in_names, &.{ "y", "s_y" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ (16 + 1) * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 16, 16 }, .float16);
                    try cfg.addOutput(&.{ 16, 128 }, .float32);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                    try cfg.addTemplate("S_GROUPS", .{ .int = 1 });
                    try cfg.addTemplate("S_TGRP", .{ .int = 4 });
                    try cfg.addTemplate("S_KPH", .{ .int = 1 });
                    try cfg.addTemplate("S_NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("S_CHUNK", .{ .int = 128 });
                    try cfg.addTemplate("S_FOLD", .{ .int = 0 });
                    try cfg.addTemplate("S_NHW", .{ .int = @as(c_int, @intCast(cc.b_n)) });
                    try cfg.addTemplate("S_SB1", .{ .int = 128 });
                    try cfg.addTemplate("S_SB2", .{ .int = 128 });
                    try cfg.addTemplate("S_SB3", .{ .int = 128 });
                    try cfg.addTemplate("S_UNR", .{ .int = 2 });
                    try cfg.addTemplate("S_R32", .{ .int = 1 });
                    try cfg.addTemplate("S_SW", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 16 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 1 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = b_first });
                    var outs: [2]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ x_lane16, tr_ag, slots16_t, meta_t, x_plain16, tr_bg_nax, svh128_t }, &cfg, &outs);
                    defer core.release(outs[0]);
                    defer core.release(outs[1]);
                    try expectMatmulU16(&want_ag, try readU16(outs[0]));
                    const got_b = try readF32(outs[1]);
                    for (0..16) |r| {
                        for (0..8) |ti| {
                            for (0..16) |c| {
                                const want_f: f32 = @floatCast(@as(f16, @bitCast(want_bg[ti][r * 16 + c])));
                                try testing.expectEqual(want_f, got_b[r * 128 + ti * 16 + c]);
                            }
                        }
                    }
                }

                // (f.4) Simultaneous `fz_pair_snax` (NAX): Part A split-proj asymmetric gate!=up + Part B ROWS_NAX_PREPPED_SOURCE
                if (has_nax) {
                    const bg_nax_slice = tr_bg_buf[0 .. 64 * cc.b_n];
                    for (bg_nax_slice[8 * cc.b_n ..]) |*w| w.* = 0;
                    const tr_bg_nax = try core.fromHost(std.mem.sliceAsBytes(bg_nax_slice), .uint16, &.{ 8, 8, @as(c_int, @intCast(cc.b_n)) });
                    defer core.release(tr_bg_nax);
                    var bu_nax_buf: [64 * 128]u16 = @splat(0);
                    const bu_nax_slice = bu_nax_buf[0 .. 64 * cc.b_n];
                    @memcpy(bu_nax_slice[0..cc.b_n], bu_slice[0..cc.b_n]);
                    const tr_bu_nax = try core.fromHost(std.mem.sliceAsBytes(bu_nax_slice), .uint16, &.{ 8, 8, @as(c_int, @intCast(cc.b_n)) });
                    defer core.release(tr_bu_nax);
                    const fz_pair_snax_names = &[_][]const u8{ "prep", "tg", "tu", "slots", "meta", "s_xg", "s_xu", "s_tg", "s_tu" };
                    const kn = try std.fmt.bufPrint(&nbuf, "sushi_exl3_fz_pair_{s}_s{s}_n{d}{s}_{d}x{d}_g0_snax", .{ cc.a_tag, cc.b_tag, cc.b_n, cc.b_dig, cc.a_n_g, cc.a_n_u });
                    const def = try kernel_mod.Def.create(kn, fz_pair_snax_names, &.{ "yg", "yu", "s_yg", "s_yu" }, "", "", true, false);
                    var cfg: kernel_mod.Config = .{ .grid = .{ (32 + 2) * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ 16, 16 }, .float32);
                    try cfg.addOutput(&.{ 16, 16 }, .float32);
                    try cfg.addOutput(&.{ 16, 128 }, .float32);
                    try cfg.addOutput(&.{ 16, 128 }, .float32);
                    try cfg.addTemplate("OTPT", .{ .int = 1 });
                    try cfg.addTemplate("NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("TOPK", .{ .int = 1 });
                    try cfg.addTemplate("IDIM", .{ .int = 128 });
                    try cfg.addTemplate("ODIM", .{ .int = 16 });
                    try cfg.addTemplate("FUNNEL", .{ .int = 1 });
                    try cfg.addTemplate("S_IDIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ODIM", .{ .int = 128 });
                    try cfg.addTemplate("S_ROWS", .{ .int = 16 });
                    try cfg.addTemplate("S_GROUPS", .{ .int = 1 });
                    try cfg.addTemplate("S_TGRP", .{ .int = 4 });
                    try cfg.addTemplate("S_KPH", .{ .int = 1 });
                    try cfg.addTemplate("S_NSPLIT", .{ .int = 1 });
                    try cfg.addTemplate("S_CHUNK", .{ .int = 128 });
                    try cfg.addTemplate("S_FOLD", .{ .int = 0 });
                    try cfg.addTemplate("S_NHW", .{ .int = @as(c_int, @intCast(cc.b_n)) });
                    try cfg.addTemplate("S_SB1", .{ .int = 128 });
                    try cfg.addTemplate("S_SB2", .{ .int = 128 });
                    try cfg.addTemplate("S_SB3", .{ .int = 128 });
                    try cfg.addTemplate("S_UNR", .{ .int = 2 });
                    try cfg.addTemplate("S_R32", .{ .int = 1 });
                    try cfg.addTemplate("S_SW", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_AY", .{ .int = 16 });
                    try cfg.addTemplate("FZ_BX", .{ .int = 1 });
                    try cfg.addTemplate("FZ_BY", .{ .int = 1 });
                    try cfg.addTemplate("FZ_NA", .{ .int = 32 });
                    try cfg.addTemplate("FZ_NB", .{ .int = 2 });
                    try cfg.addTemplate("FZ_B_FIRST", .{ .int = b_first });
                    var outs: [4]*Tensor = undefined;
                    try kernel_mod.launch(def, &.{ prep_lane32_t, tr_ag, tr_au, slots16_t, meta_t, x_plain16, x_plain16, tr_bg_nax, tr_bu_nax }, &cfg, &outs);
                    defer for (outs) |o| core.release(o);
                    const got_ag = try readF32(outs[0]);
                    const got_au = try readF32(outs[1]);
                    for (0..format.TILE_VALUES) |idx| {
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_ag[idx])))), got_ag[idx]);
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_au[idx])))), got_au[idx]);
                    }
                    const got_bg = try readF32(outs[2]);
                    const got_bu = try readF32(outs[3]);
                    for (0..16) |r| {
                        for (0..16) |c| {
                            try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_bg[0][r * 16 + c])))), got_bg[r * 128 + c]);
                            try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_bu[r * 16 + c])))), got_bu[r * 128 + c]);
                        }
                    }
                }
            }
        }
    }

    // (g) Wave 1 boundary GPU bit-exact checks:
    //   (g.1) 128-thread `prepare_h128` / `finish_h128` at unaligned rows (1, 31, 33) with mid-SG & tail `eid` switches;
    //   (g.2) `rg_pair_prepared_g2` with `NSPLIT=2` (`tgs.z=4`), asymmetric `gate!=up` (`40x56`), and `tile_major=true`;
    //   (g.3) `fz_mid_snax` Part A lane-ordered (`DECODE_MID_SOURCE`) vs Part B linear (`DECODE_MID_LINEAR_SOURCE`);
    //   (g.4) `fz_prep_snax` Part A lane-ordered (`PAIR_PREP_SOURCE`) vs Part B linear (`SHARED_PREPARE_SOURCE`).
    {
        const laneSlot = struct {
            fn f(i: usize) usize {
                return (i & ~@as(usize, 15)) + ((i & 7) >> 1) * 4 + ((i & 15) >> 3) * 2 + (i & 1);
            }
        }.f;

        // (g.1) 128-thread prepare_h128 & finish_h128 across rows = 1, 31, 33 and 3 experts with eid transitions.
        const prep_def = try kernel_mod.Def.create("sushi_exl3_prepare_h128", &.{ "x", "suh", "slots" }, &.{"y"}, exl3_mod.kernels_source_f16.PREPARE_SOURCE, "", true, false);
        const fin_def = try kernel_mod.Def.create("sushi_exl3_finish_h128", &.{ "inner", "svh", "slots" }, &.{"y"}, exl3_mod.kernels_source_f16.FINISH_SOURCE, "", true, false);
        var suh3: [3 * 128]u16 = undefined;
        var svh3: [3 * 128]u16 = undefined;
        for (&suh3, &svh3) |*a, *b| {
            a.* = format.f32ToF16Bits((rnd.float(f32) - 0.5) * 2.0);
            b.* = format.f32ToF16Bits((rnd.float(f32) - 0.5) * 2.0);
        }
        const suh3_t = try core.fromHost(std.mem.sliceAsBytes(&suh3), .float16, &.{ 3, 128 });
        defer core.release(suh3_t);
        const svh3_t = try core.fromHost(std.mem.sliceAsBytes(&svh3), .float16, &.{ 3, 128 });
        defer core.release(svh3_t);
        for ([_]usize{ 1, 31, 33 }) |rows| {
            var xh: [33 * 128]u16 = undefined;
            var slh: [33]u32 = undefined;
            for (xh[0 .. rows * 128]) |*v| v.* = format.f32ToF16Bits((rnd.float(f32) - 0.5) * 4.0);
            // Force repeated and changing eids across SGs (stride 4) and tail row 32.
            for (slh[0..rows], 0..) |*e, r| e.* = @intCast(if (r < 8) 0 else if (r == 32) 2 else ((r / 3) % 3));
            const x_t = try core.fromHost(std.mem.sliceAsBytes(xh[0 .. rows * 128]), .float16, &.{ @intCast(rows), 128 });
            defer core.release(x_t);
            const sl_t = try core.fromHost(std.mem.sliceAsBytes(slh[0..rows]), .uint32, &.{@intCast(rows)});
            defer core.release(sl_t);
            const tgy: c_int = @intCast((rows + 31) / 32);
            var pcfg: kernel_mod.Config = .{ .grid = .{ 128, tgy, 1 }, .group = .{ 128, 1, 1 } };
            try pcfg.addOutput(&.{ @intCast(rows), 128 }, .float16);
            try pcfg.addTemplate("IDIM", .{ .int = 128 });
            var pout: [1]*Tensor = undefined;
            try kernel_mod.launch(prep_def, &.{ x_t, suh3_t, sl_t }, &pcfg, &pout);
            defer core.release(pout[0]);
            const got_p = try readU16(pout[0]);

            var fcfg: kernel_mod.Config = .{ .grid = .{ 128, tgy, 1 }, .group = .{ 128, 1, 1 } };
            try fcfg.addOutput(&.{ @intCast(rows), 128 }, .float32);
            try fcfg.addTemplate("OutT", .{ .dtype = .float32 });
            try fcfg.addTemplate("ODIM", .{ .int = 128 });
            var fout: [1]*Tensor = undefined;
            try kernel_mod.launch(fin_def, &.{ pout[0], svh3_t, sl_t }, &fcfg, &fout);
            defer core.release(fout[0]);
            const got_f = try readF32(fout[0]);

            for (0..rows) |r| {
                const eid = slh[r];
                var hv: [128]f32 = undefined;
                for (0..128) |j| hv[j] = format.f16BitsToF32(xh[r * 128 + j]) * format.f16BitsToF32(suh3[eid * 128 + j]);
                format.hadamard128(&hv);
                var hf: [128]f32 = undefined;
                for (0..128) |j| {
                    try testing.expect(@abs(hv[j] - format.f16BitsToF32(got_p[r * 128 + j])) <= 2e-2);
                    hf[j] = format.f16BitsToF32(got_p[r * 128 + j]);
                }
                format.hadamard128(&hf);
                for (0..128) |j| {
                    const want_f = hf[j] * format.f16BitsToF32(svh3[eid * 128 + j]);
                    try testing.expect(@abs(want_f - got_f[r * 128 + j]) <= 1e-4);
                }
            }
        }

        // (g.2) `rg_pair_prepared_g2` with `NSPLIT=2` (`tgs.z=4`), asymmetric `40x56`, and `tile_major=true`.
        {
            const n_g: u32 = 40;
            const n_u: u32 = 56;
            const p1_dec: format.Decode = .{ .codebook = .pair1, .window = .w16 };
            // IT=16 (IDIM=256, NSPLIT=2 -> 8 k-tiles/split), OT=2 (ODIM=32, OTPT=2 -> 1 tile_x).
            var tg_pack: [16 * 2 * n_g]u16 = undefined;
            var tu_pack: [16 * 2 * n_u]u16 = undefined;
            for (&tg_pack) |*w| w.* = rnd.int(u16);
            for (&tu_pack) |*w| w.* = rnd.int(u16);
            var tg_tm: [16 * 2 * n_g]u16 = undefined;
            var tu_tm: [16 * 2 * n_u]u16 = undefined;
            exl3_mod.group_layout.tileMajor(u16, &tg_tm, &tg_pack, 16, 2, n_g);
            exl3_mod.group_layout.tileMajor(u16, &tu_tm, &tu_pack, 16, 2, n_u);
            var want_g0: [2][format.TILE_VALUES]u16 = undefined;
            var want_g8: [2][format.TILE_VALUES]u16 = undefined;
            var want_u0: [2][format.TILE_VALUES]u16 = undefined;
            var want_u8: [2][format.TILE_VALUES]u16 = undefined;
            for (0..2) |o| {
                format.decodeTile(tg_pack[(0 * 2 + o) * n_g ..][0..n_g], .{ .n = n_g }, p1_dec, &want_g0[o]);
                format.decodeTile(tg_pack[(8 * 2 + o) * n_g ..][0..n_g], .{ .n = n_g }, p1_dec, &want_g8[o]);
                format.decodeTile(tu_pack[(0 * 2 + o) * n_u ..][0..n_u], .{ .n = n_u }, p1_dec, &want_u0[o]);
                format.decodeTile(tu_pack[(8 * 2 + o) * n_u ..][0..n_u], .{ .n = n_u }, p1_dec, &want_u8[o]);
            }
            // 2 slots routed to expert 0 (exercises `g2` member-pair rung): slot 0 picks row 3, slot 1 picks row 11 in k-tile 0 and k-tile 8.
            var prep_buf: [4 * 256]u16 = @splat(0);
            const rows_pick = [2]usize{ 3, 11 };
            for (rows_pick, 0..) |r, slot| {
                for (0..2) |pj| {
                    prep_buf[(slot * 2 + pj) * 256 + laneSlot(r)] = 0x3C00; // split 0, k-tile 0, row r
                    prep_buf[(slot * 2 + pj) * 256 + 8 * 16 + laneSlot(r)] = 0x3C00; // split 1, k-tile 8, row r
                }
            }
            const prep_t = try core.fromHost(std.mem.sliceAsBytes(&prep_buf), .float16, &.{ 4, 256 });
            defer core.release(prep_t);
            const tg_t = try core.fromHost(std.mem.sliceAsBytes(&tg_tm), .uint16, &.{ 1, 16, 2, n_g });
            defer core.release(tg_t);
            const tu_t = try core.fromHost(std.mem.sliceAsBytes(&tu_tm), .uint16, &.{ 1, 16, 2, n_u });
            defer core.release(tu_t);
            const sl2_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 0, 0 }), .uint32, &.{2});
            defer core.release(sl2_t);
            const m_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ n_g, n_u, n_g, 0, 0, 0, 0, 0 }), .uint32, &.{8});
            defer core.release(m_t);

            const rg_def = try kernel_mod.Def.create("sushi_exl3_rg_pair_prepared_pair1_w16_g2_40x56_tm", &.{ "prep", "tg", "tu", "slots", "meta" }, &.{ "yg", "yu" }, "", "", true, false);
            var rg_cfg: kernel_mod.Config = .{ .grid = .{ 128, 2, 4 }, .group = .{ 128, 1, 1 } };
            try rg_cfg.addOutput(&.{ 4, 32 }, .float32);
            try rg_cfg.addOutput(&.{ 4, 32 }, .float32);
            try rg_cfg.addTemplate("GROUP", .{ .int = 2 });
            try rg_cfg.addTemplate("OTPT", .{ .int = 2 });
            try rg_cfg.addTemplate("NSPLIT", .{ .int = 2 });
            try rg_cfg.addTemplate("TOPK", .{ .int = 1 });
            try rg_cfg.addTemplate("IDIM", .{ .int = 256 });
            try rg_cfg.addTemplate("ODIM", .{ .int = 32 });
            try rg_cfg.addTemplate("FUNNEL", .{ .int = 1 });
            try rg_cfg.addTemplate("NSLOTS", .{ .int = 2 });
            var rg_out: [2]*Tensor = undefined;
            try kernel_mod.launch(rg_def, &.{ prep_t, tg_t, tu_t, sl2_t, m_t }, &rg_cfg, &rg_out);
            defer core.release(rg_out[0]);
            defer core.release(rg_out[1]);
            const got_g = try readF32(rg_out[0]);
            const got_u = try readF32(rg_out[1]);
            for (rows_pick, 0..) |r, slot| {
                for (0..2) |o| {
                    for (0..16) |c| {
                        const col = o * 16 + c;
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_g0[o][r * 16 + c])))), got_g[(slot * 2 + 0) * 32 + col]);
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_g8[o][r * 16 + c])))), got_g[(slot * 2 + 1) * 32 + col]);
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_u0[o][r * 16 + c])))), got_u[(slot * 2 + 0) * 32 + col]);
                        try testing.expectEqual(@as(f32, @floatCast(@as(f16, @bitCast(want_u8[o][r * 16 + c])))), got_u[(slot * 2 + 1) * 32 + col]);
                    }
                }
            }
        }

        // (g.3) `fz_mid_snax` Part A (`DECODE_MID_SOURCE`, lane-ordered) vs Part B (`DECODE_MID_LINEAR_SOURCE`, linear).
        {
            var ig_v: [128]f32 = undefined;
            var iu_v: [128]f32 = undefined;
            for (&ig_v, &iu_v) |*g, *u| {
                g.* = (rnd.float(f32) - 0.5) * 4.0;
                u.* = (rnd.float(f32) - 0.5) * 4.0;
            }
            const ig_t = try core.fromHost(std.mem.sliceAsBytes(&ig_v), .float32, &.{ 1, 128 });
            defer core.release(ig_t);
            const iu_t = try core.fromHost(std.mem.sliceAsBytes(&iu_v), .float32, &.{ 1, 128 });
            defer core.release(iu_t);
            const sl1_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{0}), .uint32, &.{1});
            defer core.release(sl1_t);
            const mid_def = try kernel_mod.Def.create(
                "sushi_exl3_fz_mid_pair1_w16_sspec1_w15_n80_t37f72431_clamp10_snax_tm",
                &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots", "s_ig", "s_iu", "s_svhg", "s_svhu", "s_suhd", "s_slots" },
                &.{ "prepared", "s_prepared" },
                "",
                "",
                true,
                false,
            );
            var mcfg: kernel_mod.Config = .{ .grid = .{ 2 * 32, 1, 1 }, .group = .{ 32, 1, 1 } };
            try mcfg.addOutput(&.{ 1, 128 }, .float16);
            try mcfg.addOutput(&.{ 1, 128 }, .float16);
            try mcfg.addTemplate("IDIM", .{ .int = 128 });
            try mcfg.addTemplate("NSPLIT", .{ .int = 1 });
            try mcfg.addTemplate("S_IDIM", .{ .int = 128 });
            try mcfg.addTemplate("S_NSPLIT", .{ .int = 1 });
            try mcfg.addTemplate("FZ_AX", .{ .int = 1 });
            try mcfg.addTemplate("FZ_AY", .{ .int = 1 });
            try mcfg.addTemplate("FZ_BX", .{ .int = 1 });
            try mcfg.addTemplate("FZ_BY", .{ .int = 1 });
            try mcfg.addTemplate("FZ_NA", .{ .int = 1 });
            try mcfg.addTemplate("FZ_NB", .{ .int = 1 });
            try mcfg.addTemplate("FZ_B_FIRST", .{ .int = 0 });
            var mout: [2]*Tensor = undefined;
            try kernel_mod.launch(mid_def, &.{ ig_t, iu_t, svh128_t, svh128_t, svh128_t, sl1_t, ig_t, iu_t, svh128_t, svh128_t, svh128_t, sl1_t }, &mcfg, &mout);
            defer core.release(mout[0]);
            defer core.release(mout[1]);
            const got_lane = try readU16(mout[0]);
            const got_lin = try readU16(mout[1]);
            var diff_pos: usize = 0;
            for (0..128) |i| {
                try testing.expectEqual(got_lin[i], got_lane[laneSlot(i)]);
                if (got_lin[i] != got_lane[i]) diff_pos += 1;
            }
            try testing.expect(diff_pos > 32);
        }

        // (g.4) `fz_prep_snax` Part A (`PAIR_PREP_SOURCE`, lane-ordered) vs Part B (`SHARED_PREPARE_SOURCE`, linear).
        {
            var xb: [3 * 128]u16 = undefined;
            for (&xb) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 4.0)) >> 16);
            const xb_t = try core.fromHost(std.mem.sliceAsBytes(&xb), .bfloat16, &.{ 3, 128 });
            defer core.release(xb_t);
            const sl3_t = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 0, 0, 0 }), .uint32, &.{3});
            defer core.release(sl3_t);
            const suhg1_t = try core.fromHost(std.mem.sliceAsBytes(suh3[0..128]), .float16, &.{ 1, 128 });
            defer core.release(suhg1_t);
            const suhu1_t = try core.fromHost(std.mem.sliceAsBytes(suh3[128..256]), .float16, &.{ 1, 128 });
            defer core.release(suhu1_t);
            const pdef = try kernel_mod.Def.create(
                "sushi_exl3_fz_prep_snax",
                &.{ "x", "suhg", "suhu", "slots", "s_x", "s_suhg", "s_suhu", "s_slots" },
                &.{ "prep", "s_yg", "s_yu" },
                "",
                "",
                true,
                false,
            );
            var pcfg: kernel_mod.Config = .{ .grid = .{ (3 + 3) * 32, 1, 1 }, .group = .{ 32, 1, 1 } };
            try pcfg.addOutput(&.{ 6, 128 }, .float16);
            try pcfg.addOutput(&.{ 3, 128 }, .float16);
            try pcfg.addOutput(&.{ 3, 128 }, .float16);
            try pcfg.addTemplate("IDIM", .{ .int = 128 });
            try pcfg.addTemplate("TOPK", .{ .int = 1 });
            try pcfg.addTemplate("S_IDIM", .{ .int = 128 });
            try pcfg.addTemplate("S_TOPK", .{ .int = 1 });
            try pcfg.addTemplate("FZ_AX", .{ .int = 1 });
            try pcfg.addTemplate("FZ_AY", .{ .int = 3 });
            try pcfg.addTemplate("FZ_BX", .{ .int = 1 });
            try pcfg.addTemplate("FZ_BY", .{ .int = 3 });
            try pcfg.addTemplate("FZ_NA", .{ .int = 3 });
            try pcfg.addTemplate("FZ_NB", .{ .int = 3 });
            try pcfg.addTemplate("FZ_B_FIRST", .{ .int = 1 });
            var pout: [3]*Tensor = undefined;
            try kernel_mod.launch(pdef, &.{ xb_t, suhg1_t, suhu1_t, sl3_t, xb_t, suhg1_t, suhu1_t, sl3_t }, &pcfg, &pout);
            defer for (pout) |o| core.release(o);
            const got_a = try readU16(pout[0]);
            const got_bg = try readU16(pout[1]);
            const got_bu = try readU16(pout[2]);
            for (0..3) |r| {
                for (0..128) |i| {
                    try testing.expectEqual(got_bg[r * 128 + i], got_a[(r * 2 + 0) * 128 + laneSlot(i)]);
                    try testing.expectEqual(got_bu[r * 128 + i], got_a[(r * 2 + 1) * 128 + laneSlot(i)]);
                }
            }
        }
    }
}

test "stock metallib: EXL3 OTPT function-constant folding, bounds, and PSO headroom" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const catalog = @import("../metallib_catalog.zig");
    const has_nax = device.current().has(.matrix_g17);

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    const checkPair = struct {
        fn run(
            batch: *PsoBatch,
            name: []const u8,
            ins: []const catalog.RuntimeInput,
            outs: []const catalog.Dtype,
            base_targs: []const catalog.RuntimeTarg,
            otpt_idx: usize,
            good: []const i32,
            bad: []const i32,
            min_threads: usize,
        ) !void {
            var targs: [32]catalog.RuntimeTarg = undefined;
            @memcpy(targs[0..base_targs.len], base_targs);
            const slice = targs[0..base_targs.len];

            var first_fn_buf: [512]u8 = undefined;
            var first_fn_len: usize = 0;
            var prev_hash_buf: [1024]u8 = undefined;
            var prev_hash_len: usize = 0;

            for (good, 0..) |otpt, gi| {
                slice[otpt_idx].value = .{ .int = otpt };
                var res: catalog.Resolved = .{};
                try testing.expect(catalog.resolve(name, ins, outs, slice, &res));
                if (gi == 0) {
                    @memcpy(first_fn_buf[0..res.fnName().len], res.fnName());
                    first_fn_len = res.fnName().len;
                } else {
                    try testing.expectEqualStrings(first_fn_buf[0..first_fn_len], res.fnName());
                    try testing.expect(!std.mem.eql(u8, prev_hash_buf[0..prev_hash_len], res.hashKey()));
                }
                @memcpy(prev_hash_buf[0..res.hashKey().len], res.hashKey());
                prev_hash_len = res.hashKey().len;
                try batch.addResolved(testing.allocator, &res, min_threads);
            }
            for (bad) |otpt| {
                slice[otpt_idx].value = .{ .int = otpt };
                var res: catalog.Resolved = .{};
                try testing.expect(!catalog.resolve(name, ins, outs, slice, &res));
            }
        }
    }.run;

    // 1. Single-rate down_fused & pair_gemv (OTPT in {1, 2})
    const down_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32 },     .{ .name = "iu", .dtype = .float32 },
        .{ .name = "trellis", .dtype = .uint16 }, .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },   .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const down_targs = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 48 } },   .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 512 } }, .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } }, .{ .name = "FUNNEL", .value = .{ .int = 1 } },
    };
    try checkPair(&pso_batch, "sushi_exl3_k4_down_fused_pair1_w15", &down_ins, &.{.float16}, &down_targs, 1, &.{ 1, 2 }, &.{ 0, 3 }, 640);

    // 2. Clamped middle down (OTPT in {1, 4, 8})
    const cmd_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float16 },     .{ .name = "iu", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 }, .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },   .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const cmd_targs = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 48 } },        .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 512 } },      .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "CLAMP_LIMIT", .value = .{ .int = 7 } },
    };
    try checkPair(&pso_batch, "sushi_exl3_clamped_middle_down_pair1_w15", &cmd_ins, &.{.float16}, &cmd_targs, 1, &.{ 1, 4, 8 }, &.{ 0, 2, 3, 16 }, 640);

    // 3. Mixed-rate rg_pair_prepared g2 (OTPT in {1, 2}) and g4 (OTPT in {1}); wider g8/g16 buckets stay trimmed from sushi.metallib.
    const rg_pp_ins = [_]catalog.RuntimeInput{
        .{ .name = "prep", .dtype = .float16 }, .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },    .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const rg_g2_targs = [_]catalog.RuntimeTarg{
        .{ .name = "GROUP", .value = .{ .int = 2 } },   .{ .name = "OTPT", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },  .{ .name = "TOPK", .value = .{ .int = 6 } },
        .{ .name = "IDIM", .value = .{ .int = 2048 } }, .{ .name = "ODIM", .value = .{ .int = 1024 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },  .{ .name = "NSLOTS", .value = .{ .int = 36 } },
    };
    try checkPair(&pso_batch, "sushi_exl3_rg_pair_prepared_pair1_w15_g2_32x32_48x48_tm", &rg_pp_ins, &.{ .float32, .float32 }, &rg_g2_targs, 1, &.{ 1, 2 }, &.{ 0, 3 }, 640);
    var rg_g4_targs = rg_g2_targs;
    rg_g4_targs[0].value = .{ .int = 4 };
    try checkPair(&pso_batch, "sushi_exl3_rg_pair_prepared_pair1_w15_g4_32x32_48x48_tm", &rg_pp_ins, &.{ .float32, .float32 }, &rg_g4_targs, 1, &.{1}, &.{ 0, 2, 3 }, 640);

    for ([_]struct { g: i32, name: []const u8 }{
        .{ .g = 8, .name = "sushi_exl3_rg_pair_prepared_pair1_w15_g8_32x32_48x48_tm" },
        .{ .g = 16, .name = "sushi_exl3_rg_pair_prepared_pair1_w15_g16_32x32_48x48_tm" },
    }) |trimmed| {
        var rg_wide = rg_g2_targs;
        rg_wide[0].value = .{ .int = trimmed.g };
        var res_wide: catalog.Resolved = undefined;
        try testing.expect(!catalog.resolve(trimmed.name, &rg_pp_ins, &.{ .float32, .float32 }, &rg_wide, &res_wide));
    }

    // 4. Fused DSv41 fz_down SIMD and NAX (OTPT in {1, 2})
    const fz_down_ins = [_]catalog.RuntimeInput{
        .{ .name = "middle", .dtype = .float16 }, .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },   .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_x", .dtype = .float16 },    .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_slots", .dtype = .uint32 },
    };
    const fz_down_targs = [_]catalog.RuntimeTarg{
        .{ .name = "OTPT", .value = .{ .int = 1 } },       .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "IDIM", .value = .{ .int = 2304 } },    .{ .name = "ODIM", .value = .{ .int = 5120 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },     .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
        .{ .name = "S_ODIM", .value = .{ .int = 5120 } },  .{ .name = "S_NHW", .value = .{ .int = 48 } },
        .{ .name = "S_ROWS", .value = .{ .int = 6 } },     .{ .name = "S_SHARED_ROWS", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 160 } },    .{ .name = "FZ_AY", .value = .{ .int = 6 } },
        .{ .name = "FZ_BX", .value = .{ .int = 160 } },    .{ .name = "FZ_BY", .value = .{ .int = 2 } },
        .{ .name = "FZ_NA", .value = .{ .int = 960 } },    .{ .name = "FZ_NB", .value = .{ .int = 320 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
    };
    try checkPair(&pso_batch, "sushi_exl3_fz_down_pair1_w15_spair1_w15_n48_32x0_48x0_g0_tm", &fz_down_ins, &.{ .float16, .float16 }, &fz_down_targs, 0, &.{ 1, 2 }, &.{ 0, 3 }, 640);

    if (has_nax) {
        const fz_snax_ins = [_]catalog.RuntimeInput{
            .{ .name = "middle", .dtype = .float16 }, .{ .name = "trellis", .dtype = .uint16 },
            .{ .name = "slots", .dtype = .uint32 },   .{ .name = "meta", .dtype = .uint32 },
            .{ .name = "s_x", .dtype = .float16 },    .{ .name = "s_trellis", .dtype = .uint16 },
            .{ .name = "s_svh", .dtype = .float16 },
        };
        const fz_snax_targs = [_]catalog.RuntimeTarg{
            .{ .name = "GROUP", .value = .{ .int = 2 } },     .{ .name = "OTPT", .value = .{ .int = 1 } },
            .{ .name = "NSPLIT", .value = .{ .int = 1 } },    .{ .name = "IDIM", .value = .{ .int = 2304 } },
            .{ .name = "ODIM", .value = .{ .int = 5120 } },   .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "NSLOTS", .value = .{ .int = 36 } },   .{ .name = "S_IDIM", .value = .{ .int = 2304 } },
            .{ .name = "S_ODIM", .value = .{ .int = 5120 } }, .{ .name = "S_ROWS", .value = .{ .int = 6 } },
            .{ .name = "S_GROUPS", .value = .{ .int = 1 } },  .{ .name = "S_TGRP", .value = .{ .int = 4 } },
            .{ .name = "S_KPH", .value = .{ .int = 1 } },     .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "S_CHUNK", .value = .{ .int = 512 } }, .{ .name = "S_FOLD", .value = .{ .int = 0 } },
            .{ .name = "S_NHW", .value = .{ .int = 48 } },    .{ .name = "S_SB1", .value = .{ .int = 5120 } },
            .{ .name = "S_SB2", .value = .{ .int = 5120 } },  .{ .name = "S_SB3", .value = .{ .int = 5120 } },
            .{ .name = "S_UNR", .value = .{ .int = 2 } },     .{ .name = "S_R32", .value = .{ .int = 1 } },
            .{ .name = "S_SW", .value = .{ .int = 1 } },      .{ .name = "FZ_AX", .value = .{ .int = 160 } },
            .{ .name = "FZ_AY", .value = .{ .int = 6 } },     .{ .name = "FZ_BX", .value = .{ .int = 160 } },
            .{ .name = "FZ_BY", .value = .{ .int = 2 } },     .{ .name = "FZ_NA", .value = .{ .int = 960 } },
            .{ .name = "FZ_NB", .value = .{ .int = 320 } },   .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        try checkPair(&pso_batch, "sushi_exl3_fz_down_pair1_w15_spair1_w15_n48_32x0_48x0_g2_snax_tm", &fz_snax_ins, &.{ .float16, .float32 }, &fz_snax_targs, 1, &.{ 1, 2 }, &.{ 0, 3 }, 640);
    }
    try pso_batch.verify(dev, l);
}

test "stock metallib: folded ops_all FC resolution, key disjointness, PSO occupancy, GPU parity, and archive.bin round-trip" {
    try @import("../mlx.zig").requireGpu();
    const spec = @import("metallib_spec.zig");
    const chains = @import("chains.zig");
    const cache = @import("pipeline_cache.zig");
    const dev = try metal.device();
    const l = try stock.lib(dev);

    // (a) Exhaustive FC resolution + cache-key uniqueness across every folded op, dtype, and addressing mode.
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});

    var seen_keys: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer {
        var it = seen_keys.iterator();
        while (it.next()) |e| {
            testing.allocator.free(e.key_ptr.*);
            testing.allocator.free(e.value_ptr.*);
        }
        seen_keys.deinit(testing.allocator);
    }

    const CheckKey = struct {
        have_map: *const std.StringHashMapUnmanaged(void),
        keys_map: *std.StringHashMapUnmanaged([]const u8),

        fn verify(self: *@This(), tag: []const u8, mode: spec.ElemMode, ins: []const spec.Dtype, out_d: spec.Dtype) !void {
            const r = spec.resolveElem(tag, mode, ins, out_d) orelse return error.ResolveFailed;
            var fn_buf: [128]u8 = undefined;
            const fn_name = try r.kernel.fnName(&fn_buf);
            try testing.expect(self.have_map.contains(fn_name));

            var key_buf: [128]u8 = undefined;
            const key = try r.cacheKey(&key_buf, mode, ins, out_d);

            var sig_buf: [256]u8 = undefined;
            var sig: std.ArrayList(u8) = .initBuffer(&sig_buf);
            try sig.appendSliceBounded(fn_name);
            try sig.appendBounded('|');
            for (r.flagSlice()) |f| {
                var tmp: [24]u8 = undefined;
                try sig.appendSliceBounded(try std.fmt.bufPrint(&tmp, "b{d}={d},", .{ f.index, @intFromBool(f.value) }));
            }
            if (r.op_id) |op_id| {
                var tmp: [24]u8 = undefined;
                try sig.appendSliceBounded(try std.fmt.bufPrint(&tmp, "i{d}={d}", .{ spec.fc_op, op_id }));
            }
            if (self.keys_map.get(key)) |prev| {
                try testing.expectEqualStrings(prev, sig.items);
            } else {
                const k_dup = try testing.allocator.dupe(u8, key);
                errdefer testing.allocator.free(k_dup);
                const s_dup = try testing.allocator.dupe(u8, sig.items);
                errdefer testing.allocator.free(s_dup);
                try self.keys_map.put(testing.allocator, k_dup, s_dup);
            }
        }
    };
    var ck: CheckKey = .{ .have_map = &have, .keys_map = &seen_keys };

    const modes1 = [_]spec.ElemMode{ .{ .flat = 0 }, .{ .flat = 1 }, .g3, .i32, .wide };
    const modes2 = [_]spec.ElemMode{ .{ .flat = 0 }, .{ .flat = 1 }, .{ .flat = 2 }, .{ .flat = 3 }, .g3, .i32, .wide };
    const modes3 = [_]spec.ElemMode{ .{ .flat = 0 }, .{ .flat = 5 }, .{ .flat = 7 }, .g3, .i32, .wide };

    for (spec.bin_same_cases) |c| for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{ d, d };
        if (d.matchesRule(c.rule)) {
            for (modes2) |m| try ck.verify(c.tag, m, &ins, d);
        } else {
            try testing.expect(spec.resolveElem(c.tag, .{ .flat = 0 }, &ins, d) == null);
        }
    };
    for (spec.bin_cmp_cases) |c| for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{ d, d };
        if (d.matchesRule(c.rule)) {
            for (modes2) |m| try ck.verify(c.tag, m, &ins, .bool_);
        } else {
            try testing.expect(spec.resolveElem(c.tag, .{ .flat = 0 }, &ins, .bool_) == null);
        }
    };
    for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{ d, d };
        for (modes2) |m| try ck.verify("eq_all", m, &ins, .bool_);
    }
    for (spec.un_same_cases) |c| for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{d};
        if (d.matchesRule(c.rule)) {
            for (modes1) |m| try ck.verify(c.tag, m, &ins, d);
        } else {
            try testing.expect(spec.resolveElem(c.tag, .{ .flat = 0 }, &ins, d) == null);
        }
    };
    for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{ .bool_, d, d };
        for (modes3) |m| try ck.verify("where", m, &ins, d);
    }
    for (spec.tern_same_cases) |c| for (spec.Dtype.all) |d| {
        const ins = [_]spec.Dtype{ d, d, d };
        if (d.matchesRule(c.rule)) {
            for (modes3) |m| try ck.verify(c.tag, m, &ins, d);
        } else {
            try testing.expect(spec.resolveElem(c.tag, .{ .flat = 0 }, &ins, d) == null);
        }
    };
    for (spec.Dtype.all) |from| for (spec.Dtype.all) |to| {
        const ins = [_]spec.Dtype{from};
        if (spec.Dtype.sameBits(from, to)) {
            try testing.expect(spec.resolveElem("cast", .{ .flat = 0 }, &ins, to) == null);
        } else {
            for (modes1) |m| try ck.verify("cast", m, &ins, to);
        }
    };
    for (modes1) |m| {
        try ck.verify("all_miss", m, &.{.bool_}, .uint8);
        try ck.verify("any_bytes", m, &.{.bool_}, .uint8);
        try ck.verify("all_none", m, &.{.uint8}, .bool_);
        try ck.verify("any_true", m, &.{.uint8}, .bool_);
        for (spec.Dtype.floats) |f| try ck.verify("isfinite", m, &.{f}, .bool_);
    }
    try testing.expect(spec.resolveElem("all_miss", .{ .flat = 0 }, &.{.uint8}, .uint8) == null);
    try testing.expect(spec.resolveElem("all_none", .{ .flat = 0 }, &.{.bool_}, .bool_) == null);
    try testing.expect(spec.resolveElem("isfinite", .{ .flat = 0 }, &.{.int32}, .bool_) == null);
    try testing.expect(spec.resolveElem("bin_add", .{ .flat = 0 }, &.{ .float32, .int32 }, .float32) == null);
    try testing.expect(spec.resolveElem("bin_add", .{ .flat = 0 }, &.{ .float32, .float32 }, .int32) == null);
    try testing.expect(spec.resolveElem("bin_less", .{ .flat = 0 }, &.{ .float32, .float32 }, .float32) == null);
    try testing.expect(spec.resolveElem("where", .{ .flat = 0 }, &.{ .int32, .float32, .float32 }, .float32) == null);
    try testing.expect(spec.resolveElem("no_such_op", .{ .flat = 0 }, &.{.float32}, .float32) == null);

    // (b) PSO specialization occupancy headroom across every folded family (expect 1024 threads/TG).
    const SpecProbe = struct {
        fn_name: [:0]const u8,
        flags: []const metal.Flag = &.{},
        ints: []const metal.IntConstant = &.{},
    };
    const f_b0_off = [_]metal.Flag{.{ .index = spec.fc_bool_base, .value = false }};
    const f_b01_on = [_]metal.Flag{ .{ .index = spec.fc_bool_base, .value = false }, .{ .index = spec.fc_bool_base + 1, .value = true } };
    const f_b012 = [_]metal.Flag{ .{ .index = spec.fc_bool_base, .value = false }, .{ .index = spec.fc_bool_base + 1, .value = false }, .{ .index = spec.fc_bool_base + 2, .value = true } };
    const f_g3_on = [_]metal.Flag{.{ .index = spec.fc_g3, .value = true }};
    const f_g3_off = [_]metal.Flag{.{ .index = spec.fc_g3, .value = false }};
    const i_add = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.add) }};
    const i_fdiv = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.floor_divide) }};
    const i_ple = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.BinSameOp.chain_ple_gate) }};
    const i_eqnan = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.BinCmpOp.eq_nan) }};
    const i_silu = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.UnSameOp.chain_silu) }};
    const i_sga = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.TernSameOp.chain_sigmoid_gated_add) }};
    const i_to_b1 = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.Dtype.bool_) }};
    const i_isfin = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = spec.cast_op_isfinite }};
    const i_to_f32 = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.Dtype.float32) }};
    const i_rsum = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.RedOp.sum) }};
    const i_rmax = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.RedOp.max) }};
    const i_idx32 = [_]metal.IntConstant{.{ .index = spec.fc_op, .value = @backingInt(spec.Dtype.int32) }};

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    for ([_]SpecProbe{
        .{ .fn_name = "sushi_ops_bin_same_v_f32", .flags = &f_b01_on, .ints = &i_add },
        .{ .fn_name = "sushi_ops_bin_same_i32_i32", .flags = &f_g3_on, .ints = &i_fdiv },
        .{ .fn_name = "sushi_ops_bin_same_i32_bf16", .flags = &f_g3_off, .ints = &i_ple },
        .{ .fn_name = "sushi_ops_bin_same_w_bf16", .ints = &i_ple },
        .{ .fn_name = "sushi_ops_bin_cmp_v_f32", .flags = &f_b01_on, .ints = &i_eqnan },
        .{ .fn_name = "sushi_ops_un_same_v_bf16", .flags = &f_b0_off, .ints = &i_silu },
        .{ .fn_name = "sushi_ops_where_v_w2", .flags = &f_b012 },
        .{ .fn_name = "sushi_ops_where_i32_w2", .flags = &f_g3_on },
        .{ .fn_name = "sushi_ops_where_w_w2" },
        .{ .fn_name = "sushi_ops_tern_same_v_bf16", .flags = &f_b012, .ints = &i_sga },
        .{ .fn_name = "sushi_ops_cast_v_f32", .flags = &f_b0_off, .ints = &i_to_b1 },
        .{ .fn_name = "sushi_ops_cast_i32_f32", .flags = &f_g3_on, .ints = &i_isfin },
        .{ .fn_name = "sushi_ops_cast_i32_f32", .flags = &f_g3_off, .ints = &i_to_b1 },
        .{ .fn_name = "sushi_ops_copy_into_bf16", .ints = &i_to_f32 },
        .{ .fn_name = "sushi_ops_red_i32", .ints = &i_rsum },
        .{ .fn_name = "sushi_ops_red_i32", .ints = &i_rmax },
        .{ .fn_name = "sushi_ops_take_w2", .ints = &i_idx32 },
        .{ .fn_name = "sushi_ops_put_along_w2", .ints = &i_idx32 },
        .{ .fn_name = "sushi_ops_pad_w2" },
        .{ .fn_name = "sushi_ops_zeros_v_w2" },
        .{ .fn_name = "sushi_ops_concat3_w2" },
    }) |pr| {
        try pso_batch.addRaw(testing.allocator, pr.fn_name, pr.flags, pr.ints, 1024, true);
    }
    try pso_batch.verify(dev, l);

    const target_keys = [_][]const u8{
        "sushi_ops_bin_add_v0_f32_f32_f32",
        "sushi_ops_bin_subtract_v0_f32_f32_f32",
        "sushi_ops_bin_multiply_v2_f32_f32_f32",
        "sushi_ops_bin_add_g3_f32_f32_f32",
        "sushi_ops_bin_add_i32_f32_f32_f32",
        "sushi_ops_cast_g3_f32_i32",
        "sushi_ops_cast_i32_f32_i32",
        "sushi_ops_isfinite_v0_f32_b1",
        "sushi_ops_red_sum_i32_i32",
        "sushi_ops_red_max_i32_i32",
        "sushi_ops_take_w2_i32",
        "sushi_ops_take_w2_u8",
    };
    // Evict any cached pipelines from earlier tests so (c) is guaranteed to record every target recipe in registry.
    for (target_keys) |tk| stock.forget(tk);

    // (c) GPU bit-exact parity across folded bin_*, un_*, chains, where, cast (.flat/.g3/.i32), copy_into,
    //     red_sum/red_max, take/take_along/put_along, concat, pad, zeros.
    {
        // Binary arithmetic & comparisons on flat + scalar broadcast (FC_B0/FC_B1).
        const a = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.5, -2.0, 4.0, 0.5 }), .float32, &.{4});
        defer core.release(a);
        const b = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 2.0, 3.0, -1.0, 0.5 }), .float32, &.{4});
        defer core.release(b);
        const s2 = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{3.0}), .float32, &.{1});
        defer core.release(s2);

        const add_v = try ops.binary(.add, a, b);
        defer core.release(add_v);
        try testing.expectEqualSlices(f32, &.{ 3.5, 1.0, 3.0, 1.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(add_v))));

        const sub_v = try ops.binary(.subtract, a, b);
        defer core.release(sub_v);
        try testing.expectEqualSlices(f32, &.{ -0.5, -5.0, 5.0, 0.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sub_v))));

        const mul_s = try ops.binary(.multiply, a, s2);
        defer core.release(mul_s);
        try testing.expectEqualSlices(f32, &.{ 4.5, -6.0, 12.0, 1.5 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(mul_s))));

        const div_v = try ops.binary(.divide, a, b);
        defer core.release(div_v);
        try testing.expectEqualSlices(f32, &.{ 0.75, -2.0 / 3.0, -4.0, 1.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(div_v))));

        const lt_v = try ops.binary(.less, a, b);
        defer core.release(lt_v);
        try testing.expectEqualSlices(u8, &.{ 1, 1, 0, 0 }, try core.hostBytes(lt_v));

        const eq_v = try ops.binary(.equal, a, b);
        defer core.release(eq_v);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 1 }, try core.hostBytes(eq_v));

        // Signed negative vs unsigned floor_divide (including -/- and i8).
        const si_a = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ -7, -6, 7, -7 }), .int32, &.{4});
        defer core.release(si_a);
        const si_b = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 3, 3, -3, -3 }), .int32, &.{4});
        defer core.release(si_b);
        const fdiv_s = try ops.binary(.floor_divide, si_a, si_b);
        defer core.release(fdiv_s);
        try testing.expectEqualSlices(i32, &.{ -3, -2, -3, 2 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(fdiv_s))));

        const si8_a = try core.fromHost(std.mem.sliceAsBytes(&[_]i8{ -7, -6, 7, -7 }), .int8, &.{4});
        defer core.release(si8_a);
        const si8_b = try core.fromHost(std.mem.sliceAsBytes(&[_]i8{ 3, 3, -3, -3 }), .int8, &.{4});
        defer core.release(si8_b);
        const fdiv_i8 = try ops.binary(.floor_divide, si8_a, si8_b);
        defer core.release(fdiv_i8);
        try testing.expectEqualSlices(i8, &.{ -3, -2, -3, 2 }, std.mem.bytesAsSlice(i8, try core.hostBytes(fdiv_i8)));

        const ui_a = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 7, 15, 0, 9 }), .uint32, &.{4});
        defer core.release(ui_a);
        const ui_b = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 3, 4, 5, 3 }), .uint32, &.{4});
        defer core.release(ui_b);
        const fdiv_u = try ops.binary(.floor_divide, ui_a, ui_b);
        defer core.release(fdiv_u);
        try testing.expectEqualSlices(u32, &.{ 2, 3, 0, 3 }, @alignCast(std.mem.bytesAsSlice(u32, try core.hostBytes(fdiv_u))));

        // maximum / minimum with NaN (left and right) and signed/unsigned ints.
        const nan_l = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ std.math.nan(f32), 2.0, -5.0, 1.0 }), .float32, &.{4});
        defer core.release(nan_l);
        const nan_r = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.0, std.math.nan(f32), 3.0, -2.0 }), .float32, &.{4});
        defer core.release(nan_r);
        const max_f = try ops.binary(.maximum, nan_l, nan_r);
        defer core.release(max_f);
        const max_fs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(max_f)));
        try testing.expect(std.math.isNan(max_fs[0]) and std.math.isNan(max_fs[1]) and max_fs[2] == 3.0 and max_fs[3] == 1.0);
        const min_f = try ops.binary(.minimum, nan_l, nan_r);
        defer core.release(min_f);
        const min_fs: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(min_f)));
        try testing.expect(std.math.isNan(min_fs[0]) and std.math.isNan(min_fs[1]) and min_fs[2] == -5.0 and min_fs[3] == -2.0);
        const max_si = try ops.binary(.maximum, si_a, si_b);
        defer core.release(max_si);
        try testing.expectEqualSlices(i32, &.{ 3, 3, 7, -3 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(max_si))));
        const min_ui = try ops.binary(.minimum, ui_a, ui_b);
        defer core.release(min_ui);
        try testing.expectEqualSlices(u32, &.{ 3, 4, 0, 3 }, @alignCast(std.mem.bytesAsSlice(u32, try core.hostBytes(min_ui))));

        // Unary ops + chains (including abs and integer negative).
        const sq = try ops.unary(.square, a);
        defer core.release(sq);
        try testing.expectEqualSlices(f32, &.{ 2.25, 4.0, 16.0, 0.25 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(sq))));

        const neg = try ops.unary(.negative, a);
        defer core.release(neg);
        try testing.expectEqualSlices(f32, &.{ -1.5, 2.0, -4.0, -0.5 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(neg))));

        const neg_si = try ops.unary(.negative, si_a);
        defer core.release(neg_si);
        try testing.expectEqualSlices(i32, &.{ 7, 6, -7, 7 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(neg_si))));

        const ab = try ops.unary(.abs, a);
        defer core.release(ab);
        try testing.expectEqualSlices(f32, &.{ 1.5, 2.0, 4.0, 0.5 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(ab))));

        const fl = try ops.unary(.floor, a);
        defer core.release(fl);
        try testing.expectEqualSlices(f32, &.{ 1.0, -2.0, 4.0, 0.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(fl))));

        const ma = try ops.chain(chains.multiply_add.tag, chains.multiply_add.expr, &.{ a, b, s2 });
        defer core.release(ma);
        try testing.expectEqualSlices(f32, &.{ 7.5, 7.0, 1.0, 2.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(ma))));

        // Strided 3-D (.g3 -> FC_G3=true) and 4-D (.i32 -> FC_G3=false) bin_*, un_*, and cast.
        const g3_base = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4, 5, 6 }), .float32, &.{ 1, 2, 3 });
        defer core.release(g3_base);
        const g3_t = try ops.transpose(g3_base, &.{ 0, 2, 1 }); // shape [1, 3, 2], non-contiguous -> .g3
        defer core.release(g3_t);
        const g3_add = try ops.binary(.add, g3_t, s2);
        defer core.release(g3_add);
        try testing.expectEqualSlices(f32, &.{ 4, 7, 5, 8, 6, 9 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(g3_add))));

        const g3_cast = try ops.astype(g3_t, .int32);
        defer core.release(g3_cast);
        try testing.expectEqualSlices(i32, &.{ 1, 4, 2, 5, 3, 6 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(g3_cast))));

        const d4_vals = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
        const d4_base = try core.fromHost(std.mem.sliceAsBytes(&d4_vals), .float32, &.{ 2, 2, 2, 2 });
        defer core.release(d4_base);
        const d4_t = try ops.transpose(d4_base, &.{ 1, 0, 3, 2 }); // 4-D non-contiguous -> .i32 (FC_G3=false)
        defer core.release(d4_t);
        const d4_add = try ops.binary(.add, d4_t, s2);
        defer core.release(d4_add);
        const d4_cast = try ops.astype(d4_t, .int32);
        defer core.release(d4_cast);
        const got_d4_add: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(d4_add)));
        const got_d4_cast: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(d4_cast)));
        var idx4: usize = 0;
        for (0..2) |o0| for (0..2) |o1| for (0..2) |o2| for (0..2) |o3| {
            const orig: f32 = d4_vals[((o1 * 2 + o0) * 2 + o3) * 2 + o2];
            try testing.expectEqual(orig + 3.0, got_d4_add[idx4]);
            try testing.expectEqual(@as(i32, @intFromFloat(orig)), got_d4_cast[idx4]);
            idx4 += 1;
        };

        // Cast denormal float32 & bfloat16 -> bool (sushi_true), isFinite, allOf, anyAxes, arrayEqual(equal_nan).
        const subnormal_f32: f32 = @bitCast(@as(u32, 0x00000001));
        const neg_zero_f32: f32 = @bitCast(@as(u32, 0x80000000));
        const nan_f32 = std.math.nan(f32);
        const inf_f32 = std.math.inf(f32);
        const f_edge = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 0.0, neg_zero_f32, subnormal_f32, nan_f32, inf_f32, -2.5 }), .float32, &.{6});
        defer core.release(f_edge);
        const f_bool = try ops.astype(f_edge, .bool_);
        defer core.release(f_bool);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1, 1, 1 }, try core.hostBytes(f_bool));
        const f_fin = try ops.isFinite(f_edge);
        defer core.release(f_fin);
        try testing.expectEqualSlices(u8, &.{ 1, 1, 1, 0, 0, 1 }, try core.hostBytes(f_fin));

        const bf_edge = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{ 0x0000, 0x8000, 0x0001, 0x3F80 }), .bfloat16, &.{4});
        defer core.release(bf_edge);
        const bf_bool = try ops.astype(bf_edge, .bool_);
        defer core.release(bf_bool);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1 }, try core.hostBytes(bf_bool));

        const f16_edge = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{ 0x0000, 0x8000, 0x0001, 0x7E00 }), .float16, &.{4});
        defer core.release(f16_edge);
        const f16_bool = try ops.astype(f16_edge, .bool_);
        defer core.release(f16_bool);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 1, 1 }, try core.hostBytes(f16_bool));
        const b1_f32 = try ops.astype(f16_bool, .float32);
        defer core.release(b1_f32);
        try testing.expectEqualSlices(f32, &.{ 0.0, 0.0, 1.0, 1.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(b1_f32))));

        const all_t = try ops.allOf(f_bool, false);
        defer core.release(all_t);
        try testing.expectEqual(@as(u8, 0), (try core.hostBytes(all_t))[0]);
        const any_t = try ops.anyAxes(f_bool, &.{0}, false);
        defer core.release(any_t);
        try testing.expectEqual(@as(u8, 1), (try core.hostBytes(any_t))[0]);
        const eq_no_nan = try ops.arrayEqual(f_edge, f_edge, false);
        defer core.release(eq_no_nan);
        try testing.expectEqual(@as(u8, 0), (try core.hostBytes(eq_no_nan))[0]);
        const eq_with_nan = try ops.arrayEqual(f_edge, f_edge, true);
        defer core.release(eq_with_nan);
        try testing.expectEqual(@as(u8, 1), (try core.hostBytes(eq_with_nan))[0]);

        // Width-folded where (.flat w8, .g3 w4, .i32 w4).
        const cond = try core.fromHost(&[_]u8{ 1, 0, 1, 0 }, .bool_, &.{4});
        defer core.release(cond);
        const w8_x = try core.fromHost(std.mem.sliceAsBytes(&[_]i64{ 10, 20, 30, 40 }), .int64, &.{4});
        defer core.release(w8_x);
        const w8_y = try core.fromHost(std.mem.sliceAsBytes(&[_]i64{ -1, -2, -3, -4 }), .int64, &.{4});
        defer core.release(w8_y);
        const wh = try ops.where(cond, w8_x, w8_y);
        defer core.release(wh);
        try testing.expectEqualSlices(i64, &.{ 10, -2, 30, -4 }, @alignCast(std.mem.bytesAsSlice(i64, try core.hostBytes(wh))));

        const cond_g3 = try core.fromHost(&[_]u8{ 1, 0, 1, 0, 1, 0 }, .bool_, &.{ 1, 3, 2 });
        defer core.release(cond_g3);
        const wh_g3 = try ops.where(cond_g3, g3_t, s2);
        defer core.release(wh_g3);
        try testing.expectEqualSlices(f32, &.{ 1, 3, 2, 3, 3, 3 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(wh_g3))));

        const cond_d4 = try core.fromHost(&[_]u8{ 1, 0 }, .bool_, &.{ 1, 1, 1, 2 });
        defer core.release(cond_d4);
        const wh_d4 = try ops.where(cond_d4, d4_t, s2);
        defer core.release(wh_d4);
        const got_wh_d4: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(wh_d4)));
        try testing.expectEqual(d4_vals[0], got_wh_d4[0]);
        try testing.expectEqual(@as(f32, 3.0), got_wh_d4[1]);

        // Folded red_sum and red_max (same sushi_ops_red_i32 function, distinct FC_OP).
        const rmat = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ -5, 3, 2, -10, -2, -7 }), .int32, &.{ 2, 3 });
        defer core.release(rmat);
        const rsum = try ops.reduce(.sum, rmat, 1, false);
        defer core.release(rsum);
        try testing.expectEqualSlices(i32, &.{ 0, -19 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(rsum))));
        const rmax = try ops.reduce(.max, rmat, 1, false);
        defer core.release(rmax);
        try testing.expectEqualSlices(i32, &.{ 3, -2 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(rmax))));

        // Unified take / takeAlong + putAlong across widths and signed (negative) / unsigned index types.
        const tbl = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{ 100, 200, 300, 400 }), .uint16, &.{ 2, 2 });
        defer core.release(tbl);
        const idx_neg = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ -1, 0 }), .int32, &.{2});
        defer core.release(idx_neg);
        const tk = try ops.take(tbl, idx_neg, 1);
        defer core.release(tk);
        try testing.expectEqualSlices(u16, &.{ 200, 100, 400, 300 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tk))));

        const idx_u8 = try core.fromHost(&[_]u8{ 1, 0 }, .uint8, &.{ 2, 1 });
        defer core.release(idx_u8);
        const tka = try ops.takeAlong(tbl, idx_u8, 1);
        defer core.release(tka);
        try testing.expectEqualSlices(u16, &.{ 200, 300 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tka))));

        const idx_i8_neg = try core.fromHost(std.mem.sliceAsBytes(&[_]i8{ -1, -2 }), .int8, &.{2});
        defer core.release(idx_i8_neg);
        const tk_i8 = try ops.take(tbl, idx_i8_neg, 1);
        defer core.release(tk_i8);
        try testing.expectEqualSlices(u16, &.{ 200, 100, 400, 300 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tk_i8))));

        const idx_i64_neg = try core.fromHost(std.mem.sliceAsBytes(&[_]i64{ -1, -2 }), .int64, &.{ 2, 1 });
        defer core.release(idx_i64_neg);
        const tka_i64 = try ops.takeAlong(tbl, idx_i64_neg, 1);
        defer core.release(tka_i64);
        try testing.expectEqualSlices(u16, &.{ 200, 300 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tka_i64))));

        const idx_u64 = try core.fromHost(std.mem.sliceAsBytes(&[_]u64{ 1, 0 }), .uint64, &.{ 2, 1 });
        defer core.release(idx_u64);
        const tka_u64 = try ops.takeAlong(tbl, idx_u64, 1);
        defer core.release(tka_u64);
        try testing.expectEqualSlices(u16, &.{ 200, 300 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tka_u64))));

        const upd = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{ 999, 888 }), .uint16, &.{ 2, 1 });
        defer core.release(upd);
        const pta = try ops.putAlong(tbl, idx_u8, upd, 1);
        defer core.release(pta);
        try testing.expectEqualSlices(u16, &.{ 100, 999, 888, 400 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(pta))));
        const pta_neg = try ops.putAlong(tbl, idx_i64_neg, upd, 1);
        defer core.release(pta_neg);
        try testing.expectEqualSlices(u16, &.{ 100, 999, 888, 400 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(pta_neg))));

        // Width-folded concat, cross-dtype copy_into (mixed-dtype concat), pad, zerosOnGpu.
        const cat2 = try ops.concatenate(&.{ a, b }, 0);
        defer core.release(cat2);
        try testing.expectEqualSlices(f32, &.{ 1.5, -2.0, 4.0, 0.5, 2.0, 3.0, -1.0, 0.5 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(cat2))));

        const i16_part = try core.fromHost(std.mem.sliceAsBytes(&[_]i16{ 7, -3 }), .int16, &.{2});
        defer core.release(i16_part);
        const f32_part = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.5, 2.5 }), .float32, &.{2});
        defer core.release(f32_part);
        const cat_mix = try ops.concatenate(&.{ i16_part, f32_part }, 0);
        defer core.release(cat_mix);
        try testing.expectEqualSlices(f32, &.{ 7.0, -3.0, 1.5, 2.5 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(cat_mix))));

        const pad_val = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{42}), .uint16, &.{1});
        defer core.release(pad_val);
        const padded = try ops.pad(tbl, &.{1}, &.{1}, &.{0}, pad_val);
        defer core.release(padded);
        try testing.expectEqualSlices(u16, &.{ 42, 100, 200, 42, 300, 400 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(padded))));

        const zg = try ops.zerosOnGpu(&.{4}, .int64);
        defer core.release(zg);
        try testing.expectEqualSlices(i64, &.{ 0, 0, 0, 0 }, @alignCast(std.mem.bytesAsSlice(i64, try core.hostBytes(zg))));
        const zf = try ops.zerosOnGpu(&.{4}, .float32);
        defer core.release(zf);
        try testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, @alignCast(std.mem.bytesAsSlice(u32, try core.hostBytes(zf))));
        const zb = try ops.zerosOnGpu(&.{4}, .bool_);
        defer core.release(zb);
        try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, try core.hostBytes(zb));
    }

    // (d) archive.bin round-trip specialization with distinct FC_OP and FC_G3 on the SAME Metal functions.
    {
        var picked: [target_keys.len]manifest.Recipe = undefined;
        for (target_keys, 0..) |tk, idx| {
            var found: ?manifest.Recipe = null;
            for (registry.recipes()) |r| {
                if (r.kind == .stock_flags and std.mem.eql(u8, r.key, tk)) {
                    found = r;
                    break;
                }
            }
            picked[idx] = found orelse return error.RecipeNotRecorded;
        }
        const enc = try manifest.encode(testing.allocator, "ops-fc-roundtrip", &picked);
        defer testing.allocator.free(enc);
        var loaded = try manifest.decode(testing.allocator, enc);
        defer loaded.deinit();

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const archive_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/ops_fc_archive.bin", .{dir_buf[0..dir_len]}, 0);

        const added = try cache.writeArchive(testing.io, loaded.recipes, archive_path);
        try testing.expectEqual(target_keys.len, added);

        for (target_keys) |tk| stock.forget(tk);
        const arch = try cache.openArchive(archive_path);
        defer arch.release();
        const report = cache.finish(try cache.startWithArchive(loaded.recipes, 2, arch));
        try testing.expectEqual(target_keys.len, report.made);
        try testing.expectEqual(@as(usize, 0), report.failed);
        try testing.expectEqual(@as(usize, 0), report.archive_missed);

        // Re-execute pairs sharing the exact same Metal function under seal: zero late compiles, distinct exact results.
        const made_before = core.pipelines;
        const late_before = core.pipelines_late;
        const preloaded_before = core.pipelines_preloaded;
        const was_sealed = core.sealed;
        core.sealed = true;
        defer core.sealed = was_sealed;

        const x = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 10.0, 20.0, 30.0, 40.0 }), .float32, &.{4});
        defer core.release(x);
        const y = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1.0, 2.0, 3.0, 4.0 }), .float32, &.{4});
        defer core.release(y);
        const r_add = try ops.binary(.add, x, y);
        defer core.release(r_add);
        const r_sub = try ops.binary(.subtract, x, y);
        defer core.release(r_sub);
        try testing.expectEqualSlices(f32, &.{ 11.0, 22.0, 33.0, 44.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(r_add))));
        try testing.expectEqualSlices(f32, &.{ 9.0, 18.0, 27.0, 36.0 }, @alignCast(std.mem.bytesAsSlice(f32, try core.hostBytes(r_sub))));

        const ri = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ 1, 2, 10, 4 }), .int32, &.{4});
        defer core.release(ri);
        const r_sum = try ops.reduce(.sum, ri, 0, false);
        defer core.release(r_sum);
        const r_max = try ops.reduce(.max, ri, 0, false);
        defer core.release(r_max);
        try testing.expectEqual(@as(i32, 17), @as([]const i32, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(r_sum))))[0]);
        try testing.expectEqual(@as(i32, 10), @as([]const i32, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(r_max))))[0]);

        // Re-execute .g3 (FC_G3=true) vs .i32 (FC_G3=false) sharing sushi_ops_cast_i32_f32, and take i32 vs u8 sharing sushi_ops_take_w2.
        const g3_in = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 10, 20, 30, 40, 50, 60 }), .float32, &.{ 1, 2, 3 });
        defer core.release(g3_in);
        const g3_v = try ops.transpose(g3_in, &.{ 0, 2, 1 });
        defer core.release(g3_v);
        const g3_out = try ops.astype(g3_v, .int32);
        defer core.release(g3_out);
        try testing.expectEqualSlices(i32, &.{ 10, 40, 20, 50, 30, 60 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(g3_out))));

        const d4_in = try core.fromHost(std.mem.sliceAsBytes(&[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }), .float32, &.{ 2, 2, 1, 2 });
        defer core.release(d4_in);
        const d4_v = try ops.transpose(d4_in, &.{ 1, 0, 2, 3 });
        defer core.release(d4_v);
        const d4_out = try ops.astype(d4_v, .int32);
        defer core.release(d4_out);
        try testing.expectEqualSlices(i32, &.{ 1, 2, 5, 6, 3, 4, 7, 8 }, @alignCast(std.mem.bytesAsSlice(i32, try core.hostBytes(d4_out))));

        const tbl2 = try core.fromHost(std.mem.sliceAsBytes(&[_]u16{ 11, 22, 33, 44 }), .uint16, &.{ 2, 2 });
        defer core.release(tbl2);
        const i32_idx = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ -1, 0 }), .int32, &.{2});
        defer core.release(i32_idx);
        const tk_i32 = try ops.take(tbl2, i32_idx, 1);
        defer core.release(tk_i32);
        try testing.expectEqualSlices(u16, &.{ 22, 11, 44, 33 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tk_i32))));

        const u8_idx = try core.fromHost(&[_]u8{ 1, 0 }, .uint8, &.{ 2, 1 });
        defer core.release(u8_idx);
        const tk_u8 = try ops.takeAlong(tbl2, u8_idx, 1);
        defer core.release(tk_u8);
        try testing.expectEqualSlices(u16, &.{ 22, 33 }, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(tk_u8))));

        try testing.expectEqual(made_before, core.pipelines);
        try testing.expectEqual(late_before, core.pipelines_late);
        try testing.expectEqual(preloaded_before + 8, core.pipelines_preloaded);
    }
}

test "stock metallib: EXL3 tg_caps, rg_mid FC defaults, idxSlot int32, and shared fc_filter boundary checks" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const catalog = @import("../metallib_catalog.zig");
    const exl3_mod = @import("metallib_exl3_common.zig");
    const has_nax = device.current().has(.matrix_g17);
    var res: catalog.Resolved = undefined;

    // Collect every resolved PSO check across sections 1..15 and specialize them in parallel so
    // Metal compiles the ~164 AIR -> AGX specializations across cores instead of one at a time.
    const SpecProbe = struct {
        fn_name: [512]u8 = undefined,
        fn_len: usize = 0,
        flags: [catalog.max_fc_bools]metal.Flag = undefined,
        n_flags: usize = 0,
        ints: [catalog.max_fc_ints]metal.IntConstant = undefined,
        n_ints: usize = 0,
        min_threads: usize = 0,

        fn queue(list: *std.ArrayList(@This()), r: *const catalog.Resolved, min_threads: usize) !void {
            var p: @This() = .{ .min_threads = min_threads };
            const name = r.fnName();
            if (name.len >= p.fn_name.len) return error.TensorShape;
            @memcpy(p.fn_name[0..name.len], name);
            p.fn_name[name.len] = 0;
            p.fn_len = name.len;
            for (r.flagSlice(), 0..) |f, i| p.flags[i] = .{ .index = f.index, .value = f.value };
            p.n_flags = r.n_flags;
            for (r.intSlice(), 0..) |c, i| p.ints[i] = .{ .index = c.index, .value = c.value };
            p.n_ints = r.n_ints;
            try list.append(testing.allocator, p);
        }

        fn zname(self: *const @This()) [:0]const u8 {
            return self.fn_name[0..self.fn_len :0];
        }
    };
    var probes: std.ArrayList(SpecProbe) = .empty;
    defer probes.deinit(testing.allocator);
    try probes.ensureTotalCapacity(testing.allocator, 180);

    // 1. tg_caps.topk (32 vs 33) on sushi_exl3_down_reduce.
    const red_ins = [_]catalog.RuntimeInput{
        .{ .name = "inner", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "slots", .dtype = .int32 },
        .{ .name = "sc", .dtype = .float32 },
    };
    const red_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "TOPK", .value = .{ .int = exl3_mod.tg_caps.topk } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_down_reduce", &red_ins, &.{.bfloat16}, &red_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var red_bad = red_ok;
    red_bad[2] = .{ .name = "TOPK", .value = .{ .int = exl3_mod.tg_caps.topk + 1 } };
    try testing.expect(!catalog.resolve("sushi_exl3_down_reduce", &red_ins, &.{.bfloat16}, &red_bad, &res));
    red_bad[2] = .{ .name = "TOPK", .value = .{ .int = 0 } };
    try testing.expect(!catalog.resolve("sushi_exl3_down_reduce", &red_ins, &.{.bfloat16}, &red_bad, &res));

    // 2. tg_caps.topk_fused (31 vs 32) on sushi_exl3_down_reduce_fused_shared.
    const redf_ins = [_]catalog.RuntimeInput{
        .{ .name = "inner", .dtype = .float16 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "sc", .dtype = .float32 },
        .{ .name = "s_inner", .dtype = .float16 },
        .{ .name = "s_svh", .dtype = .float16 },
        .{ .name = "unit", .dtype = .float32 },
    };
    const redf_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ST", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "TOPK", .value = .{ .int = exl3_mod.tg_caps.topk_fused } },
        .{ .name = "S_DOWN_NSPLIT", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_down_reduce_fused_shared", &redf_ins, &.{.bfloat16}, &redf_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var redf_bad = redf_ok;
    redf_bad[4] = .{ .name = "TOPK", .value = .{ .int = exl3_mod.tg_caps.topk_fused + 1 } };
    try testing.expect(!catalog.resolve("sushi_exl3_down_reduce_fused_shared", &redf_ins, &.{.bfloat16}, &redf_bad, &res));

    // 3. tg_caps.experts (512 vs 513) on sushi_exl3_gpu_windows.
    const win_ins = [_]catalog.RuntimeInput{
        .{ .name = "eids", .dtype = .uint32 },
        .{ .name = "order", .dtype = .int32 },
        .{ .name = "count", .dtype = .uint32 },
    };
    const win_ok = [_]catalog.RuntimeTarg{
        .{ .name = "WIN", .value = .{ .int = 32 } },
        .{ .name = "EXPERTS", .value = .{ .int = exl3_mod.tg_caps.experts } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_gpu_windows", &win_ins, &.{ .uint32, .uint32, .uint32 }, &win_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var win_bad = win_ok;
    win_bad[1] = .{ .name = "EXPERTS", .value = .{ .int = exl3_mod.tg_caps.experts + 1 } };
    try testing.expect(!catalog.resolve("sushi_exl3_gpu_windows", &win_ins, &.{ .uint32, .uint32, .uint32 }, &win_bad, &res));

    // 4. tg_caps.pair_prepared (2 * (IDIM / NSPLIT) <= 7680 & KSPAN % 128 == 0) on sushi_exl3_pair_gemv.
    const pg_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "suhg", .dtype = .float16 },
        .{ .name = "suhu", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const pg_ok = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "IDIM", .value = .{ .int = 7680 } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_pair_gemv", &pg_ins, &.{ .float32, .float32 }, &pg_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var pg_t = pg_ok;
    pg_t[2] = .{ .name = "IDIM", .value = .{ .int = 8192 } };
    pg_t[4] = .{ .name = "NSPLIT", .value = .{ .int = 2 } }; // 2 * 4096 = 8192 > 7680
    try testing.expect(!catalog.resolve("sushi_exl3_pair_gemv", &pg_ins, &.{ .float32, .float32 }, &pg_t, &res));
    pg_t[4] = .{ .name = "NSPLIT", .value = .{ .int = 4 } }; // 2 * 2048 = 4096 <= 7680
    try testing.expect(catalog.resolve("sushi_exl3_pair_gemv", &pg_ins, &.{ .float32, .float32 }, &pg_t, &res));
    pg_t[2] = .{ .name = "IDIM", .value = .{ .int = 384 } };
    pg_t[4] = .{ .name = "NSPLIT", .value = .{ .int = 2 } }; // KSPAN = 192 % 128 != 0
    try testing.expect(!catalog.resolve("sushi_exl3_pair_gemv", &pg_ins, &.{ .float32, .float32 }, &pg_t, &res));

    // 5. tg_caps.down_prepared (4096 vs 4224) on sushi_exl3_down_prepared.
    const dp_ins = [_]catalog.RuntimeInput{
        .{ .name = "middle", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const dp_ok = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
        .{ .name = "IDIM", .value = .{ .int = exl3_mod.tg_caps.down_prepared } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_down_prepared", &dp_ins, &.{.float16}, &dp_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var dp_bad = dp_ok;
    dp_bad[2] = .{ .name = "IDIM", .value = .{ .int = exl3_mod.tg_caps.down_prepared + 128 } };
    try testing.expect(!catalog.resolve("sushi_exl3_down_prepared", &dp_ins, &.{.float16}, &dp_bad, &res));

    // 6. tg_caps.clamped_mid_prepared (8192 vs 8320) + int32 slots on sushi_exl3_clamped_middle_down.
    const cmd_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float16 },
        .{ .name = "iu", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },
        .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .int32 },
    };
    const cmd_ok = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "OTPT", .value = .{ .int = 4 } },
        .{ .name = "IDIM", .value = .{ .int = exl3_mod.tg_caps.clamped_mid_prepared } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "CLAMP_LIMIT", .value = .{ .int = 7 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_clamped_middle_down", &cmd_ins, &.{.float16}, &cmd_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var cmd_post = cmd_ok;
    cmd_post[4] = .{ .name = "CLAMP_LIMIT", .value = .{ .int = 256 + 7 } };
    try testing.expect(catalog.resolve("sushi_exl3_clamped_middle_down", &cmd_ins, &.{.float16}, &cmd_post, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var cmd_bad = cmd_ok;
    cmd_bad[2] = .{ .name = "IDIM", .value = .{ .int = exl3_mod.tg_caps.clamped_mid_prepared + 128 } };
    try testing.expect(!catalog.resolve("sushi_exl3_clamped_middle_down", &cmd_ins, &.{.float16}, &cmd_bad, &res));

    // 7. tg_caps.rms_fin (4096 vs 4224), rms_kfin (2048 vs 2176), expand_hc (8 vs 9).
    const rms_ins = [_]catalog.RuntimeInput{
        .{ .name = "part", .dtype = .float32 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32 },
    };
    const rms_ok = [_]catalog.RuntimeTarg{
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ODIM", .value = .{ .int = exl3_mod.tg_caps.rms_fin } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "NORM", .value = .{ .int = exl3_mod.tg_caps.rms_fin } },
        .{ .name = "SB1", .value = .{ .int = exl3_mod.tg_caps.rms_fin } },
        .{ .name = "SB2", .value = .{ .int = exl3_mod.tg_caps.rms_fin } },
        .{ .name = "SB3", .value = .{ .int = exl3_mod.tg_caps.rms_fin } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_rows_finish_rms", &rms_ins, &.{.bfloat16}, &rms_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var rms_bad = rms_ok;
    rms_bad[4] = .{ .name = "NORM", .value = .{ .int = exl3_mod.tg_caps.rms_fin + 128 } };
    try testing.expect(!catalog.resolve("sushi_exl3_rows_finish_rms", &rms_ins, &.{.bfloat16}, &rms_bad, &res));

    const ring_ins = [_]catalog.RuntimeInput{
        .{ .name = "part", .dtype = .float32 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "kw", .dtype = .bfloat16 },
        .{ .name = "freqs", .dtype = .float32 },
        .{ .name = "pos", .dtype = .int32 },
        .{ .name = "ring", .dtype = .bfloat16 },
    };
    const ring_ok = [_]catalog.RuntimeTarg{
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ODIM", .value = .{ .int = 4096 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "NORM", .value = .{ .int = 2048 } },
        .{ .name = "KV_D", .value = .{ .int = exl3_mod.tg_caps.rms_kfin } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 2048 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_rows_finish_rms_ring", &ring_ins, &.{ .bfloat16, .bfloat16 }, &ring_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var ring_bad = ring_ok;
    ring_bad[5] = .{ .name = "KV_D", .value = .{ .int = exl3_mod.tg_caps.rms_kfin + 128 } };
    try testing.expect(!catalog.resolve("sushi_exl3_rows_finish_rms_ring", &ring_ins, &.{ .bfloat16, .bfloat16 }, &ring_bad, &res));

    const exp_ins = [_]catalog.RuntimeInput{
        .{ .name = "part", .dtype = .float32 },
        .{ .name = "svh", .dtype = .float16 },
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "post", .dtype = .float32 },
        .{ .name = "comb", .dtype = .float32 },
    };
    const exp_ok = [_]catalog.RuntimeTarg{
        .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "ODIM", .value = .{ .int = 512 } },
        .{ .name = "NSPLIT", .value = .{ .int = 1 } },
        .{ .name = "HC", .value = .{ .int = exl3_mod.tg_caps.expand_hc } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_rows_finish_expand", &exp_ins, &.{.bfloat16}, &exp_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var exp_bad = exp_ok;
    exp_bad[3] = .{ .name = "HC", .value = .{ .int = exl3_mod.tg_caps.expand_hc + 1 } };
    try testing.expect(!catalog.resolve("sushi_exl3_rows_finish_expand", &exp_ins, &.{.bfloat16}, &exp_bad, &res));

    // 8. Bare sushi_exl3_rg_mid binds FC_I41=0 + accepts int32 slots; negative clamp & _clamp on non-down are refused.
    const rg_mid_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32 },
        .{ .name = "iu", .dtype = .float32 },
        .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },
        .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .int32 },
    };
    const rg_mid_targs = [_]catalog.RuntimeTarg{
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_rg_mid", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    var saw_clamp0 = false;
    for (res.ints[0..res.n_ints]) |fc| {
        if (fc.index == 41 and fc.value == 0) saw_clamp0 = true;
    }
    try testing.expect(saw_clamp0);
    try SpecProbe.queue(&probes, &res, 128);
    try testing.expect(!catalog.resolve("sushi_exl3_rg_mid_clamp-1", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    try testing.expect(catalog.resolve("sushi_exl3_rg_mid_pclamp7", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    var saw_pclamp7 = false;
    for (res.ints[0..res.n_ints]) |fc| {
        if (fc.index == 41 and fc.value == 263) saw_pclamp7 = true;
    }
    try testing.expect(saw_pclamp7);
    try SpecProbe.queue(&probes, &res, 128);
    try testing.expect(!catalog.resolve("sushi_exl3_rg_mid_pclamp0", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    try testing.expect(!catalog.resolve("sushi_exl3_rg_mid_pclamp129", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    try testing.expect(!catalog.resolve("sushi_exl3_rg_mid_pclamp-7", &rg_mid_ins, &.{.float16}, &rg_mid_targs, &res));
    try testing.expect(!catalog.resolve("sushi_exl3_rg_pair_mul1_w15_32x0_64x0_clamp7_tm", &pg_ins, &.{ .float32, .float32 }, &pg_ok, &res));
    try testing.expect(!catalog.resolve("sushi_exl3_rg_pair_mul1_w15_32x0_64x0_pclamp7_tm", &pg_ins, &.{ .float32, .float32 }, &pg_ok, &res));
    try testing.expect(!catalog.resolve("sushi_rg_fold_down_mul1_w15_32x0_64x0_logit", &dp_ins, &.{ .float16, .bfloat16 }, &dp_ok, &res));
    // Post-SiLU `_pclamp7` resolves on rg_down and fz_mid / fz_mid_snax with FC_I41 = 263 (256 + 7).
    const rg_down_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32 },
        .{ .name = "iu", .dtype = .float32 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },
        .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const rg_down_targs = [_]catalog.RuntimeTarg{
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
        .{ .name = "OTPT", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_rg_down_pair1_w16_32x0_pclamp7_tm", &rg_down_ins, &.{.float16}, &rg_down_targs, &res));
    var saw_down_pclamp7 = false;
    for (res.ints[0..res.n_ints]) |fc| {
        if (fc.index == 41 and fc.value == 263) saw_down_pclamp7 = true;
    }
    try testing.expect(saw_down_pclamp7);
    try SpecProbe.queue(&probes, &res, 128);
    const fz_mid_p_ins = [_]catalog.RuntimeInput{
        .{ .name = "ig", .dtype = .float32 },
        .{ .name = "iu", .dtype = .float32 },
        .{ .name = "svhg", .dtype = .float16 },
        .{ .name = "svhu", .dtype = .float16 },
        .{ .name = "suhd", .dtype = .float16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "s_ig", .dtype = .float16 },
        .{ .name = "s_iu", .dtype = .float16 },
        .{ .name = "s_svhg", .dtype = .float16 },
        .{ .name = "s_svhu", .dtype = .float16 },
        .{ .name = "s_suhd", .dtype = .float16 },
        .{ .name = "s_slots", .dtype = .uint32 },
    };
    const fz_mid_p_targs = [_]catalog.RuntimeTarg{
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "S_ODIM", .value = .{ .int = 256 } },
        .{ .name = "S_CLAMP_LIMIT", .value = .{ .int = 263 } },
        .{ .name = "FZ_AX", .value = .{ .int = 2 } },
        .{ .name = "FZ_AY", .value = .{ .int = 8 } },
        .{ .name = "FZ_BX", .value = .{ .int = 2 } },
        .{ .name = "FZ_BY", .value = .{ .int = 1 } },
        .{ .name = "FZ_NA", .value = .{ .int = 16 } },
        .{ .name = "FZ_NB", .value = .{ .int = 2 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_fz_mid_pair1_w16_sspec1_w15_n80_t37f72431_pclamp7_tm", &fz_mid_p_ins, &.{ .float16, .float16 }, &fz_mid_p_targs, &res));
    var saw_fz_pclamp7 = false;
    for (res.ints[0..res.n_ints]) |fc| {
        if (fc.index == 41 and fc.value == 263) saw_fz_pclamp7 = true;
    }
    try testing.expect(saw_fz_pclamp7);
    try SpecProbe.queue(&probes, &res, 32);
    var fz_mid_psnax_ins = fz_mid_p_ins;
    fz_mid_psnax_ins[6].dtype = .float32;
    fz_mid_psnax_ins[7].dtype = .float32;
    const fz_mid_psnax_targs = [_]catalog.RuntimeTarg{
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "S_IDIM", .value = .{ .int = 256 } },
        .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
        .{ .name = "FZ_AX", .value = .{ .int = 2 } },
        .{ .name = "FZ_AY", .value = .{ .int = 24 } },
        .{ .name = "FZ_BX", .value = .{ .int = 2 } },
        .{ .name = "FZ_BY", .value = .{ .int = 4 } },
        .{ .name = "FZ_NA", .value = .{ .int = 48 } },
        .{ .name = "FZ_NB", .value = .{ .int = 8 } },
        .{ .name = "FZ_B_FIRST", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_fz_mid_pair1_w16_sspec1_w15_n80_t37f72431_pclamp7_snax_tm", &fz_mid_psnax_ins, &.{ .float16, .float16 }, &fz_mid_psnax_targs, &res));
    var saw_fz_snax_pclamp7 = false;
    for (res.ints[0..res.n_ints]) |fc| {
        if (fc.index == 41 and fc.value == 263) saw_fz_snax_pclamp7 = true;
    }
    try testing.expect(saw_fz_snax_pclamp7);
    try SpecProbe.queue(&probes, &res, 32);

    // 9. sushi_exl3_k4_gemm_sorted accepts int32 eids via idxSlot.
    const gs_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "eids", .dtype = .int32 },
        .{ .name = "wstarts", .dtype = .uint32 },
        .{ .name = "wnlive", .dtype = .uint32 },
    };
    const gs_targs = [_]catalog.RuntimeTarg{
        .{ .name = "NHW", .value = .{ .int = 64 } },
        .{ .name = "IDIM", .value = .{ .int = 256 } },
        .{ .name = "ODIM", .value = .{ .int = 256 } },
        .{ .name = "WIN", .value = .{ .int = 32 } },
    };
    try testing.expect(catalog.resolve("sushi_exl3_k4_gemm_sorted", &gs_ins, &.{.float16}, &gs_targs, &res));
    try SpecProbe.queue(&probes, &res, 128);

    // 10. sushi_exl3_rows_nax_thru_counted_rms enforces ROWS * CHUNK <= 4096 and ODIM <= 4096.
    if (has_nax) {
        const cnt_rms_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .float32 },
            .{ .name = "trellis", .dtype = .uint16 },
            .{ .name = "suh", .dtype = .float16 },
            .{ .name = "svh", .dtype = .float16 },
            .{ .name = "w", .dtype = .bfloat16 },
            .{ .name = "eps", .dtype = .float32 },
        };
        const cnt_rms_ok = [_]catalog.RuntimeTarg{
            .{ .name = "NHW", .value = .{ .int = 64 } },
            .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "KPH", .value = .{ .int = 1 } },
            .{ .name = "UNR", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 1024 } },
            .{ .name = "ODIM", .value = .{ .int = 4096 } },
            .{ .name = "ROWS", .value = .{ .int = 8 } },
            .{ .name = "GROUPS", .value = .{ .int = 1 } },
            .{ .name = "TGRP", .value = .{ .int = 4 } },
            .{ .name = "NSPLIT", .value = .{ .int = 4 } },
            .{ .name = "CHUNK", .value = .{ .int = 512 } }, // 8 * 512 == 4096
            .{ .name = "FOLD", .value = .{ .int = 0 } },
            .{ .name = "R32", .value = .{ .int = 1 } },
            .{ .name = "SW", .value = .{ .int = 1 } },
            .{ .name = "SB1", .value = .{ .int = 4096 } },
            .{ .name = "SB2", .value = .{ .int = 4096 } },
            .{ .name = "SB3", .value = .{ .int = 4096 } },
        };
        try testing.expect(catalog.resolve("sushi_exl3_rows_nax_thru_counted_rms", &cnt_rms_ins, &.{ .float32, .float32, .uint32 }, &cnt_rms_ok, &res));
        try SpecProbe.queue(&probes, &res, 128);
        var cnt_rms_bad = cnt_rms_ok;
        cnt_rms_bad[10] = .{ .name = "CHUNK", .value = .{ .int = 640 } }; // 8 * 640 = 5120 > 4096
        try testing.expect(!catalog.resolve("sushi_exl3_rows_nax_thru_counted_rms", &cnt_rms_ins, &.{ .float32, .float32, .uint32 }, &cnt_rms_bad, &res));
        cnt_rms_bad = cnt_rms_ok;
        cnt_rms_bad[5] = .{ .name = "ODIM", .value = .{ .int = 4224 } }; // > 4096
        try testing.expect(!catalog.resolve("sushi_exl3_rows_nax_thru_counted_rms", &cnt_rms_ins, &.{ .float32, .float32, .uint32 }, &cnt_rms_bad, &res));
    }

    // 11. sushi_group_splitk_accum resolves and compiles PSO for all float output dtypes (f32/f16/bf16).
    const gacc_ins = [_]catalog.RuntimeInput{.{ .name = "parts", .dtype = .float32 }};
    for ([_]@import("metallib_spec.zig").Dtype{ .float32, .float16, .bfloat16 }) |dt| {
        const gacc_targs = [_]catalog.RuntimeTarg{
            .{ .name = "PARTS", .value = .{ .int = 4 } },
            .{ .name = "MN", .value = .{ .int = 256 } },
            .{ .name = "OUT_T", .value = .{ .dtype = dt } },
        };
        try testing.expect(catalog.resolve("sushi_group_splitk_accum", &gacc_ins, &.{dt}, &gacc_targs, &res));
        try SpecProbe.queue(&probes, &res, 128);
    }

    // 12. Shared fc_filter guards: vqmm_ks K_PARTS <= 8, vqmm_nax BITS in {3,4,5,6,8} & KCONST%GS==0, and non-panicking invalid BITS/NPT.
    const vq_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w_q", .dtype = .uint32 },
        .{ .name = "scales", .dtype = .bfloat16 },
        .{ .name = "biases", .dtype = .bfloat16 },
        .{ .name = "K_size", .dtype = .int32, .scalar = true },
        .{ .name = "N_size", .dtype = .int32, .scalar = true },
    };
    const vq_ok = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 4 } },
        .{ .name = "K_PARTS", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("sushi_vqmm_ks_m2_n4", &vq_ins, &.{.bfloat16}, &vq_ok, &res));
    try SpecProbe.queue(&probes, &res, 128);
    var vq_bad = vq_ok;
    vq_bad[3] = .{ .name = "K_PARTS", .value = .{ .int = 9 } };
    try testing.expect(!catalog.resolve("sushi_vqmm_ks_m2_n4", &vq_ins, &.{.bfloat16}, &vq_bad, &res));
    vq_bad = vq_ok;
    vq_bad[2] = .{ .name = "BITS", .value = .{ .int = 3 } };
    try testing.expect(!catalog.resolve("sushi_vqmm_ks_m2_n4", &vq_ins, &.{.bfloat16}, &vq_bad, &res));

    if (has_nax) {
        const vn_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = .bfloat16 },
            .{ .name = "w_q", .dtype = .uint32 },
            .{ .name = "scales", .dtype = .bfloat16 },
            .{ .name = "biases", .dtype = .bfloat16 },
            .{ .name = "N_size", .dtype = .int32, .scalar = true },
        };
        for ([_]i32{ 3, 4, 5, 6, 8 }) |bits| {
            const vn_ok = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = 64 } },
                .{ .name = "BITS", .value = .{ .int = bits } },
                .{ .name = "KCONST", .value = .{ .int = 256 } },
            };
            try testing.expect(catalog.resolve("sushi_vqmm_nax_m16", &vn_ins, &.{.bfloat16}, &vn_ok, &res));
        }
        for ([_][3]i32{ .{ 64, 2, 256 }, .{ 64, 4, 200 }, .{ 0, 4, 256 } }) |bad| {
            const vn_bad = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "GS", .value = .{ .int = bad[0] } },
                .{ .name = "BITS", .value = .{ .int = bad[1] } },
                .{ .name = "KCONST", .value = .{ .int = bad[2] } },
            };
            try testing.expect(!catalog.resolve("sushi_vqmm_nax_m16", &vn_ins, &.{.bfloat16}, &vn_bad, &res));
        }
    }

    // Invalid BITS=0 and NPT=0 must return false cleanly without panicking in ReleaseSafe.
    const gq_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "w_q", .dtype = .uint32 },
        .{ .name = "scales", .dtype = .bfloat16 },
        .{ .name = "biases", .dtype = .bfloat16 },
        .{ .name = "inds", .dtype = .uint32 },
        .{ .name = "scores", .dtype = .bfloat16 },
        .{ .name = "K_size", .dtype = .int32, .scalar = true },
        .{ .name = "N_size", .dtype = .int32, .scalar = true },
    };
    const gq_bad0 = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "GS", .value = .{ .int = 64 } },
        .{ .name = "BITS", .value = .{ .int = 0 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "ROWS", .value = .{ .int = 4 } },
        .{ .name = "LPR", .value = .{ .int = 8 } },
        .{ .name = "KP", .value = .{ .int = 256 } },
    };
    try testing.expect(!catalog.resolve("sushi_moe_gather_qmv_downred", &gq_ins, &.{.bfloat16}, &gq_bad0, &res));

    const bdr_ins = [_]catalog.RuntimeInput{
        .{ .name = "h", .dtype = .bfloat16 },
        .{ .name = "down", .dtype = .bfloat16 },
        .{ .name = "slots", .dtype = .int32 },
        .{ .name = "weights", .dtype = .float32 },
    };
    const bdr_bad0 = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "TOPK", .value = .{ .int = 8 } },
        .{ .name = "NDIM", .value = .{ .int = 2560 } },
        .{ .name = "KDIM", .value = .{ .int = 640 } },
        .{ .name = "LPR", .value = .{ .int = 8 } },
        .{ .name = "NPT", .value = .{ .int = 0 } },
        .{ .name = "SSG", .value = .{ .int = 4 } },
        .{ .name = "STAGE", .value = .{ .int = 1 } },
    };
    try testing.expect(!catalog.resolve("sushi_expert_bf16_down_reduce", &bdr_ins, &.{.bfloat16}, &bdr_bad0, &res));

    // 13. Track I2 affine INT8 NAX kernels resolve and compile PSOs across bf16/f16, 4/5/6/8-bit, gs=64/128, and ALIGNED_N.
    const goff_ins = [_]catalog.RuntimeInput{
        .{ .name = "indices", .dtype = .uint32 },
        .{ .name = "M_size", .dtype = .int32, .scalar = true },
        .{ .name = "E_size", .dtype = .int32, .scalar = true },
    };
    try testing.expect(catalog.resolve("sushi_affine_gather_offsets", &goff_ins, &.{.int32}, &.{}, &res));
    try SpecProbe.queue(&probes, &res, 128);
    for ([_]@import("metallib_spec.zig").Dtype{ .bfloat16, .float16 }) |dt| {
        const q_ins = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = dt }};
        var q_res128: catalog.Resolved = undefined;
        const q_targs64 = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "GS", .value = .{ .int = 64 } },
        };
        const q_targs128 = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "GS", .value = .{ .int = 128 } },
        };
        const q_bad_gs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "GS", .value = .{ .int = 32 } },
        };
        try testing.expect(catalog.resolve("sushi_affine_int8_quant", &q_ins, &.{ .int8, .float32 }, &q_targs64, &res));
        try SpecProbe.queue(&probes, &res, 256);
        try testing.expect(catalog.resolve("sushi_affine_int8_quant", &q_ins, &.{ .int8, .float32 }, &q_targs128, &q_res128));
        try SpecProbe.queue(&probes, &q_res128, 256);
        try testing.expect(!std.mem.eql(u8, res.hashKey(), q_res128.hashKey()));
        try testing.expect(!catalog.resolve("sushi_affine_int8_quant", &q_ins, &.{ .int8, .float32 }, &q_bad_gs, &res));

        if (has_nax) {
            const qmm_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint32 },
                .{ .name = "scales", .dtype = dt },
                .{ .name = "biases", .dtype = dt },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
            };
            const gqmm_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint32 },
                .{ .name = "scales", .dtype = dt },
                .{ .name = "biases", .dtype = dt },
                .{ .name = "offsets", .dtype = .int32 },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
                .{ .name = "E_size", .dtype = .int32, .scalar = true },
            };
            var res128: catalog.Resolved = undefined;
            for ([_]i32{ 4, 5, 6, 8 }) |bits| {
                for ([_]bool{ false, true }) |aligned_n| {
                    const targs64 = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BITS", .value = .{ .int = bits } },
                        .{ .name = "GS", .value = .{ .int = 64 } },
                        .{ .name = "ALIGNED_N", .value = .{ .boolean = aligned_n } },
                    };
                    const targs128 = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BITS", .value = .{ .int = bits } },
                        .{ .name = "GS", .value = .{ .int = 128 } },
                        .{ .name = "ALIGNED_N", .value = .{ .boolean = aligned_n } },
                    };
                    try testing.expect(catalog.resolve("sushi_affine_int8_qmm_nax", &qmm_ins, &.{dt}, &targs64, &res));
                    try SpecProbe.queue(&probes, &res, 128);
                    try testing.expect(catalog.resolve("sushi_affine_int8_qmm_nax", &qmm_ins, &.{dt}, &targs128, &res128));
                    try SpecProbe.queue(&probes, &res128, 128);
                    try testing.expect(!std.mem.eql(u8, res.hashKey(), res128.hashKey()));

                    try testing.expect(catalog.resolve("sushi_affine_int8_gather_qmm_nax", &gqmm_ins, &.{dt}, &targs64, &res));
                    try SpecProbe.queue(&probes, &res, 128);
                    try testing.expect(catalog.resolve("sushi_affine_int8_gather_qmm_nax", &gqmm_ins, &.{dt}, &targs128, &res128));
                    try SpecProbe.queue(&probes, &res128, 128);
                    try testing.expect(!std.mem.eql(u8, res.hashKey(), res128.hashKey()));
                }
            }
            const bad_gs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "BITS", .value = .{ .int = 5 } },
                .{ .name = "GS", .value = .{ .int = 32 } },
                .{ .name = "ALIGNED_N", .value = .{ .boolean = true } },
            };
            try testing.expect(!catalog.resolve("sushi_affine_int8_qmm_nax", &qmm_ins, &.{dt}, &bad_gs, &res));
            try testing.expect(!catalog.resolve("sushi_affine_int8_gather_qmm_nax", &gqmm_ins, &.{dt}, &bad_gs, &res));
        }
    }

    // Archive.bin round-trip under core.sealed = true for a GS=64 vs GS=128 pair on sushi_affine_int8_qmm_nax.
    if (has_nax) {
        const cache = @import("pipeline_cache.zig");
        const qmm_ins = [_]catalog.RuntimeInput{
            .{ .name = "xq", .dtype = .int8 },
            .{ .name = "xs", .dtype = .float32 },
            .{ .name = "w", .dtype = .uint32 },
            .{ .name = "scales", .dtype = .bfloat16 },
            .{ .name = "biases", .dtype = .bfloat16 },
            .{ .name = "M_size", .dtype = .int32, .scalar = true },
        };
        var pair: [2]catalog.Resolved = undefined;
        var keys_buf: [2][512]u8 = undefined;
        var key_lens: [2]usize = undefined;
        var recipes: [2]manifest.Recipe = undefined;
        for ([_]i32{ 64, 128 }, 0..) |gs, idx| {
            const targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
                .{ .name = "BITS", .value = .{ .int = 5 } },
                .{ .name = "GS", .value = .{ .int = gs } },
                .{ .name = "ALIGNED_N", .value = .{ .boolean = true } },
            };
            try testing.expect(catalog.resolve("sushi_affine_int8_qmm_nax", &qmm_ins, &.{.bfloat16}, &targs, &pair[idx]));
            const hk = pair[idx].hashKey();
            @memcpy(keys_buf[idx][0..hk.len], hk);
            key_lens[idx] = hk.len;
            stock.forget(keys_buf[idx][0..key_lens[idx]]);

            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (pair[idx].flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints_fc: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (pair[idx].intSlice(), 0..) |c, i| ints_fc[i] = .{ .index = c.index, .value = c.value };
            _ = try stock.kernelConstantsMade(pair[idx].fnName(), keys_buf[idx][0..key_lens[idx]], flags[0..pair[idx].n_flags], ints_fc[0..pair[idx].n_ints]);

            recipes[idx] = for (registry.recipes()) |r| {
                if (r.kind == .stock_flags and std.mem.eql(u8, r.key, keys_buf[idx][0..key_lens[idx]])) break r;
            } else return error.RecipeNotRecorded;
        }
        try testing.expect(!std.mem.eql(u8, keys_buf[0][0..key_lens[0]], keys_buf[1][0..key_lens[1]]));

        const enc = try manifest.encode(testing.allocator, "int8-nax-gs-pair", &recipes);
        defer testing.allocator.free(enc);
        var loaded = try manifest.decode(testing.allocator, enc);
        defer loaded.deinit();

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const archive_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/int8_gs_archive.bin", .{dir_buf[0..dir_len]}, 0);

        try testing.expectEqual(@as(usize, 2), try cache.writeArchive(testing.io, loaded.recipes, archive_path));
        for (0..2) |idx| stock.forget(keys_buf[idx][0..key_lens[idx]]);

        const arch = try cache.openArchive(archive_path);
        defer arch.release();
        const report = cache.finish(try cache.startWithArchive(loaded.recipes, 2, arch));
        try testing.expectEqual(@as(usize, 2), report.made);
        try testing.expectEqual(@as(usize, 0), report.failed);
        try testing.expectEqual(@as(usize, 0), report.archive_missed);

        const made_before = core.pipelines;
        const late_before = core.pipelines_late;
        const preloaded_before = core.pipelines_preloaded;
        const was_sealed = core.sealed;
        core.sealed = true;
        defer core.sealed = was_sealed;

        for (0..2) |idx| {
            var flags: [catalog.max_fc_bools]metal.Flag = undefined;
            for (pair[idx].flagSlice(), 0..) |f, i| flags[i] = .{ .index = f.index, .value = f.value };
            var ints_fc: [catalog.max_fc_ints]metal.IntConstant = undefined;
            for (pair[idx].intSlice(), 0..) |c, i| ints_fc[i] = .{ .index = c.index, .value = c.value };
            _ = try stock.kernelConstantsMade(pair[idx].fnName(), keys_buf[idx][0..key_lens[idx]], flags[0..pair[idx].n_flags], ints_fc[0..pair[idx].n_ints]);
        }
        try testing.expectEqual(made_before, core.pipelines);
        try testing.expectEqual(late_before, core.pipelines_late);
        try testing.expectEqual(preloaded_before + 2, core.pipelines_preloaded);
    }

    // 14. Track I3 fp8_block & mxfp8 INT8 NAX kernels resolve and compile PSOs across bf16/f16 and ALIGNED_N.
    try testing.expect(catalog.resolve("sushi_fp8_gather_offsets", &goff_ins, &.{.int32}, &.{}, &res));
    try SpecProbe.queue(&probes, &res, 128);
    for ([_]@import("metallib_spec.zig").Dtype{ .bfloat16, .float16 }) |dt| {
        const fq_ins = [_]catalog.RuntimeInput{.{ .name = "x", .dtype = dt }};
        for ([_]i32{ 32, 128 }) |gs| {
            const fq_targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "GS", .value = .{ .int = gs } },
            };
            try testing.expect(catalog.resolve("sushi_fp8_int8_quant", &fq_ins, &.{ .int8, .float32 }, &fq_targs, &res));
            try SpecProbe.queue(&probes, &res, 256);
        }

        if (has_nax) {
            const bq_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint8 },
                .{ .name = "scales", .dtype = .float32 },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
            };
            const bgq_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint8 },
                .{ .name = "scales", .dtype = .float32 },
                .{ .name = "offsets", .dtype = .int32 },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
                .{ .name = "E_size", .dtype = .int32, .scalar = true },
            };
            const mq_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint32 },
                .{ .name = "scales", .dtype = .uint8 },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
            };
            const mgq_ins = [_]catalog.RuntimeInput{
                .{ .name = "xq", .dtype = .int8 },
                .{ .name = "xs", .dtype = .float32 },
                .{ .name = "w", .dtype = .uint32 },
                .{ .name = "scales", .dtype = .uint8 },
                .{ .name = "offsets", .dtype = .int32 },
                .{ .name = "M_size", .dtype = .int32, .scalar = true },
                .{ .name = "E_size", .dtype = .int32, .scalar = true },
            };
            for ([_]i32{ 64, 128 }) |bm| {
                const min_threads: usize = if (bm == 128) 256 else 128;
                for ([_]bool{ false, true }) |aligned_n| {
                    const targs = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BM", .value = .{ .int = bm } },
                        .{ .name = "ALIGNED_N", .value = .{ .boolean = aligned_n } },
                    };
                    try testing.expect(catalog.resolve("sushi_fp8_block_int8_qmm_nax", &bq_ins, &.{dt}, &targs, &res));
                    try SpecProbe.queue(&probes, &res, min_threads);
                    try testing.expect(catalog.resolve("sushi_fp8_block_int8_gather_qmm_nax", &bgq_ins, &.{dt}, &targs, &res));
                    try SpecProbe.queue(&probes, &res, min_threads);
                    try testing.expect(catalog.resolve("sushi_mxfp8_int8_qmm_nax", &mq_ins, &.{dt}, &targs, &res));
                    try SpecProbe.queue(&probes, &res, min_threads);
                    try testing.expect(catalog.resolve("sushi_mxfp8_int8_gather_qmm_nax", &mgq_ins, &.{dt}, &targs, &res));
                    try SpecProbe.queue(&probes, &res, min_threads);

                    const targs3 = [_]catalog.RuntimeTarg{
                        .{ .name = "T", .value = .{ .dtype = dt } },
                        .{ .name = "BM", .value = .{ .int = bm } },
                        .{ .name = "ALIGNED_N", .value = .{ .boolean = aligned_n } },
                        .{ .name = "TP", .value = .{ .int = 4 } },
                        .{ .name = "P0", .value = .{ .int = 128 } },
                        .{ .name = "P1", .value = .{ .int = 64 } },
                        .{ .name = "P2", .value = .{ .int = 64 } },
                        .{ .name = "BPR", .value = .{ .int = 2 } },
                        .{ .name = "VSB", .value = .{ .int = 0x3f800000 } },
                    };
                    try testing.expect(catalog.resolve("sushi_fp8_block_int8_qmm3_nax", &bq_ins, &.{ dt, dt, dt }, &targs3, &res));
                    try SpecProbe.queue(&probes, &res, min_threads);
                }
            }
        }
    }

    // 15. Wave-3 fused Producer -> int8 quantization kernels resolve and compile PSOs across bf16/f16, GS, and CLAMP.
    for ([_]@import("metallib_spec.zig").Dtype{ .bfloat16, .float16 }) |dt| {
        const sw_ins = [_]catalog.RuntimeInput{
            .{ .name = "gate", .dtype = dt },
            .{ .name = "up", .dtype = dt },
            .{ .name = "sigtab", .dtype = dt },
            .{ .name = "limit", .dtype = .float32, .scalar = true },
        };
        const rn_ins = [_]catalog.RuntimeInput{
            .{ .name = "x", .dtype = dt },
            .{ .name = "w", .dtype = dt },
            .{ .name = "eps", .dtype = .float32, .scalar = true },
        };
        const arn_ins = [_]catalog.RuntimeInput{
            .{ .name = "a", .dtype = dt },
            .{ .name = "b", .dtype = dt },
            .{ .name = "w", .dtype = dt },
            .{ .name = "eps", .dtype = .float32, .scalar = true },
        };
        for ([_]i32{ 64, 128 }) |gs| {
            const rn_targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "GS", .value = .{ .int = gs } },
            };
            try testing.expect(catalog.resolve("sushi_affine_rmsnorm_int8_quant", &rn_ins, &.{ .int8, .float32 }, &rn_targs, &res));
            try SpecProbe.queue(&probes, &res, 512);
            try testing.expect(catalog.resolve("sushi_affine_add_rmsnorm_int8_quant", &arn_ins, &.{ dt, .int8, .float32 }, &rn_targs, &res));
            try SpecProbe.queue(&probes, &res, 512);
            for ([_]bool{ false, true }) |clamp| {
                const sw_targs = [_]catalog.RuntimeTarg{
                    .{ .name = "T", .value = .{ .dtype = dt } },
                    .{ .name = "GS", .value = .{ .int = gs } },
                    .{ .name = "CLAMP", .value = .{ .boolean = clamp } },
                };
                try testing.expect(catalog.resolve("sushi_affine_swiglu_int8_quant", &sw_ins, &.{ .int8, .float32 }, &sw_targs, &res));
                try SpecProbe.queue(&probes, &res, 256);
            }
        }
        const bad_aff_targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "GS", .value = .{ .int = 32 } },
        };
        try testing.expect(!catalog.resolve("sushi_affine_rmsnorm_int8_quant", &rn_ins, &.{ .int8, .float32 }, &bad_aff_targs, &res));

        for ([_]i32{ 32, 128 }) |gs| {
            const rn_targs = [_]catalog.RuntimeTarg{
                .{ .name = "T", .value = .{ .dtype = dt } },
                .{ .name = "GS", .value = .{ .int = gs } },
            };
            try testing.expect(catalog.resolve("sushi_fp8_rmsnorm_int8_quant", &rn_ins, &.{ .int8, .float32 }, &rn_targs, &res));
            try SpecProbe.queue(&probes, &res, 512);
            try testing.expect(catalog.resolve("sushi_fp8_add_rmsnorm_int8_quant", &arn_ins, &.{ dt, .int8, .float32 }, &rn_targs, &res));
            try SpecProbe.queue(&probes, &res, 512);
            for ([_]bool{ false, true }) |clamp| {
                const sw_targs = [_]catalog.RuntimeTarg{
                    .{ .name = "T", .value = .{ .dtype = dt } },
                    .{ .name = "GS", .value = .{ .int = gs } },
                    .{ .name = "CLAMP", .value = .{ .boolean = clamp } },
                };
                try testing.expect(catalog.resolve("sushi_fp8_swiglu_int8_quant", &sw_ins, &.{ .int8, .float32 }, &sw_targs, &res));
                try SpecProbe.queue(&probes, &res, 256);
            }
        }
        const bad_fp8_targs = [_]catalog.RuntimeTarg{
            .{ .name = "T", .value = .{ .dtype = dt } },
            .{ .name = "GS", .value = .{ .int = 64 } },
        };
        try testing.expect(!catalog.resolve("sushi_fp8_rmsnorm_int8_quant", &rn_ins, &.{ .int8, .float32 }, &bad_fp8_targs, &res));
    }

    const Ctx = struct {
        dev: *const metal.Device,
        mlib: metal.Library,
        items: []const SpecProbe,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(usize) = .init(0),
        first_bad: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
        first_tg: std.atomic.Value(usize) = .init(0),

        fn run(self: *@This()) void {
            while (true) {
                const i = self.next.fetchAdd(1, .monotonic);
                if (i >= self.items.len) return;
                const pr = &self.items[i];
                const p = self.dev.pipelineOfConstants(self.mlib, pr.zname(), pr.flags[0..pr.n_flags], pr.ints[0..pr.n_ints]) catch {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    _ = self.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic);
                    continue;
                };
                defer p.release();
                if (p.max_threads < pr.min_threads) {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    if (self.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic) == null) {
                        self.first_tg.store(p.max_threads, .release);
                    }
                }
            }
        }
    };

    var ctx: Ctx = .{ .dev = dev, .mlib = l, .items = probes.items };
    const n_workers: usize = @min(std.Thread.getCpuCount() catch 8, 16);
    var workers: [16]std.Thread = undefined;
    var started: usize = 0;
    for (workers[0..n_workers]) |*w| {
        w.* = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
        started += 1;
    }
    if (started == 0) Ctx.run(&ctx);
    for (workers[0..started]) |w| w.join();
    if (ctx.failed.load(.acquire) != 0) {
        const bad_idx = ctx.first_bad.load(.acquire);
        const bad = &probes.items[bad_idx];
        std.debug.print("stock metallib probe failed ({d}/{d}): {s} got max_threads={d} want>={d}\n", .{
            ctx.failed.load(.acquire), probes.items.len, bad.zname(), ctx.first_tg.load(.acquire), bad.min_threads,
        });
        return error.StockMetallibProbeFailed;
    }
}

test "stock metallib: affine FC PSO occupancy across all 1296 specializations and archive.bin round-trip" {
    try @import("../mlx.zig").requireGpu();
    const cache = @import("pipeline_cache.zig");
    const quantized = @import("quantized.zig");
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const has_nax = (try matmul.gpu()).nax;

    // (a) Specialize EVERY affine FC PSO across all dtypes, groups, bits, alignments, nv, d, and bm,
    //     and assert max_threads == 1024 (zero occupancy regression vs baseline).
    {
        const Probe = struct {
            fn_name: [96]u8 = undefined,
            fn_len: usize = 0,
            flags: [2]metal.Flag = undefined,
            n_flags: usize = 0,
            ints: [3]metal.IntConstant = undefined,
            n_ints: usize = 0,

            fn make(fn_name: []const u8, flags: []const metal.Flag, ints: []const metal.IntConstant) !@This() {
                var p: @This() = .{};
                if (fn_name.len >= p.fn_name.len) return error.TensorShape;
                @memcpy(p.fn_name[0..fn_name.len], fn_name);
                p.fn_name[fn_name.len] = 0;
                p.fn_len = fn_name.len;
                @memcpy(p.flags[0..flags.len], flags);
                p.n_flags = flags.len;
                @memcpy(p.ints[0..ints.len], ints);
                p.n_ints = ints.len;
                return p;
            }

            fn zname(self: *const @This()) [:0]const u8 {
                return self.fn_name[0..self.fn_len :0];
            }
        };

        var probes: std.ArrayList(Probe) = .empty;
        defer probes.deinit(testing.allocator);
        try probes.ensureTotalCapacity(testing.allocator, 1296);

        const groups = [_]i32{ 32, 64, 128 };
        const all_bits = [_]i32{ 2, 3, 4, 5, 6, 8 };
        const pow2_bits = [_]i32{ 2, 4, 8 };
        const all_cts = [_][]const u8{ "float", "float16_t", "bfloat16_t" };
        const half_cts = [_][]const u8{ "float16_t", "bfloat16_t" };
        var nb: [96]u8 = undefined;

        for (all_cts) |ct| for (groups) |gs| for (all_bits) |bits| {
            const gb = [_]metal.IntConstant{
                .{ .index = stock.affine_fc_group, .value = gs },
                .{ .index = stock.affine_fc_bits, .value = bits },
            };
            try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_quantize_fc_{s}", .{ct}), &.{}, &gb));
            try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_dequantize_fc_{s}", .{ct}), &.{}, &gb));
        };

        for (half_cts) |ct| for (groups) |gs| {
            for (all_bits) |bits| {
                const gb = [_]metal.IntConstant{
                    .{ .index = stock.affine_fc_group, .value = gs },
                    .{ .index = stock.affine_fc_bits, .value = bits },
                };
                for ([_][]const u8{ "qmv_fast", "qmv", "gather_qmv_fast", "gather_qmv" }) |stem| {
                    try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_{s}_fc_{s}", .{ stem, ct }), &.{}, &gb));
                }
                for ([_]i32{ 2, 3, 4, 5 }) |nv| {
                    const gbn = [_]metal.IntConstant{
                        .{ .index = stock.affine_fc_group, .value = gs },
                        .{ .index = stock.affine_fc_bits, .value = bits },
                        .{ .index = stock.affine_fc_nv, .value = nv },
                    };
                    try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmv_wide_fc_{s}_kl_8", .{ct}), &.{}, &gbn));
                }
                for ([_]bool{ false, true }) |al| {
                    const fl = [_]metal.Flag{.{ .index = stock.affine_fc_aligned, .value = al }};
                    try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmm_t_fc_{s}", .{ct}), &fl, &gb));
                    try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmm_t_splitk_fc_{s}", .{ct}), &fl, &gb));
                    if (has_nax) {
                        for ([_]usize{ 32, 64 }) |bm| {
                            try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmm_t_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm }), &fl, &gb));
                            try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmm_t_splitk_nax_fc_{s}_bm{d}_bn64_bk64_wm2_wn2", .{ ct, bm }), &fl, &gb));
                        }
                    }
                }
                for ([_]bool{ false, true }) |al_n| for ([_]bool{ false, true }) |al_k| {
                    const fl = [_]metal.Flag{
                        .{ .index = stock.affine_fc_align_n, .value = al_n },
                        .{ .index = stock.affine_fc_align_k, .value = al_k },
                    };
                    try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_gather_qmm_rhs_fc_nt_{s}_bm_16_bn_32_bk_32_wm_1_wn_2", .{ct}), &fl, &gb));
                    if (has_nax) for ([_]usize{ 32, 64 }) |bm| {
                        try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_gather_qmm_rhs_nax_fc_nt_{s}_bm_{d}_bn_64_bk_64_wm_2_wn_2", .{ ct, bm }), &fl, &gb));
                    };
                };
            }
            for (pow2_bits) |bits| for ([_]i32{ 64, 128 }) |d| {
                const gbd = [_]metal.IntConstant{
                    .{ .index = stock.affine_fc_group, .value = gs },
                    .{ .index = stock.affine_fc_bits, .value = bits },
                    .{ .index = stock.affine_fc_d, .value = d },
                };
                try probes.append(testing.allocator, try Probe.make(try stock.named(&nb, "affine_qmv_quad_fc_{s}", .{ct}), &.{}, &gbd));
            };
        };

        const expected_total: usize = if (has_nax) 1296 else 720;
        try testing.expectEqual(expected_total, probes.items.len);

        const Ctx = struct {
            dev: *const metal.Device,
            mlib: metal.Library,
            items: []const Probe,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(usize) = .init(0),
            first_bad: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
            first_tg: std.atomic.Value(usize) = .init(0),

            fn run(self: *@This()) void {
                while (true) {
                    const i = self.next.fetchAdd(1, .monotonic);
                    if (i >= self.items.len) return;
                    const pr = &self.items[i];
                    const p = self.dev.pipelineOfConstants(self.mlib, pr.zname(), pr.flags[0..pr.n_flags], pr.ints[0..pr.n_ints]) catch {
                        _ = self.failed.fetchAdd(1, .monotonic);
                        _ = self.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic);
                        continue;
                    };
                    defer p.release();
                    if (p.max_threads != 1024) {
                        _ = self.failed.fetchAdd(1, .monotonic);
                        if (self.first_bad.cmpxchgStrong(std.math.maxInt(usize), i, .acq_rel, .monotonic) == null) {
                            self.first_tg.store(p.max_threads, .release);
                        }
                    }
                }
            }
        };

        var ctx: Ctx = .{ .dev = dev, .mlib = l, .items = probes.items };
        const n_workers: usize = @min(std.Thread.getCpuCount() catch 8, 16);
        var workers: [16]std.Thread = undefined;
        var started: usize = 0;
        for (workers[0..n_workers]) |*w| {
            w.* = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
            started += 1;
        }
        if (started == 0) ctx.run();
        for (workers[0..started]) |w| w.join();
        errdefer {
            const bad = ctx.first_bad.load(.acquire);
            if (bad < probes.items.len) {
                std.debug.print("affine FC PSO fail #{d}: {s} max_threads={d}\n", .{ bad, probes.items[bad].zname(), ctx.first_tg.load(.acquire) });
            }
        }
        try testing.expectEqual(@as(usize, 0), ctx.failed.load(.acquire));
    }

    // (b) archive.bin round-trip covering all 7 affine FC slots (0:group, 1:bits, 2:aligned, 3:nv, 4:d, 201:align_N, 202:align_K).
    {
        const gpu = try matmul.gpu();
        const has_wide = gpu.gen >= 15;
        const nax_keys = [_][]const u8{
            "affine_quantize_bfloat16_t_gs_64_b_4",
            "affine_quantize_bfloat16_t_gs_128_b_8",
            "affine_dequantize_bfloat16_t_gs_64_b_4",
            "affine_dequantize_bfloat16_t_gs_128_b_8",
            "affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0",
            "affine_qmv_fast_bfloat16_t_gs_128_b_8_batch_0",
            "affine_qmv_quad_bfloat16_t_gs_64_b_4_d_64_batch_0",
            "affine_qmv_quad_bfloat16_t_gs_64_b_4_d_128_batch_0",
            "affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_true",
            "affine_qmm_t_splitk_nax_bfloat16_t_gs_64_b_4_bm64_bn64_bk64_wm2_wn2_alN_false",
            "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_bm32_bn64_bk64_wm2_wn2_alN_true_batch_0",
            "affine_qmm_t_nax_bfloat16_t_gs_128_b_8_bm32_bn64_bk64_wm2_wn2_alN_false_batch_0",
            "affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_32_b_4_bm_32_bn_64_bk_64_wm_2_wn_2_align_N_t_align_K_t",
            "affine_gather_qmm_rhs_nax_nt_bfloat16_t_gs_32_b_4_bm_32_bn_64_bk_64_wm_2_wn_2_align_N_n_align_K_n",
            "affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_3_kl_8_batch_0",
        };
        const simd_keys = [_][]const u8{
            "affine_quantize_bfloat16_t_gs_64_b_4",
            "affine_quantize_bfloat16_t_gs_128_b_8",
            "affine_dequantize_bfloat16_t_gs_64_b_4",
            "affine_dequantize_bfloat16_t_gs_128_b_8",
            "affine_qmv_fast_bfloat16_t_gs_64_b_4_batch_0",
            "affine_qmv_fast_bfloat16_t_gs_128_b_8_batch_0",
            "affine_qmv_quad_bfloat16_t_gs_64_b_4_d_64_batch_0",
            "affine_qmv_quad_bfloat16_t_gs_64_b_4_d_128_batch_0",
            "affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_alN_true",
            "affine_qmm_t_splitk_bfloat16_t_gs_64_b_4_alN_false",
            "affine_qmm_t_bfloat16_t_gs_64_b_4_alN_true_batch_0",
            "affine_qmm_t_bfloat16_t_gs_128_b_8_alN_false_batch_0",
            "affine_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_4_bm_16_bn_32_bk_32_wm_1_wn_2_align_N_t_align_K_t",
            "affine_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_4_bm_16_bn_32_bk_32_wm_1_wn_2_align_N_n_align_K_t",
            "affine_qmv_wide_bfloat16_t_gs_64_b_4_nv_3_kl_8_batch_0",
        };
        const full_keys: []const []const u8 = if (has_nax) &nax_keys else &simd_keys;
        const target_keys: []const []const u8 = if (has_wide) full_keys else full_keys[0 .. full_keys.len - 1];
        for (target_keys) |tk| stock.forget(tk);

        // Build deterministic bf16 weights & activations to run each target specialization once.
        const w_host = try testing.allocator.alloc(u16, 64 * 512);
        defer testing.allocator.free(w_host);
        for (w_host, 0..) |*v, i| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.125;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const w_in = try core.fromHost(std.mem.sliceAsBytes(w_host), .bfloat16, &.{ 64, 512 });
        defer core.release(w_in);
        const w_un = try core.fromHost(std.mem.sliceAsBytes(w_host[0 .. 50 * 512]), .bfloat16, &.{ 50, 512 });
        defer core.release(w_un);
        const w_q64 = try core.fromHost(std.mem.sliceAsBytes(w_host[0 .. 64 * 64]), .bfloat16, &.{ 64, 64 });
        defer core.release(w_q64);
        const w_q128 = try core.fromHost(std.mem.sliceAsBytes(w_host[0 .. 64 * 128]), .bfloat16, &.{ 64, 128 });
        defer core.release(w_q128);
        const wg_al = try core.fromHost(std.mem.sliceAsBytes(w_host[0 .. 4 * 64 * 128]), .bfloat16, &.{ 4, 64, 128 });
        defer core.release(wg_al);
        const wg_un = try core.fromHost(std.mem.sliceAsBytes(w_host[0 .. 4 * 50 * 96]), .bfloat16, &.{ 4, 50, 96 });
        defer core.release(wg_un);

        // Wide weight [8256, 128] / [8220, 128] with m=20 hits bm32 split=1 (NAX on M5, SIMD on M1-M4).
        const ww_host = try testing.allocator.alloc(u16, 8256 * 128);
        defer testing.allocator.free(ww_host);
        for (ww_host, 0..) |*v, i| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.125;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const ww_al = try core.fromHost(std.mem.sliceAsBytes(ww_host), .bfloat16, &.{ 8256, 128 });
        defer core.release(ww_al);
        const ww_un = try core.fromHost(std.mem.sliceAsBytes(ww_host[0 .. 8220 * 128]), .bfloat16, &.{ 8220, 128 });
        defer core.release(ww_un);

        var x_host: [33 * 512]u16 = undefined;
        for (&x_host, 0..) |*v, i| {
            const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.25;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        const x1 = try core.fromHost(std.mem.sliceAsBytes(x_host[0..512]), .bfloat16, &.{ 1, 512 });
        defer core.release(x1);
        const x1_64 = try core.fromHost(std.mem.sliceAsBytes(x_host[0..64]), .bfloat16, &.{ 1, 64 });
        defer core.release(x1_64);
        const x1_128 = try core.fromHost(std.mem.sliceAsBytes(x_host[0..128]), .bfloat16, &.{ 1, 128 });
        defer core.release(x1_128);
        const x3 = try core.fromHost(std.mem.sliceAsBytes(x_host[0 .. 3 * 512]), .bfloat16, &.{ 3, 512 });
        defer core.release(x3);
        const x33 = try core.fromHost(std.mem.sliceAsBytes(&x_host), .bfloat16, &.{ 33, 512 });
        defer core.release(x33);
        const x20 = try core.fromHost(std.mem.sliceAsBytes(x_host[0 .. 20 * 128]), .bfloat16, &.{ 20, 128 });
        defer core.release(x20);
        const xg_128 = try core.fromHost(std.mem.sliceAsBytes(x_host[0 .. 32 * 128]), .bfloat16, &.{ 32, 1, 128 });
        defer core.release(xg_128);
        const xg_96 = try core.fromHost(std.mem.sliceAsBytes(x_host[0 .. 32 * 96]), .bfloat16, &.{ 32, 1, 96 });
        defer core.release(xg_96);
        var ids_host: [32]u32 = undefined;
        for (&ids_host, 0..) |*v, i| v.* = @intCast(i / 8);
        const idx_t = try core.fromHost(std.mem.sliceAsBytes(&ids_host), .uint32, &.{32});
        defer core.release(idx_t);

        const q4 = try stock.quantize(w_in, 64, 4);
        defer for (q4) |t| core.release(t);
        const q8 = try stock.quantize(w_in, 128, 8);
        defer for (q8) |t| core.release(t);
        const q4_un = try stock.quantize(w_un, 64, 4);
        defer for (q4_un) |t| core.release(t);
        const qq64 = try stock.quantize(w_q64, 64, 4);
        defer for (qq64) |t| core.release(t);
        const qq128 = try stock.quantize(w_q128, 64, 4);
        defer for (qq128) |t| core.release(t);
        const qw4 = try stock.quantize(ww_al, 64, 4);
        defer for (qw4) |t| core.release(t);
        const qw8 = try stock.quantize(ww_un, 128, 8);
        defer for (qw8) |t| core.release(t);
        const qg_al = try stock.quantize(wg_al, 32, 4);
        defer for (qg_al) |t| core.release(t);
        const qg_un = try stock.quantize(wg_un, 32, 4);
        defer for (qg_un) |t| core.release(t);

        const d4_ref = try stock.dequantize(q4[0], q4[1], q4[2], 64, 4, .affine, null, .bfloat16);
        defer core.release(d4_ref);
        const d8_ref = try stock.dequantize(q8[0], q8[1], q8[2], 128, 8, .affine, null, .bfloat16);
        defer core.release(d8_ref);
        const mv4_ref = try quantized.quantizedMatmul(x1, q4[0], q4[1], q4[2], .affine, 64, 4);
        defer core.release(mv4_ref);
        const mv8_ref = try quantized.quantizedMatmul(x1, q8[0], q8[1], q8[2], .affine, 128, 8);
        defer core.release(mv8_ref);
        const qd64_ref = try quantized.quantizedMatmul(x1_64, qq64[0], qq64[1], qq64[2], .affine, 64, 4);
        defer core.release(qd64_ref);
        const qd128_ref = try quantized.quantizedMatmul(x1_128, qq128[0], qq128[1], qq128[2], .affine, 64, 4);
        defer core.release(qd128_ref);
        const sk_al_ref = try quantized.quantizedMatmul(x33, q4[0], q4[1], q4[2], .affine, 64, 4);
        defer core.release(sk_al_ref);
        const sk_un_ref = try quantized.quantizedMatmul(x33, q4_un[0], q4_un[1], q4_un[2], .affine, 64, 4);
        defer core.release(sk_un_ref);
        const mm4_ref = try quantized.quantizedMatmul(x20, qw4[0], qw4[1], qw4[2], .affine, 64, 4);
        defer core.release(mm4_ref);
        const mm8_ref = try quantized.quantizedMatmul(x20, qw8[0], qw8[1], qw8[2], .affine, 128, 8);
        defer core.release(mm8_ref);
        const gr_al_ref = try quantized.gatherQmm(xg_128, qg_al[0], qg_al[1], qg_al[2], null, idx_t, .affine, 32, 4, true);
        defer core.release(gr_al_ref);
        const gr_un_ref = try quantized.gatherQmm(xg_96, qg_un[0], qg_un[1], qg_un[2], null, idx_t, .affine, 32, 4, true);
        defer core.release(gr_un_ref);
        const wide_ref: ?*Tensor = if (has_wide) try quantized.quantizedMatmul(x3, q4[0], q4[1], q4[2], .affine, 64, 4) else null;
        defer if (wide_ref) |t| core.release(t);

        const ref_d4 = try testing.allocator.dupe(u8, try core.hostBytes(d4_ref));
        defer testing.allocator.free(ref_d4);
        const ref_d8 = try testing.allocator.dupe(u8, try core.hostBytes(d8_ref));
        defer testing.allocator.free(ref_d8);
        const ref_mv4 = try testing.allocator.dupe(u8, try core.hostBytes(mv4_ref));
        defer testing.allocator.free(ref_mv4);
        const ref_mv8 = try testing.allocator.dupe(u8, try core.hostBytes(mv8_ref));
        defer testing.allocator.free(ref_mv8);
        const ref_qd64 = try testing.allocator.dupe(u8, try core.hostBytes(qd64_ref));
        defer testing.allocator.free(ref_qd64);
        const ref_qd128 = try testing.allocator.dupe(u8, try core.hostBytes(qd128_ref));
        defer testing.allocator.free(ref_qd128);
        const ref_sk_al = try testing.allocator.dupe(u8, try core.hostBytes(sk_al_ref));
        defer testing.allocator.free(ref_sk_al);
        const ref_sk_un = try testing.allocator.dupe(u8, try core.hostBytes(sk_un_ref));
        defer testing.allocator.free(ref_sk_un);
        const ref_mm4 = try testing.allocator.dupe(u8, try core.hostBytes(mm4_ref));
        defer testing.allocator.free(ref_mm4);
        const ref_mm8 = try testing.allocator.dupe(u8, try core.hostBytes(mm8_ref));
        defer testing.allocator.free(ref_mm8);
        const ref_gr_al = try testing.allocator.dupe(u8, try core.hostBytes(gr_al_ref));
        defer testing.allocator.free(ref_gr_al);
        const ref_gr_un = try testing.allocator.dupe(u8, try core.hostBytes(gr_un_ref));
        defer testing.allocator.free(ref_gr_un);
        const ref_wide: ?[]u8 = if (wide_ref) |t| try testing.allocator.dupe(u8, try core.hostBytes(t)) else null;
        defer if (ref_wide) |s| testing.allocator.free(s);

        var picked_buf: [nax_keys.len]manifest.Recipe = undefined;
        const picked = picked_buf[0..target_keys.len];
        for (target_keys, 0..) |tk, idx| {
            var found: ?manifest.Recipe = null;
            for (registry.recipes()) |r| {
                if (r.kind == .stock_flags and std.mem.eql(u8, r.key, tk)) {
                    found = r;
                    break;
                }
            }
            picked[idx] = found orelse return error.RecipeNotRecorded;
        }
        const enc = try manifest.encode(testing.allocator, "affine-fc-roundtrip", picked);
        defer testing.allocator.free(enc);
        var loaded = try manifest.decode(testing.allocator, enc);
        defer loaded.deinit();

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir_len = try tmp.dir.realPath(testing.io, &dir_buf);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const archive_path = try std.fmt.bufPrintSentinel(&path_buf, "{s}/affine_fc_archive.bin", .{dir_buf[0..dir_len]}, 0);

        const added = try cache.writeArchive(testing.io, loaded.recipes, archive_path);
        try testing.expectEqual(target_keys.len, added);

        for (target_keys) |tk| stock.forget(tk);
        const arch = try cache.openArchive(archive_path);
        defer arch.release();
        const report = cache.finish(try cache.startWithArchive(loaded.recipes, @min(std.Thread.getCpuCount() catch 4, 8), arch));
        try testing.expectEqual(target_keys.len, report.made);
        try testing.expectEqual(@as(usize, 0), report.failed);
        try testing.expectEqual(@as(usize, 0), report.archive_missed);

        // Re-execute all specialized affine FC pipelines under seal: zero late compiles, bit-exact results.
        const made_before = core.pipelines;
        const late_before = core.pipelines_late;
        const preloaded_before = core.pipelines_preloaded;
        const was_sealed = core.sealed;
        core.sealed = true;
        defer core.sealed = was_sealed;

        const q4_2 = try stock.quantize(w_in, 64, 4);
        defer for (q4_2) |t| core.release(t);
        const q8_2 = try stock.quantize(w_in, 128, 8);
        defer for (q8_2) |t| core.release(t);
        const d4_2 = try stock.dequantize(q4_2[0], q4_2[1], q4_2[2], 64, 4, .affine, null, .bfloat16);
        defer core.release(d4_2);
        const d8_2 = try stock.dequantize(q8_2[0], q8_2[1], q8_2[2], 128, 8, .affine, null, .bfloat16);
        defer core.release(d8_2);
        const mv4_2 = try quantized.quantizedMatmul(x1, q4_2[0], q4_2[1], q4_2[2], .affine, 64, 4);
        defer core.release(mv4_2);
        const mv8_2 = try quantized.quantizedMatmul(x1, q8_2[0], q8_2[1], q8_2[2], .affine, 128, 8);
        defer core.release(mv8_2);
        const qd64_2 = try quantized.quantizedMatmul(x1_64, qq64[0], qq64[1], qq64[2], .affine, 64, 4);
        defer core.release(qd64_2);
        const qd128_2 = try quantized.quantizedMatmul(x1_128, qq128[0], qq128[1], qq128[2], .affine, 64, 4);
        defer core.release(qd128_2);
        const sk_al_2 = try quantized.quantizedMatmul(x33, q4_2[0], q4_2[1], q4_2[2], .affine, 64, 4);
        defer core.release(sk_al_2);
        const sk_un_2 = try quantized.quantizedMatmul(x33, q4_un[0], q4_un[1], q4_un[2], .affine, 64, 4);
        defer core.release(sk_un_2);
        const mm4_2 = try quantized.quantizedMatmul(x20, qw4[0], qw4[1], qw4[2], .affine, 64, 4);
        defer core.release(mm4_2);
        const mm8_2 = try quantized.quantizedMatmul(x20, qw8[0], qw8[1], qw8[2], .affine, 128, 8);
        defer core.release(mm8_2);
        const gr_al_2 = try quantized.gatherQmm(xg_128, qg_al[0], qg_al[1], qg_al[2], null, idx_t, .affine, 32, 4, true);
        defer core.release(gr_al_2);
        const gr_un_2 = try quantized.gatherQmm(xg_96, qg_un[0], qg_un[1], qg_un[2], null, idx_t, .affine, 32, 4, true);
        defer core.release(gr_un_2);
        const wide_2: ?*Tensor = if (has_wide) try quantized.quantizedMatmul(x3, q4_2[0], q4_2[1], q4_2[2], .affine, 64, 4) else null;
        defer if (wide_2) |t| core.release(t);

        try testing.expectEqualSlices(u8, ref_d4, try core.hostBytes(d4_2));
        try testing.expectEqualSlices(u8, ref_d8, try core.hostBytes(d8_2));
        try testing.expectEqualSlices(u8, ref_mv4, try core.hostBytes(mv4_2));
        try testing.expectEqualSlices(u8, ref_mv8, try core.hostBytes(mv8_2));
        try testing.expectEqualSlices(u8, ref_qd64, try core.hostBytes(qd64_2));
        try testing.expectEqualSlices(u8, ref_qd128, try core.hostBytes(qd128_2));
        try testing.expectEqualSlices(u8, ref_sk_al, try core.hostBytes(sk_al_2));
        try testing.expectEqualSlices(u8, ref_sk_un, try core.hostBytes(sk_un_2));
        try testing.expectEqualSlices(u8, ref_mm4, try core.hostBytes(mm4_2));
        try testing.expectEqualSlices(u8, ref_mm8, try core.hostBytes(mm8_2));
        try testing.expectEqualSlices(u8, ref_gr_al, try core.hostBytes(gr_al_2));
        try testing.expectEqualSlices(u8, ref_gr_un, try core.hostBytes(gr_un_2));
        if (ref_wide) |rw| try testing.expectEqualSlices(u8, rw, try core.hostBytes(wide_2.?));
        try testing.expectEqual(made_before, core.pipelines);
        try testing.expectEqual(late_before, core.pipelines_late);
        try testing.expectEqual(preloaded_before + target_keys.len, core.pipelines_preloaded);
    }
}

test "stock installPreloadedInto does not release borrowed stock pipeline or bump preloaded count on OOM" {
    const sentinel_p: metal.Pipeline = .{ .raw = @ptrFromInt(0x1234), .max_threads = 1024 };
    const preloaded_before = core.pipelines_preloaded;
    for ([_]usize{ 0, 1 }) |fail_index| {
        var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = fail_index });
        var map: std.StringHashMapUnmanaged(metal.Pipeline) = .empty;
        defer {
            var it = map.keyIterator();
            while (it.next()) |k| failing.allocator().free(k.*);
            map.deinit(failing.allocator());
        }
        try expectError(error.OutOfMemory, stock.test_hooks.installPreloadedIntoForTest(&map, failing.allocator(), "preloaded_oom_test", sentinel_p));
        try testing.expectEqual(@as(usize, 0), map.count());
        try testing.expectEqual(preloaded_before, core.pipelines_preloaded);
    }
}

test "stock metallib: sushi_rg_fold pair_split, pair_prepared, and down_prepared resolve, specialize, and guard caps" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});
    const catalog = @import("../metallib_catalog.zig");
    const exl3_mod = @import("metallib_exl3_common.zig");

    const assertDisjointFcs = struct {
        fn check(r: *const catalog.Resolved) !void {
            if (r.n_ints > 1) for (1..r.n_ints) |i| try testing.expect(r.ints[i - 1].index < r.ints[i].index);
            if (r.n_flags > 1) for (1..r.n_flags) |i| try testing.expect(r.flags[i - 1].index < r.flags[i].index);
        }
    }.check;

    const has_nax = device.current().has(.matrix_g17);
    var res: catalog.Resolved = undefined;
    var nbuf: [224]u8 = undefined;

    const a_pair_ins = [_]catalog.RuntimeInput{
        .{ .name = "x", .dtype = .bfloat16 },
        .{ .name = "suhg", .dtype = .float16 },
        .{ .name = "suhu", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const a_pair_prep_ins = [_]catalog.RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const a_down_prep_ins = [_]catalog.RuntimeInput{
        .{ .name = "middle", .dtype = .float16 },
        .{ .name = "trellis", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const b_aff_gu = [_]catalog.RuntimeInput{
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_wg", .dtype = .uint32 },
        .{ .name = "s_sg", .dtype = .bfloat16 },
        .{ .name = "s_bg", .dtype = .bfloat16 },
        .{ .name = "s_wu", .dtype = .uint32 },
        .{ .name = "s_su", .dtype = .bfloat16 },
        .{ .name = "s_bu", .dtype = .bfloat16 },
        .{ .name = "s_sigmoid", .dtype = .bfloat16 },
    };
    const b_logit = [_]catalog.RuntimeInput{
        .{ .name = "s_lw", .dtype = .uint32 },
        .{ .name = "s_ls", .dtype = .bfloat16 },
        .{ .name = "s_lb", .dtype = .bfloat16 },
    };
    const b_aff_dn = [_]catalog.RuntimeInput{
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_w", .dtype = .uint32 },
        .{ .name = "s_sc", .dtype = .bfloat16 },
        .{ .name = "s_bi", .dtype = .bfloat16 },
    };
    const b_tr_gu = [_]catalog.RuntimeInput{
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_suh", .dtype = .float16 },
        .{ .name = "s_svh", .dtype = .float16 },
    };
    const b_tr_dn = [_]catalog.RuntimeInput{
        .{ .name = "s_x", .dtype = .bfloat16 },
        .{ .name = "s_trellis", .dtype = .uint16 },
        .{ .name = "s_suh", .dtype = .float16 },
        .{ .name = "s_svh", .dtype = .float16 },
        .{ .name = "s_g1", .dtype = .float32 },
        .{ .name = "s_g1svh", .dtype = .float16 },
        .{ .name = "s_sigmoid", .dtype = .bfloat16 },
    };

    const codecs = [_]struct { tag: []const u8, cls_pair: []const u8, cls_down: []const u8 }{
        .{ .tag = "spec1_w15_t37f72431", .cls_pair = "32x32_48x48", .cls_down = "32x0_48x0" },
        .{ .tag = "pair1_w16", .cls_pair = "32x32_48x48", .cls_down = "32x0_48x0" },
    };
    const tms = [_][]const u8{ "", "_tm" };

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);
    for (codecs) |cd| {
        for (tms) |tm| {
            // 1. Affine + Trellis `pair_split` (both KSPAN <= 1280 and KSPAN > 1280 buckets) & `pair_prepared`
            for ([_][]const u8{ "pair_split", "pair_prepared" }) |kind| {
                const is_prep = std.mem.eql(u8, kind, "pair_prepared");
                const kspan_idims: []const i32 = if (is_prep) &.{2560} else &.{ 2560, 5120 };
                for (kspan_idims) |idim| {
                    for ([_]bool{ false, true }) |with_logit| {
                        const logit_sfx: []const u8 = if (with_logit) "_logit" else "";
                        // Affine shared expert
                        {
                            const nm = try std.fmt.bufPrint(&nbuf, "sushi_rg_fold_{s}_{s}_{s}{s}{s}", .{ kind, cd.tag, cd.cls_pair, logit_sfx, tm });
                            const ins_split_nl = a_pair_ins ++ b_aff_gu;
                            const ins_split_lg = a_pair_ins ++ b_aff_gu ++ b_logit;
                            const ins_prep_nl = a_pair_prep_ins ++ b_aff_gu;
                            const ins_prep_lg = a_pair_prep_ins ++ b_aff_gu ++ b_logit;
                            const ins: []const catalog.RuntimeInput = if (is_prep)
                                (if (with_logit) &ins_prep_lg else &ins_prep_nl)
                            else
                                (if (with_logit) &ins_split_lg else &ins_split_nl);
                            const outs: []const @import("metallib_custom.zig").Dtype = if (with_logit) &.{ .float32, .float32, .bfloat16, .bfloat16 } else &.{ .float32, .float32, .bfloat16 };
                            const targs = [_]catalog.RuntimeTarg{
                                .{ .name = "OTPT", .value = .{ .int = 2 } },
                                .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                                .{ .name = "TOPK", .value = .{ .int = 10 } },
                                .{ .name = "IDIM", .value = .{ .int = idim } },
                                .{ .name = "ODIM", .value = .{ .int = 640 } },
                                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                                .{ .name = "S_K", .value = .{ .int = idim } },
                                .{ .name = "S_N", .value = .{ .int = 640 } },
                                .{ .name = "S_GS", .value = .{ .int = 64 } },
                                .{ .name = "S_FAST", .value = .{ .int = 1 } },
                                .{ .name = "S_LGS", .value = .{ .int = 64 } },
                                .{ .name = "FZ_AX", .value = .{ .int = 20 } },
                                .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                                .{ .name = "FZ_BX", .value = .{ .int = 40 } },
                                .{ .name = "FZ_BY", .value = .{ .int = 1 } },
                                .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                                .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                            };
                            try testing.expect(catalog.resolve(nm, ins, outs, &targs, &res));
                            try testing.expect(have.contains(res.fnName()));
                            try assertDisjointFcs(&res);
                            try pso_batch.addResolved(testing.allocator, &res, 128);
                        }
                        // Trellis shared expert
                        {
                            const nm = try std.fmt.bufPrint(&nbuf, "sushi_rg_fold_{s}_{s}_{s}{s}{s}_tr_spec1_w15_n96_96_t37f72431", .{ kind, cd.tag, cd.cls_pair, logit_sfx, tm });
                            const ins_split_nl = a_pair_ins ++ b_tr_gu;
                            const ins_split_lg = a_pair_ins ++ b_tr_gu ++ b_logit;
                            const ins_prep_nl = a_pair_prep_ins ++ b_tr_gu;
                            const ins_prep_lg = a_pair_prep_ins ++ b_tr_gu ++ b_logit;
                            const ins: []const catalog.RuntimeInput = if (is_prep)
                                (if (with_logit) &ins_prep_lg else &ins_prep_nl)
                            else
                                (if (with_logit) &ins_split_lg else &ins_split_nl);
                            const outs: []const @import("metallib_custom.zig").Dtype = if (with_logit) &.{ .float32, .float32, .float32, .bfloat16 } else &.{ .float32, .float32, .float32 };
                            const targs_nl = [_]catalog.RuntimeTarg{
                                .{ .name = "OTPT", .value = .{ .int = 2 } },
                                .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                                .{ .name = "TOPK", .value = .{ .int = 10 } },
                                .{ .name = "IDIM", .value = .{ .int = idim } },
                                .{ .name = "ODIM", .value = .{ .int = 640 } },
                                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                                .{ .name = "S_IDIM", .value = .{ .int = idim } },
                                .{ .name = "S_ODIM", .value = .{ .int = 1280 } },
                                .{ .name = "S_ROWS", .value = .{ .int = 1 } },
                                .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                                .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                                .{ .name = "S_KPH", .value = .{ .int = 1 } },
                                .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                                .{ .name = "S_CHUNK", .value = .{ .int = 256 } },
                                .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                                .{ .name = "S_NHW", .value = .{ .int = 96 } },
                                .{ .name = "S_SB1", .value = .{ .int = 1280 } },
                                .{ .name = "S_SB2", .value = .{ .int = 1280 } },
                                .{ .name = "S_SB3", .value = .{ .int = 1280 } },
                                .{ .name = "S_UNR", .value = .{ .int = 2 } },
                                .{ .name = "S_R32", .value = .{ .int = 1 } },
                                .{ .name = "S_SW", .value = .{ .int = 1 } },
                                .{ .name = "FZ_AX", .value = .{ .int = 20 } },
                                .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                                .{ .name = "FZ_BX", .value = .{ .int = 20 } },
                                .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                                .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                                .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                                .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                            };
                            const targs_lg = targs_nl[0..22].* ++ [_]catalog.RuntimeTarg{
                                .{ .name = "S_K", .value = .{ .int = idim } },
                                .{ .name = "S_LGS", .value = .{ .int = 64 } },
                                .{ .name = "S_TILES", .value = .{ .int = 20 } },
                            } ++ targs_nl[22..].*;
                            const targs: []const catalog.RuntimeTarg = if (with_logit) &targs_lg else &targs_nl;
                            try testing.expect(catalog.resolve(nm, ins, outs, targs, &res));
                            try testing.expect(have.contains(res.fnName()));
                            try assertDisjointFcs(&res);
                            if (has_nax) {
                                try pso_batch.addResolved(testing.allocator, &res, 640);
                            }
                        }
                    }
                }
            }

            // 2. Affine + Trellis `down_prepared`
            {
                const nm = try std.fmt.bufPrint(&nbuf, "sushi_rg_fold_down_prepared_{s}_{s}{s}", .{ cd.tag, cd.cls_down, tm });
                const ins = a_down_prep_ins ++ b_aff_dn;
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "OTPT", .value = .{ .int = 2 } },
                    .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                    .{ .name = "IDIM", .value = .{ .int = 640 } },
                    .{ .name = "ODIM", .value = .{ .int = 2560 } },
                    .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                    .{ .name = "S_K", .value = .{ .int = 640 } },
                    .{ .name = "S_N", .value = .{ .int = 2560 } },
                    .{ .name = "S_GS", .value = .{ .int = 64 } },
                    .{ .name = "S_FAST", .value = .{ .int = 1 } },
                    .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                    .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                    .{ .name = "FZ_BX", .value = .{ .int = 160 } },
                    .{ .name = "FZ_BY", .value = .{ .int = 1 } },
                    .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                    .{ .name = "FZ_NB", .value = .{ .int = 160 } },
                    .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                };
                try testing.expect(catalog.resolve(nm, &ins, &.{ .float16, .bfloat16 }, &targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try assertDisjointFcs(&res);
                try pso_batch.addResolved(testing.allocator, &res, 128);
            }
            {
                const nm = try std.fmt.bufPrint(&nbuf, "sushi_rg_fold_down_prepared_{s}_{s}{s}_tr_spec1_w15_n96_96_t37f72431", .{ cd.tag, cd.cls_down, tm });
                const ins = a_down_prep_ins ++ b_tr_dn;
                const targs = [_]catalog.RuntimeTarg{
                    .{ .name = "OTPT", .value = .{ .int = 2 } },
                    .{ .name = "NSPLIT", .value = .{ .int = 2 } },
                    .{ .name = "IDIM", .value = .{ .int = 640 } },
                    .{ .name = "ODIM", .value = .{ .int = 2560 } },
                    .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                    .{ .name = "S_IDIM", .value = .{ .int = 640 } },
                    .{ .name = "S_ODIM", .value = .{ .int = 2560 } },
                    .{ .name = "S_ROWS", .value = .{ .int = 4 } },
                    .{ .name = "S_GROUPS", .value = .{ .int = 1 } },
                    .{ .name = "S_TGRP", .value = .{ .int = 4 } },
                    .{ .name = "S_KPH", .value = .{ .int = 1 } },
                    .{ .name = "S_NSPLIT", .value = .{ .int = 2 } },
                    .{ .name = "S_CHUNK", .value = .{ .int = 256 } },
                    .{ .name = "S_FOLD", .value = .{ .int = 0 } },
                    .{ .name = "S_NHW", .value = .{ .int = 96 } },
                    .{ .name = "S_SB1", .value = .{ .int = 2560 } },
                    .{ .name = "S_SB2", .value = .{ .int = 2560 } },
                    .{ .name = "S_SB3", .value = .{ .int = 2560 } },
                    .{ .name = "S_UNR", .value = .{ .int = 2 } },
                    .{ .name = "S_R32", .value = .{ .int = 1 } },
                    .{ .name = "S_SW", .value = .{ .int = 1 } },
                    .{ .name = "S_GNSPLIT", .value = .{ .int = 2 } },
                    .{ .name = "S_GODIM", .value = .{ .int = 1280 } },
                    .{ .name = "S_GWIDTH", .value = .{ .int = 640 } },
                    .{ .name = "FZ_AX", .value = .{ .int = 80 } },
                    .{ .name = "FZ_AY", .value = .{ .int = 10 } },
                    .{ .name = "FZ_BX", .value = .{ .int = 20 } },
                    .{ .name = "FZ_BY", .value = .{ .int = 2 } },
                    .{ .name = "FZ_NA", .value = .{ .int = 800 } },
                    .{ .name = "FZ_NB", .value = .{ .int = 40 } },
                    .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                };
                try testing.expect(catalog.resolve(nm, &ins, &.{ .float16, .float32 }, &targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try assertDisjointFcs(&res);
                if (has_nax) {
                    try pso_batch.addResolved(testing.allocator, &res, 640);
                }
            }
        }
    }
    try pso_batch.verify(dev, l);

    // 3. Negative guards: down_prepared rejects `_logit`, and pair_split rejects 2*KSPAN > tg_caps.pair_prepared.
    {
        const ins_dn = a_down_prep_ins ++ b_aff_dn;
        const dn_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "IDIM", .value = .{ .int = 640 } },
            .{ .name = "ODIM", .value = .{ .int = 2560 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_K", .value = .{ .int = 640 } },
            .{ .name = "S_N", .value = .{ .int = 2560 } },
            .{ .name = "S_GS", .value = .{ .int = 64 } },
            .{ .name = "S_FAST", .value = .{ .int = 1 } },
            .{ .name = "FZ_AX", .value = .{ .int = 80 } },
            .{ .name = "FZ_AY", .value = .{ .int = 10 } },
            .{ .name = "FZ_BX", .value = .{ .int = 160 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 800 } },
            .{ .name = "FZ_NB", .value = .{ .int = 160 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("sushi_rg_fold_down_prepared_spec1_w15_t37f72431_32x0_48x0_logit", &ins_dn, &.{ .float16, .bfloat16 }, &dn_targs, &res));

        const ins_ps = a_pair_ins ++ b_aff_gu;
        const over_idim = exl3_mod.tg_caps.pair_prepared + 256;
        const over_targs = [_]catalog.RuntimeTarg{
            .{ .name = "OTPT", .value = .{ .int = 2 } },
            .{ .name = "NSPLIT", .value = .{ .int = 2 } },
            .{ .name = "TOPK", .value = .{ .int = 10 } },
            .{ .name = "IDIM", .value = .{ .int = over_idim } },
            .{ .name = "ODIM", .value = .{ .int = 640 } },
            .{ .name = "FUNNEL", .value = .{ .int = 1 } },
            .{ .name = "S_K", .value = .{ .int = over_idim } },
            .{ .name = "S_N", .value = .{ .int = 640 } },
            .{ .name = "S_GS", .value = .{ .int = 64 } },
            .{ .name = "S_FAST", .value = .{ .int = 1 } },
            .{ .name = "S_LGS", .value = .{ .int = 64 } },
            .{ .name = "FZ_AX", .value = .{ .int = 20 } },
            .{ .name = "FZ_AY", .value = .{ .int = 10 } },
            .{ .name = "FZ_BX", .value = .{ .int = 40 } },
            .{ .name = "FZ_BY", .value = .{ .int = 1 } },
            .{ .name = "FZ_NA", .value = .{ .int = 800 } },
            .{ .name = "FZ_NB", .value = .{ .int = 40 } },
            .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
        };
        try testing.expect(!catalog.resolve("sushi_rg_fold_pair_split_spec1_w15_t37f72431_32x32_48x48", &ins_ps, &.{ .float32, .float32, .bfloat16 }, &over_targs, &res));
    }
}

fn sdpaF32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    const rounding = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding) >> 16);
}

fn sdpaBf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn sdpaFillBf16(buf: []u16, seed: u64, scale_amp: f32) void {
    var s = seed;
    for (buf) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = sdpaF32ToBf16(u * scale_amp);
    }
}

fn sdpaFillF32(buf: []f32, seed: u64, scale_amp: f32) void {
    var s = seed;
    for (buf) |*v| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = @as(f32, @floatFromInt((s >> 40) & 0xFFFF)) / 32768.0 - 1.0;
        v.* = u * scale_amp;
    }
}

fn sdpaReferenceF64(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    out: []f64,
    heads: usize,
    kv_heads: usize,
    q_len: usize,
    k_len: usize,
    dim: usize,
    scale: f32,
    causal: bool,
) !void {
    const gqa = heads / kv_heads;
    const scores = try allocator.alloc(f64, k_len);
    defer allocator.free(scores);
    const q_off: usize = if (causal) k_len - q_len else 0;
    const scale64: f64 = scale;
    for (0..heads) |h| {
        const kh = h / gqa;
        for (0..q_len) |qi| {
            const q_row = q[(h * q_len + qi) * dim ..][0..dim];
            const k_lim = if (causal) q_off + qi + 1 else k_len;
            var max_s: f64 = -std.math.inf(f64);
            for (0..k_lim) |ki| {
                const k_row = k[(kh * k_len + ki) * dim ..][0..dim];
                var dot: f64 = 0;
                for (0..dim) |d| dot += @as(f64, q_row[d]) * @as(f64, k_row[d]);
                const sc = dot * scale64;
                scores[ki] = sc;
                if (sc > max_s) max_s = sc;
            }
            var sum_e: f64 = 0;
            for (0..k_lim) |ki| {
                scores[ki] = @exp(scores[ki] - max_s);
                sum_e += scores[ki];
            }
            const o_row = out[(h * q_len + qi) * dim ..][0..dim];
            @memset(o_row, 0);
            for (0..k_lim) |ki| {
                const w = scores[ki] / sum_e;
                const v_row = v[(kh * k_len + ki) * dim ..][0..dim];
                for (0..dim) |d| o_row[d] += w * @as(f64, v_row[d]);
            }
        }
    }
}

fn expectSdpaF64ParityBf16(
    allocator: std.mem.Allocator,
    heads: usize,
    kv_heads: usize,
    q_len: usize,
    k_len: usize,
    dim: usize,
    causal: bool,
    tol: f64,
) !void {
    const attn = @import("attention.zig");
    const q_n = heads * q_len * dim;
    const kv_n = kv_heads * k_len * dim;
    const q_bf = try allocator.alloc(u16, q_n);
    defer allocator.free(q_bf);
    const k_bf = try allocator.alloc(u16, kv_n);
    defer allocator.free(k_bf);
    const v_bf = try allocator.alloc(u16, kv_n);
    defer allocator.free(v_bf);
    sdpaFillBf16(q_bf, 0x101 + dim * 7 + q_len, 0.5);
    sdpaFillBf16(k_bf, 0x202 + dim * 11 + k_len, 0.5);
    sdpaFillBf16(v_bf, 0x303 + dim * 13 + heads, 1.0);

    const q_f32 = try allocator.alloc(f32, q_n);
    defer allocator.free(q_f32);
    const k_f32 = try allocator.alloc(f32, kv_n);
    defer allocator.free(k_f32);
    const v_f32 = try allocator.alloc(f32, kv_n);
    defer allocator.free(v_f32);
    for (q_bf, q_f32) |b, *f| f.* = sdpaBf16ToF32(b);
    for (k_bf, k_f32) |b, *f| f.* = sdpaBf16ToF32(b);
    for (v_bf, v_f32) |b, *f| f.* = sdpaBf16ToF32(b);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const want = try allocator.alloc(f64, q_n);
    defer allocator.free(want);
    try sdpaReferenceF64(allocator, q_f32, k_f32, v_f32, want, heads, kv_heads, q_len, k_len, dim, scale, causal);

    const qt = try core.fromHost(std.mem.sliceAsBytes(q_bf), .bfloat16, &.{ 1, @intCast(heads), @intCast(q_len), @intCast(dim) });
    defer core.release(qt);
    const kt = try core.fromHost(std.mem.sliceAsBytes(k_bf), .bfloat16, &.{ 1, @intCast(kv_heads), @intCast(k_len), @intCast(dim) });
    defer core.release(kt);
    const vt = try core.fromHost(std.mem.sliceAsBytes(v_bf), .bfloat16, &.{ 1, @intCast(kv_heads), @intCast(k_len), @intCast(dim) });
    defer core.release(vt);

    const out = try attn.attention(qt, kt, vt, scale, causal);
    defer core.release(out);
    const flat = try ops.contiguous(out);
    defer core.release(flat);
    const bytes = try core.hostRead(flat);
    const got: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, bytes));
    try std.testing.expectEqual(q_n, got.len);

    var max_err: f64 = 0;
    for (got, want) |g, w| {
        const gf: f64 = sdpaBf16ToF32(g);
        try std.testing.expect(std.math.isFinite(gf));
        const err = @abs(gf - w);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err <= tol);
}

fn expectSdpaF64ParityF32(
    allocator: std.mem.Allocator,
    heads: usize,
    kv_heads: usize,
    q_len: usize,
    k_len: usize,
    dim: usize,
    causal: bool,
    tol: f64,
) !void {
    const attn = @import("attention.zig");
    const q_n = heads * q_len * dim;
    const kv_n = kv_heads * k_len * dim;
    const q_f32 = try allocator.alloc(f32, q_n);
    defer allocator.free(q_f32);
    const k_f32 = try allocator.alloc(f32, kv_n);
    defer allocator.free(k_f32);
    const v_f32 = try allocator.alloc(f32, kv_n);
    defer allocator.free(v_f32);
    sdpaFillF32(q_f32, 0x401 + dim * 5 + q_len, 0.5);
    sdpaFillF32(k_f32, 0x502 + dim * 7 + k_len, 0.5);
    sdpaFillF32(v_f32, 0x603 + dim * 9 + heads, 1.0);

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const want = try allocator.alloc(f64, q_n);
    defer allocator.free(want);
    try sdpaReferenceF64(allocator, q_f32, k_f32, v_f32, want, heads, kv_heads, q_len, k_len, dim, scale, causal);

    const qt = try core.fromHost(std.mem.sliceAsBytes(q_f32), .float32, &.{ 1, @intCast(heads), @intCast(q_len), @intCast(dim) });
    defer core.release(qt);
    const kt = try core.fromHost(std.mem.sliceAsBytes(k_f32), .float32, &.{ 1, @intCast(kv_heads), @intCast(k_len), @intCast(dim) });
    defer core.release(kt);
    const vt = try core.fromHost(std.mem.sliceAsBytes(v_f32), .float32, &.{ 1, @intCast(kv_heads), @intCast(k_len), @intCast(dim) });
    defer core.release(vt);

    const out = try attn.attention(qt, kt, vt, scale, causal);
    defer core.release(out);
    const flat = try ops.contiguous(out);
    defer core.release(flat);
    const bytes = try core.hostRead(flat);
    const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, bytes));
    try std.testing.expectEqual(q_n, got.len);

    var max_err: f64 = 0;
    for (got, want) |g, w| {
        const gf: f64 = g;
        try std.testing.expect(std.math.isFinite(gf));
        const err = @abs(gf - w);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err <= tol);
}

test "attention planOf and canServe cover (192, 192) GQA=16 and (96, 96) on NAX and SIMD" {
    const attn = @import("attention.zig");
    const t = std.testing;
    const nax_ultra: matmul.Gpu = .{ .nax = true, .tf32 = true, .class = .d, .gen = 17 };
    const simd_max: matmul.Gpu = .{ .nax = false, .tf32 = false, .class = .s, .gen = 16 };

    // Wide GQA=16 decode at head_dim=192 engages the dedicated GQA 2-pass kernel at k_len >= 8192.
    switch (attn.planOf(nax_ultra, .bfloat16, 1, 8192, 16, 192)) {
        .two_pass => |tp| try t.expect(tp.wide),
        else => return error.TestUnexpectedPlan,
    }
    switch (attn.planOf(nax_ultra, .bfloat16, 1, 1024, 16, 192)) {
        .two_pass => |tp| try t.expect(!tp.wide),
        else => return error.TestUnexpectedPlan,
    }
    try t.expectEqual(attn.Plan.one_pass, attn.planOf(nax_ultra, .bfloat16, 1, 512, 16, 192));

    // Full attention tile alignment differs between NAX (bq=64, bk=32) and SIMD (bq=32, bk=16 for d=192, bk=32 for d=96).
    try t.expectEqual(attn.Plan{ .full = .{ .align_q = true, .align_k = true } }, attn.planOf(nax_ultra, .bfloat16, 64, 32, 16, 192));
    try t.expectEqual(attn.Plan{ .full = .{ .align_q = true, .align_k = true } }, attn.planOf(simd_max, .bfloat16, 32, 16, 16, 192));
    try t.expectEqual(attn.Plan{ .full = .{ .align_q = true, .align_k = false } }, attn.planOf(simd_max, .bfloat16, 32, 16, 1, 96));

    // canServe covers (192, 192) causal/decode and (96, 96) non-causal on both NAX and SIMD.
    const ask192_prefill: attn.Ask = .{ .q_len = 64, .k_len = 128, .heads = 64, .kv_heads = 4, .q_dim = 192, .v_dim = 192, .dtype = .bfloat16, .mask = .causal };
    const ask192_decode: attn.Ask = .{ .q_len = 1, .k_len = 8192, .heads = 64, .kv_heads = 4, .q_dim = 192, .v_dim = 192, .dtype = .bfloat16, .mask = .none };
    const ask96_vit: attn.Ask = .{ .q_len = 256, .k_len = 256, .heads = 16, .kv_heads = 16, .q_dim = 96, .v_dim = 96, .dtype = .bfloat16, .mask = .none };
    try t.expect(attn.canServe(nax_ultra, ask192_prefill));
    try t.expect(attn.canServe(simd_max, ask192_prefill));
    try t.expect(attn.canServe(nax_ultra, ask192_decode));
    try t.expect(attn.canServe(simd_max, ask192_decode));
    try t.expect(attn.canServe(nax_ultra, ask96_vit));
    try t.expect(attn.canServe(simd_max, ask96_vit));

    // Array masks and mismatched dims stay declined.
    var bad = ask192_prefill;
    bad.mask = .array;
    try t.expect(!attn.canServe(nax_ultra, bad));
    bad = ask192_prefill;
    bad.v_dim = 128;
    try t.expect(!attn.canServe(nax_ultra, bad));
}

test "stock SDPA (192, 192) GQA=16 decode (1-pass, 2-pass, wide GQA) and causal prefill match f64 truth on NAX and SIMD" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const a = std.testing.allocator;

    // 1. Decode 1-pass (k_len=64): single query and causal multi-query (q_len=2, gqa=16 -> 32 <= 32).
    try expectSdpaF64ParityBf16(a, 16, 1, 1, 64, 192, false, 1.5e-2);
    try expectSdpaF64ParityBf16(a, 16, 1, 2, 64, 192, true, 1.5e-2);
    try expectSdpaF64ParityF32(a, 16, 1, 1, 64, 192, false, 1e-4);

    // 2. Decode 2-pass standard (k_len=1024) and wide GQA=16 (k_len=8192).
    try expectSdpaF64ParityBf16(a, 16, 1, 1, 1024, 192, false, 1.5e-2);
    try expectSdpaF64ParityBf16(a, 16, 1, 1, 8192, 192, false, 1.5e-2);
    try expectSdpaF64ParityF32(a, 16, 1, 1, 8192, 192, false, 1e-4);

    // 3. Causal prefill (192, 192) on default hardware (NAX on M5) — aligned and unaligned with k_len > q_len.
    try expectSdpaF64ParityBf16(a, 16, 1, 64, 64, 192, true, 1.5e-2);
    try expectSdpaF64ParityBf16(a, 16, 1, 70, 100, 192, true, 1.5e-2);
    try expectSdpaF64ParityF32(a, 16, 1, 35, 50, 192, true, 5e-3);

    // 4. Causal prefill (192, 192) on SIMD tiles (exercises wn=2, bk=16 for bf16 and f32 under 32 KiB TG SRAM).
    {
        const simd_scope = device.withProfile(device.simdOnly());
        defer simd_scope.end();
        try expectSdpaF64ParityBf16(a, 16, 1, 32, 32, 192, true, 1.5e-2);
        try expectSdpaF64ParityBf16(a, 16, 1, 37, 53, 192, true, 1.5e-2);
        try expectSdpaF64ParityF32(a, 16, 1, 35, 50, 192, true, 5e-4);
    }
}

test "stock SDPA (96, 96) non-causal ViT prefill matches f64 truth on NAX and SIMD" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const a = std.testing.allocator;

    // Default arm (NAX on M5): aligned (64x64) and unaligned (70x70) ViT shape (16 heads, gqa=1).
    try expectSdpaF64ParityBf16(a, 16, 16, 64, 64, 96, false, 1.5e-2);
    try expectSdpaF64ParityBf16(a, 16, 16, 70, 70, 96, false, 1.5e-2);
    try expectSdpaF64ParityF32(a, 16, 16, 35, 35, 96, false, 5e-3);

    // SIMD arm: aligned (32x32) and unaligned (37x37) in bf16 and f32.
    {
        const simd_scope = device.withProfile(device.simdOnly());
        defer simd_scope.end();
        try expectSdpaF64ParityBf16(a, 16, 16, 32, 32, 96, false, 1.5e-2);
        try expectSdpaF64ParityBf16(a, 16, 16, 37, 37, 96, false, 1.5e-2);
        try expectSdpaF64ParityF32(a, 16, 16, 37, 37, 96, false, 5e-4);
    }
}

// ── Shared Cooler loop_ops GPU parity, joined-row bitwise parity, and 0-late-pipeline tests ──

const loop_ops = @import("loop_ops.zig");

fn loopRoundBf16ToF32(v: f32) f32 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @bitCast(u | 0x0040_0000);
    const lsb: u32 = (u >> 16) & 1;
    const rounded = u +% 0x7fff +% lsb;
    return @bitCast(rounded & 0xffff_0000);
}

fn loopF32ToBf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(loopRoundBf16ToF32(v));
    return @truncate(u >> 16);
}

fn loopBf16BitsToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn loopF16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn loopF32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn loopFillDeterministic(buf: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (buf) |*v| v.* = (rnd.float(f32) * 2.0 - 1.0) * scale;
}

fn loopQuantizeHost(buf: []f32, dt: core.Dtype) void {
    switch (dt) {
        .bfloat16 => for (buf) |*v| {
            v.* = loopRoundBf16ToF32(v.*);
        },
        .float16 => for (buf) |*v| {
            v.* = @floatCast(@as(f16, @floatCast(v.*)));
        },
        else => {},
    }
}

fn loopMakeTensor(s: @import("../mlx.zig").mlx_stream, data: []const f32, shape: []const c_int, dt: core.Dtype) !@import("../mlx.zig").mlx_array {
    const mlx = @import("../mlx.zig");
    const host = mlx.engine.enter(s);
    defer host.end();
    const f = try mlx.newData(data.ptr, shape, .float32);
    if (dt == .float32) return f;
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, dt, s));
    return out;
}

fn loopReadBytes(alloc: std.mem.Allocator, x: @import("../mlx.zig").mlx_array) ![]u8 {
    const mlx = @import("../mlx.zig");
    try mlx.check(mlx.mlx_array_eval(x));
    const t = try core.take(x);
    defer core.release(t);
    const flat = try ops.contiguous(t);
    defer core.release(flat);
    const bytes = try core.hostRead(flat);
    return alloc.dupe(u8, bytes);
}

fn loopBytesToF32(alloc: std.mem.Allocator, raw: []const u8, dt: core.Dtype) ![]f32 {
    switch (dt) {
        .float32 => {
            const src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
            return alloc.dupe(f32, src);
        },
        .bfloat16 => {
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            const out = try alloc.alloc(f32, src.len);
            for (src, out) |b, *o| o.* = loopBf16BitsToF32(b);
            return out;
        },
        .float16 => {
            const src: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, raw));
            const out = try alloc.alloc(f32, src.len);
            for (src, out) |b, *o| o.* = loopF16BitsToF32(b);
            return out;
        },
        else => return core.refusing("unsupported test dtype", error.TensorDtype),
    }
}

fn loopSliceRow(s: @import("../mlx.zig").mlx_stream, x: @import("../mlx.zig").mlx_array, axis: usize, r: usize) !@import("../mlx.zig").mlx_array {
    const mlx = @import("../mlx.zig");
    const sh = mlx.getShape(x);
    var start: [8]c_int = @splat(0);
    var stop: [8]c_int = undefined;
    const step: [8]c_int = @splat(1);
    @memcpy(stop[0..sh.len], sh);
    start[axis] = @intCast(r);
    stop[axis] = @intCast(r + 1);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &start, sh.len, &stop, sh.len, &step, sh.len, s));
    return out;
}

fn loopRefEntryApply(
    alloc: std.mem.Allocator,
    anchor: []const f32,
    prev: []const f32,
    gs: []const f32,
    gm: []const f32,
    a: []const f32,
    b: []const f32,
    norm_s_w: ?[]const f32,
    norm_a_w: ?[]const f32,
    l: usize,
    hc: usize,
    d: usize,
    rank: usize,
    grouped_ab: bool,
    norm_per_hc: bool,
    gs_per_hc: bool,
    s_hat_mode: loop_ops.SHatMode,
    gs_is_tanh: bool,
    eps: f64,
    out: []f64,
) !void {
    const cat = try alloc.alloc(f64, 2 * d);
    defer alloc.free(cat);
    const mid = try alloc.alloc(f64, rank);
    defer alloc.free(mid);
    const delta = try alloc.alloc(f64, d);
    defer alloc.free(delta);

    for (0..l) |r| {
        for (0..hc) |h| {
            const base = (r * hc + h) * d;
            var ss_s: f64 = 0;
            var ss_a: f64 = 0;
            for (0..d) |i| {
                const sv: f64 = prev[base + i];
                const av: f64 = anchor[base + i];
                ss_s += sv * sv;
                ss_a += av * av;
            }
            const rms_s = @sqrt(ss_s / @as(f64, @floatFromInt(d)) + eps);
            const rms_a = @sqrt(ss_a / @as(f64, @floatFromInt(d)) + eps);

            var ss_ns: f64 = 0;
            for (0..d) |i| {
                var ns = @as(f64, prev[base + i]) / rms_s;
                var na = @as(f64, anchor[base + i]) / rms_a;
                const wi = if (norm_per_hc) h * d + i else i;
                if (norm_s_w) |w| ns *= 1.0 + @as(f64, w[wi]);
                if (norm_a_w) |w| na *= 1.0 + @as(f64, w[wi]);
                cat[i] = ns;
                cat[d + i] = na;
                ss_ns += ns * ns;
            }
            const rms_ns = @sqrt(ss_ns / @as(f64, @floatFromInt(d)) + eps);
            const s_scale = if (s_hat_mode == .mul_ref_rms) rms_a else (rms_a / rms_ns);

            const a_off = if (grouped_ab) h * (2 * d * rank) else 0;
            const b_off = if (grouped_ab) h * (rank * d) else 0;
            for (0..rank) |k| {
                var acc: f64 = 0;
                for (0..2 * d) |i| acc += cat[i] * @as(f64, a[a_off + i * rank + k]);
                mid[k] = acc;
            }
            for (0..d) |j| {
                var acc: f64 = 0;
                for (0..rank) |k| acc += mid[k] * @as(f64, b[b_off + k * d + j]);
                delta[j] = acc;
            }
            const gbase = if (gs_per_hc) h * d else 0;
            for (0..d) |i| {
                const gsv: f64 = gs[gbase + i];
                const gmv: f64 = gm[gbase + i];
                const g_s = if (gs_is_tanh) gsv else std.math.tanh(gsv);
                const af: f64 = anchor[base + i];
                const s_hat = cat[i] * s_scale;
                out[base + i] = af + g_s * (s_hat - af) + gmv * delta[i];
            }
        }
    }
}

fn loopRefCdHidden(
    final_h: []const f32,
    ref_h: []const f32,
    l: usize,
    hc: usize,
    d: usize,
    omega: f32,
    mask: u32,
    rms_mode: loop_ops.CdRmsMode,
    eps: f64,
    out: []f64,
) void {
    const s_dim: usize = if (rms_mode == .per_stream) hc else 1;
    const w_dim: usize = if (rms_mode == .per_stream) d else hc * d;
    for (0..l) |r| {
        const apply = (omega != 0.0) and (mask == 0xFFFF_FFFF or (r < 32 and ((mask >> @intCast(r)) & 1) != 0));
        for (0..s_dim) |h| {
            const base = (r * s_dim + h) * w_dim;
            if (!apply) {
                for (0..w_dim) |i| out[base + i] = final_h[base + i];
                continue;
            }
            var ss_f: f64 = 0;
            var ss_h: f64 = 0;
            for (0..w_dim) |i| {
                const ff: f64 = final_h[base + i];
                const rf: f64 = ref_h[base + i];
                const hv = ff + @as(f64, omega) * (ff - rf);
                ss_f += ff * ff;
                ss_h += hv * hv;
            }
            const rms_f = @sqrt(ss_f / @as(f64, @floatFromInt(w_dim)) + eps);
            const rms_h = @sqrt(ss_h / @as(f64, @floatFromInt(w_dim)) + eps);
            const ratio = rms_f / rms_h;
            for (0..w_dim) |i| {
                const ff: f64 = final_h[base + i];
                const rf: f64 = ref_h[base + i];
                const hv = ff + @as(f64, omega) * (ff - rf);
                out[base + i] = hv * ratio;
            }
        }
    }
}

test "stock loop_ops warmLoopPipelines(bf16): warms f32-input split-K loraDownStream with 0 late pipelines" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Warm ONLY `.bfloat16` (not `.float32`), matching served DSv4.1 startup.
    try loop_ops.warmLoopPipelines(s, .bfloat16);

    const late_before = core.pipelines_late;
    const was_sealed = core.sealed;
    core.sealed = true;
    defer core.sealed = was_sealed;

    var x2_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2_f32);
    try mlx.check(mlx.mlx_zeros(&x2_f32, &[_]c_int{ 1, 1024 }, 2, .float32, s));
    var xs_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xs_f32);
    try mlx.check(mlx.mlx_zeros(&xs_f32, &[_]c_int{ 1, 2, 1024 }, 3, .float32, s));
    var xg_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xg_f32);
    try mlx.check(mlx.mlx_zeros(&xg_f32, &[_]c_int{ 2, 1, 1024 }, 3, .float32, s));
    var a2_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a2_f32);
    try mlx.check(mlx.mlx_zeros(&a2_f32, &[_]c_int{ 4, 1024 }, 2, .float32, s));
    var a3_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a3_f32);
    try mlx.check(mlx.mlx_zeros(&a3_f32, &[_]c_int{ 2, 4, 1024 }, 3, .float32, s));

    const y0 = try loop_ops.loraDown(s, x2_f32, a2_f32);
    defer _ = mlx.mlx_array_free(y0);
    const y1 = try loop_ops.loraDownStream(s, xs_f32, a2_f32);
    defer _ = mlx.mlx_array_free(y1);
    const y2 = try loop_ops.loraDownStream(s, xs_f32, a3_f32);
    defer _ = mlx.mlx_array_free(y2);
    const y3 = try loop_ops.loraDown(s, xg_f32, a3_f32);
    defer _ = mlx.mlx_array_free(y3);
    try mlx.check(mlx.mlx_array_eval(y3));

    try testing.expectEqual(late_before, core.pipelines_late);
}

test "stock loop_ops entryApply: f64 parity, zero-gate bit-exactness, joined M=1..32 bitwise parity, and norm/s_hat modes" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const Case = struct {
        dt: core.Dtype,
        mm_dt: core.Dtype,
        hc: usize,
        d: usize,
        rank: usize,
        ms: []const usize,
        s_hat: loop_ops.SHatMode,
        gs_is_tanh: bool,
        use_norm: bool,
        norm_per_hc: bool,
        grouped_ab: bool,
        tol: f64,
    };
    const cases = [_]Case{
        // Primary f32-weight rms_match mode (bf16 & f32, M=1,2,7,16,32,256 at dim=256 and M=1,32 at dim=5120).
        .{ .dt = .bfloat16, .mm_dt = .float32, .hc = 4, .d = 256, .rank = 16, .ms = &.{ 1, 2, 7, 16, 32, 256 }, .s_hat = .rms_match, .gs_is_tanh = false, .use_norm = false, .norm_per_hc = false, .grouped_ab = false, .tol = 2.5e-2 },
        .{ .dt = .float32, .mm_dt = .float32, .hc = 4, .d = 256, .rank = 16, .ms = &.{ 1, 2, 7, 16, 32, 256 }, .s_hat = .rms_match, .gs_is_tanh = false, .use_norm = false, .norm_per_hc = false, .grouped_ab = false, .tol = 1e-4 },
        .{ .dt = .bfloat16, .mm_dt = .float32, .hc = 4, .d = 5120, .rank = 16, .ms = &.{ 1, 32 }, .s_hat = .rms_match, .gs_is_tanh = false, .use_norm = false, .norm_per_hc = false, .grouped_ab = false, .tol = 3.5e-2 },
        .{ .dt = .float32, .mm_dt = .float32, .hc = 4, .d = 5120, .rank = 16, .ms = &.{ 1, 32 }, .s_hat = .rms_match, .gs_is_tanh = false, .use_norm = false, .norm_per_hc = false, .grouped_ab = false, .tol = 5e-4 },
        // Zero-centered norm + mul_ref_rms + pre-folded gs_tanh + bf16 weights (shared 2D and grouped 3D).
        .{ .dt = .bfloat16, .mm_dt = .bfloat16, .hc = 4, .d = 256, .rank = 16, .ms = &.{ 1, 7, 32 }, .s_hat = .mul_ref_rms, .gs_is_tanh = true, .use_norm = true, .norm_per_hc = false, .grouped_ab = false, .tol = 3.5e-2 },
        .{ .dt = .bfloat16, .mm_dt = .bfloat16, .hc = 4, .d = 256, .rank = 16, .ms = &.{ 1, 16, 32 }, .s_hat = .mul_ref_rms, .gs_is_tanh = true, .use_norm = true, .norm_per_hc = true, .grouped_ab = true, .tol = 3.5e-2 },
        .{ .dt = .float16, .mm_dt = .float32, .hc = 4, .d = 256, .rank = 8, .ms = &.{ 1, 8 }, .s_hat = .rms_match, .gs_is_tanh = false, .use_norm = false, .norm_per_hc = false, .grouped_ab = false, .tol = 5e-3 },
    };

    for (cases, 0..) |c, ci_idx| {
        const gs_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gm_h);
        loopFillDeterministic(gs_h, 0x100 + ci_idx, if (c.gs_is_tanh) 0.5 else 1.2);
        loopFillDeterministic(gm_h, 0x200 + ci_idx, 0.3);

        const ab_groups: usize = if (c.grouped_ab) c.hc else 1;
        const a_h = try alloc.alloc(f32, ab_groups * 2 * c.d * c.rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, ab_groups * c.rank * c.d);
        defer alloc.free(b_h);
        loopFillDeterministic(a_h, 0x300 + ci_idx, 0.08);
        loopFillDeterministic(b_h, 0x400 + ci_idx, 0.08);
        loopQuantizeHost(a_h, c.mm_dt);
        loopQuantizeHost(b_h, c.mm_dt);

        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const a_raw_t = if (c.grouped_ab)
            try loopMakeTensor(s, a_h, &.{ @intCast(c.hc), @intCast(2 * c.d), @intCast(c.rank) }, c.mm_dt)
        else
            try loopMakeTensor(s, a_h, &.{ @intCast(2 * c.d), @intCast(c.rank) }, c.mm_dt);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = if (c.grouped_ab)
            try loopMakeTensor(s, b_h, &.{ @intCast(c.hc), @intCast(c.rank), @intCast(c.d) }, c.mm_dt)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(c.rank), @intCast(c.d) }, c.mm_dt);
        defer _ = mlx.mlx_array_free(b_t);

        const nw_len: usize = if (c.norm_per_hc) c.hc * c.d else c.d;
        const nsw_h: ?[]f32 = if (c.use_norm) try alloc.alloc(f32, nw_len) else null;
        defer if (nsw_h) |b| alloc.free(b);
        const naw_h: ?[]f32 = if (c.use_norm) try alloc.alloc(f32, nw_len) else null;
        defer if (naw_h) |b| alloc.free(b);
        if (nsw_h) |b| loopFillDeterministic(b, 0x500 + ci_idx, 0.2);
        if (naw_h) |b| loopFillDeterministic(b, 0x600 + ci_idx, 0.2);

        const nsw_t: ?mlx.mlx_array = if (nsw_h) |b|
            try loopMakeTensor(s, b, if (c.norm_per_hc) &.{ @intCast(c.hc), @intCast(c.d) } else &.{@intCast(c.d)}, .float32)
        else
            null;
        defer if (nsw_t) |t| {
            _ = mlx.mlx_array_free(t);
        };
        const naw_t: ?mlx.mlx_array = if (naw_h) |b|
            try loopMakeTensor(s, b, if (c.norm_per_hc) &.{ @intCast(c.hc), @intCast(c.d) } else &.{@intCast(c.d)}, .float32)
        else
            null;
        defer if (naw_t) |t| {
            _ = mlx.mlx_array_free(t);
        };

        const eb: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = a_t,
            .b = b_t,
            .norm_s_w = nsw_t,
            .norm_a_w = naw_t,
            .s_hat_mode = c.s_hat,
            .gs_is_tanh = c.gs_is_tanh,
        };

        for (c.ms) |m| {
            const n = m * c.hc * c.d;
            const anc_h = try alloc.alloc(f32, n);
            defer alloc.free(anc_h);
            const prv_h = try alloc.alloc(f32, n);
            defer alloc.free(prv_h);
            loopFillDeterministic(anc_h, 0x1000 + ci_idx * 97 + m, 1.5);
            loopFillDeterministic(prv_h, 0x2000 + ci_idx * 97 + m, 1.5);
            loopQuantizeHost(anc_h, c.dt);
            loopQuantizeHost(prv_h, c.dt);

            const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(m), @intCast(c.hc), @intCast(c.d) }, c.dt);
            defer _ = mlx.mlx_array_free(anc_t);
            const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(m), @intCast(c.hc), @intCast(c.d) }, c.dt);
            defer _ = mlx.mlx_array_free(prv_t);

            const out_t = try loop_ops.entryApply(s, anc_t, prv_t, eb);
            defer _ = mlx.mlx_array_free(out_t);
            const got_raw = try loopReadBytes(alloc, out_t);
            defer alloc.free(got_raw);
            const got_f = try loopBytesToF32(alloc, got_raw, c.dt);
            defer alloc.free(got_f);

            // Check f64 CPU reference parity (sample first min(m, 4) rows at dim=5120 to keep host reference fast).
            const ref_rows: usize = if (c.d >= 2048) @min(m, 2) else m;
            const want = try alloc.alloc(f64, ref_rows * c.hc * c.d);
            defer alloc.free(want);
            try loopRefEntryApply(alloc, anc_h[0..want.len], prv_h[0..want.len], gs_h, gm_h, a_h, b_h, nsw_h, naw_h, ref_rows, c.hc, c.d, c.rank, c.grouped_ab, c.norm_per_hc, true, c.s_hat, c.gs_is_tanh, 1e-6, want);
            var max_err: f64 = 0;
            for (got_f[0..want.len], want) |g, w| {
                try testing.expect(std.math.isFinite(g));
                const e = @abs(@as(f64, g) - w);
                if (e > max_err) max_err = e;
            }
            try testing.expect(max_err <= c.tol);

            // Joined M=2..32 row-by-row bitwise parity vs solo M=1!
            if (m >= 2 and m <= 32) {
                const row_bytes = c.hc * c.d * core.itemSize(c.dt);
                const probe_rows: []const usize = if (m <= 8)
                    &.{ 0, m - 1 }
                else
                    &.{ 0, 1, m / 2, m - 1 };
                for (probe_rows) |r| {
                    const a1 = try loopSliceRow(s, anc_t, 0, r);
                    defer _ = mlx.mlx_array_free(a1);
                    const p1 = try loopSliceRow(s, prv_t, 0, r);
                    defer _ = mlx.mlx_array_free(p1);
                    const o1 = try loop_ops.entryApply(s, a1, p1, eb);
                    defer _ = mlx.mlx_array_free(o1);
                    const solo_raw = try loopReadBytes(alloc, o1);
                    defer alloc.free(solo_raw);
                    try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
                }
            }
        }
    }

    // Zero-gate bit-exactness (gs == 0, gm == 0) including negative zero lanes!
    for ([_]core.Dtype{ .bfloat16, .float32 }) |dt| {
        const m: usize = 4;
        const hc: usize = 4;
        const d: usize = 256;
        const anc_h = try alloc.alloc(f32, m * hc * d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, m * hc * d);
        defer alloc.free(prv_h);
        loopFillDeterministic(anc_h, 0x999, 2.0);
        loopFillDeterministic(prv_h, 0x888, 2.0);
        anc_h[0] = -0.0;
        anc_h[17] = -0.0;
        const zeros_g = try alloc.alloc(f32, hc * d);
        defer alloc.free(zeros_g);
        @memset(zeros_g, 0.0);
        const a_h = try alloc.alloc(f32, 2 * d * 8);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, 8 * d);
        defer alloc.free(b_h);
        loopFillDeterministic(a_h, 0x777, 1.0);
        loopFillDeterministic(b_h, 0x666, 1.0);

        const anc_t = try loopMakeTensor(s, anc_h, &.{ m, hc, d }, dt);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ m, hc, d }, dt);
        defer _ = mlx.mlx_array_free(prv_t);
        const zg_t = try loopMakeTensor(s, zeros_g, &.{ hc, d }, .float32);
        defer _ = mlx.mlx_array_free(zg_t);
        const a_raw_t = try loopMakeTensor(s, a_h, &.{ 2 * d, 8 }, .float32);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ 8, d }, .float32);
        defer _ = mlx.mlx_array_free(b_t);

        const out_t = try loop_ops.entryApply(s, anc_t, prv_t, .{ .gs = zg_t, .gm = zg_t, .a_t = a_t, .b = b_t });
        defer _ = mlx.mlx_array_free(out_t);
        const anc_raw = try loopReadBytes(alloc, anc_t);
        defer alloc.free(anc_raw);
        const out_raw = try loopReadBytes(alloc, out_t);
        defer alloc.free(out_raw);
        try testing.expectEqualSlices(u8, anc_raw, out_raw);
    }
}

test "stock loop_ops crossMix: f64 parity across 2D/3D grouped weights, coeff shapes, identity bit-exactness, and joined M=1..32 parity" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const hc: usize = 4;
    const d: usize = 256;
    const rank: usize = 16;
    const m: usize = 16;

    for ([_]struct { dt: core.Dtype, mm_dt: core.Dtype, grouped: bool, coeff_mode: usize, tol: f64 }{
        .{ .dt = .bfloat16, .mm_dt = .bfloat16, .grouped = true, .coeff_mode = 2, .tol = 3.5e-2 },
        .{ .dt = .float32, .mm_dt = .float32, .grouped = true, .coeff_mode = 1, .tol = 1e-4 },
        .{ .dt = .bfloat16, .mm_dt = .float32, .grouped = false, .coeff_mode = 0, .tol = 2.5e-2 },
        .{ .dt = .float32, .mm_dt = .float32, .grouped = false, .coeff_mode = 3, .tol = 1e-4 },
    }) |c| {
        const h_h = try alloc.alloc(f32, m * hc * d);
        defer alloc.free(h_h);
        const src_h = try alloc.alloc(f32, m * hc * d);
        defer alloc.free(src_h);
        const nw_h = try alloc.alloc(f32, hc * d);
        defer alloc.free(nw_h);
        loopFillDeterministic(h_h, 0x3100 + c.coeff_mode, 1.2);
        loopFillDeterministic(src_h, 0x3200 + c.coeff_mode, 1.2);
        loopFillDeterministic(nw_h, 0x3300 + c.coeff_mode, 0.25);
        loopQuantizeHost(h_h, c.dt);
        loopQuantizeHost(src_h, c.dt);

        const ab_g: usize = if (c.grouped) hc else 1;
        const a_h = try alloc.alloc(f32, ab_g * d * rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, ab_g * rank * d);
        defer alloc.free(b_h);
        loopFillDeterministic(a_h, 0x3400 + c.coeff_mode, 0.1);
        loopFillDeterministic(b_h, 0x3500 + c.coeff_mode, 0.1);
        loopQuantizeHost(a_h, c.mm_dt);
        loopQuantizeHost(b_h, c.mm_dt);

        const c_len: usize = switch (c.coeff_mode) {
            0 => 1,
            1 => d,
            2 => hc * d,
            else => hc,
        };
        const dk_h = try alloc.alloc(f32, c_len);
        defer alloc.free(dk_h);
        const gm_h = try alloc.alloc(f32, c_len);
        defer alloc.free(gm_h);
        loopFillDeterministic(dk_h, 0x3600 + c.coeff_mode, 0.2);
        for (dk_h) |*v| v.* += 1.0;
        loopFillDeterministic(gm_h, 0x3700 + c.coeff_mode, 0.35);

        const h_t = try loopMakeTensor(s, h_h, &.{ m, hc, d }, c.dt);
        defer _ = mlx.mlx_array_free(h_t);
        const src_t = try loopMakeTensor(s, src_h, &.{ m, hc, d }, c.dt);
        defer _ = mlx.mlx_array_free(src_t);
        const nw_t = try loopMakeTensor(s, nw_h, &.{ hc, d }, .float32);
        defer _ = mlx.mlx_array_free(nw_t);
        const a_raw_t = if (c.grouped)
            try loopMakeTensor(s, a_h, &.{ hc, d, rank }, c.mm_dt)
        else
            try loopMakeTensor(s, a_h, &.{ d, rank }, c.mm_dt);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = if (c.grouped)
            try loopMakeTensor(s, b_h, &.{ hc, rank, d }, c.mm_dt)
        else
            try loopMakeTensor(s, b_h, &.{ rank, d }, c.mm_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const dk_t = switch (c.coeff_mode) {
            0 => try loopMakeTensor(s, dk_h, &.{1}, .float32),
            1 => try loopMakeTensor(s, dk_h, &.{d}, .float32),
            2 => try loopMakeTensor(s, dk_h, &.{ hc, d }, .float32),
            else => try loopMakeTensor(s, dk_h, &.{ hc, 1 }, .float32),
        };
        defer _ = mlx.mlx_array_free(dk_t);
        const gm_t = switch (c.coeff_mode) {
            0 => try loopMakeTensor(s, gm_h, &.{1}, .float32),
            1 => try loopMakeTensor(s, gm_h, &.{d}, .float32),
            2 => try loopMakeTensor(s, gm_h, &.{ hc, d }, .float32),
            else => try loopMakeTensor(s, gm_h, &.{ hc, 1 }, .float32),
        };
        defer _ = mlx.mlx_array_free(gm_t);

        const cb: loop_ops.CrossMixBuffers = .{ .a_t = a_t, .b = b_t, .one_plus_dk = dk_t, .gamma = gm_t, .norm_w = nw_t };
        const out_t = try loop_ops.crossMix(s, h_t, src_t, cb);
        defer _ = mlx.mlx_array_free(out_t);
        const got_raw = try loopReadBytes(alloc, out_t);
        defer alloc.free(got_raw);
        const got_f = try loopBytesToF32(alloc, got_raw, c.dt);
        defer alloc.free(got_f);

        // Verify crossMixInto matches crossMix bit-for-bit on a separate writable copy of h_t.
        const h_copy = try loopMakeTensor(s, h_h, &.{ m, hc, d }, c.dt);
        defer _ = mlx.mlx_array_free(h_copy);
        const out_ip = try loop_ops.crossMixInto(s, h_copy, src_t, cb);
        defer _ = mlx.mlx_array_free(out_ip);
        const ip_raw = try loopReadBytes(alloc, out_ip);
        defer alloc.free(ip_raw);
        try testing.expectEqualSlices(u8, got_raw, ip_raw);

        // Exact f64 CPU reference check.
        const u_buf = try alloc.alloc(f64, d);
        defer alloc.free(u_buf);
        const mid = try alloc.alloc(f64, rank);
        defer alloc.free(mid);
        var max_err: f64 = 0;
        for (0..m) |r| {
            for (0..hc) |h| {
                const base = (r * hc + h) * d;
                var ss: f64 = 0;
                for (0..d) |i| {
                    const v: f64 = src_h[base + i];
                    ss += v * v;
                }
                const rms = @sqrt(ss / @as(f64, @floatFromInt(d)) + 1e-6);
                for (0..d) |i| u_buf[i] = (@as(f64, src_h[base + i]) / rms) * (1.0 + @as(f64, nw_h[h * d + i]));
                const a_off = if (c.grouped) h * d * rank else 0;
                const b_off = if (c.grouped) h * rank * d else 0;
                for (0..rank) |k| {
                    var acc: f64 = 0;
                    for (0..d) |i| acc += u_buf[i] * @as(f64, a_h[a_off + i * rank + k]);
                    mid[k] = acc;
                }
                for (0..d) |j| {
                    var dv: f64 = 0;
                    for (0..rank) |k| dv += mid[k] * @as(f64, b_h[b_off + k * d + j]);
                    const ci_i: usize = switch (c.coeff_mode) {
                        0 => 0,
                        1 => j,
                        2 => h * d + j,
                        else => h,
                    };
                    const want = @as(f64, dk_h[ci_i]) * @as(f64, h_h[base + j]) + @as(f64, gm_h[ci_i]) * dv;
                    const err = @abs(@as(f64, got_f[base + j]) - want);
                    if (err > max_err) max_err = err;
                }
            }
        }
        try testing.expect(max_err <= c.tol);

        // Joined M=16 row-by-row bitwise parity vs solo M=1!
        const row_bytes = hc * d * core.itemSize(c.dt);
        for ([_]usize{ 0, 5, 15 }) |r| {
            const h1 = try loopSliceRow(s, h_t, 0, r);
            defer _ = mlx.mlx_array_free(h1);
            const s1 = try loopSliceRow(s, src_t, 0, r);
            defer _ = mlx.mlx_array_free(s1);
            const o1 = try loop_ops.crossMix(s, h1, s1, cb);
            defer _ = mlx.mlx_array_free(o1);
            const solo_raw = try loopReadBytes(alloc, o1);
            defer alloc.free(solo_raw);
            try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
        }
    }

    // Identity bit-exactness (one_plus_dk == 1, gamma == 0) including -0.0.
    const h_h = try alloc.alloc(f32, 2 * hc * d);
    defer alloc.free(h_h);
    loopFillDeterministic(h_h, 0x3900, 1.5);
    h_h[0] = -0.0;
    const h_t = try loopMakeTensor(s, h_h, &.{ 2, hc, d }, .bfloat16);
    defer _ = mlx.mlx_array_free(h_t);
    const a_h = try alloc.alloc(f32, d * 8);
    defer alloc.free(a_h);
    const b_h = try alloc.alloc(f32, 8 * d);
    defer alloc.free(b_h);
    loopFillDeterministic(a_h, 0x3901, 0.5);
    loopFillDeterministic(b_h, 0x3902, 0.5);
    const a_raw_t = try loopMakeTensor(s, a_h, &.{ d, 8 }, .float32);
    defer _ = mlx.mlx_array_free(a_raw_t);
    const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
    defer _ = mlx.mlx_array_free(a_t);
    const b_t = try loopMakeTensor(s, b_h, &.{ 8, d }, .float32);
    defer _ = mlx.mlx_array_free(b_t);
    const one_t = try loopMakeTensor(s, &[_]f32{1.0}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(one_t);
    const zero_t = try loopMakeTensor(s, &[_]f32{0.0}, &.{1}, .float32);
    defer _ = mlx.mlx_array_free(zero_t);

    const id_out = try loop_ops.crossMix(s, h_t, h_t, .{ .a_t = a_t, .b = b_t, .one_plus_dk = one_t, .gamma = zero_t });
    defer _ = mlx.mlx_array_free(id_out);
    const h_raw = try loopReadBytes(alloc, h_t);
    defer alloc.free(h_raw);
    const id_raw = try loopReadBytes(alloc, id_out);
    defer alloc.free(id_raw);
    try testing.expectEqualSlices(u8, h_raw, id_raw);
}

test "stock loop_ops loopCdHidden: f64 parity, mixed thinking_mask bit-exactness, per_stream vs global RMS, and wide M>32" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const mask_mix: u32 = 0xA55A_C33C;
    const Case = struct { dt: core.Dtype, m: usize, hc: usize, d: usize, omega: f32, mask: u32, mode: loop_ops.CdRmsMode, tol: f64 };
    const cases = [_]Case{
        .{ .dt = .bfloat16, .m = 1, .hc = 4, .d = 256, .omega = 0.6, .mask = 1, .mode = .per_stream, .tol = 2e-2 },
        .{ .dt = .float32, .m = 8, .hc = 4, .d = 256, .omega = 0.6, .mask = mask_mix, .mode = .per_stream, .tol = 2e-5 },
        .{ .dt = .bfloat16, .m = 32, .hc = 4, .d = 256, .omega = 0.75, .mask = mask_mix, .mode = .per_stream, .tol = 2.5e-2 },
        .{ .dt = .bfloat16, .m = 32, .hc = 4, .d = 5120, .omega = 0.5, .mask = mask_mix, .mode = .per_stream, .tol = 2.5e-2 },
        .{ .dt = .bfloat16, .m = 32, .hc = 4, .d = 256, .omega = 0.75, .mask = mask_mix, .mode = .global, .tol = 2.5e-2 },
        .{ .dt = .bfloat16, .m = 4, .hc = 4, .d = 2560, .omega = 0.6, .mask = 0b0101, .mode = .global, .tol = 2.5e-2 }, // W=10240 > 8192 2-pass fallback
        .{ .dt = .float32, .m = 8, .hc = 4, .d = 256, .omega = 0.75, .mask = mask_mix, .mode = .global, .tol = 2e-5 },
        .{ .dt = .float16, .m = 8, .hc = 4, .d = 256, .omega = 0.4, .mask = mask_mix, .mode = .per_stream, .tol = 3e-3 },
        // Wide prefill L > 32 with apply-all (0xFFFFFFFF) and apply-none (0).
        .{ .dt = .bfloat16, .m = 64, .hc = 4, .d = 256, .omega = 0.5, .mask = 0xFFFF_FFFF, .mode = .per_stream, .tol = 2.5e-2 },
        .{ .dt = .bfloat16, .m = 64, .hc = 4, .d = 256, .omega = 0.5, .mask = 0, .mode = .per_stream, .tol = 0.0 },
        // omega == 0 bit-exact pass-through even with all-ones mask.
        .{ .dt = .bfloat16, .m = 8, .hc = 4, .d = 256, .omega = 0.0, .mask = 0xFFFF_FFFF, .mode = .per_stream, .tol = 0.0 },
    };

    for (cases, 0..) |c, idx| {
        const n = c.m * c.hc * c.d;
        const fin_h = try alloc.alloc(f32, n);
        defer alloc.free(fin_h);
        const ref_h = try alloc.alloc(f32, n);
        defer alloc.free(ref_h);
        loopFillDeterministic(fin_h, 0x4100 + idx, 1.5);
        loopFillDeterministic(ref_h, 0x4200 + idx, 1.5);
        fin_h[0] = -0.0;
        loopQuantizeHost(fin_h, c.dt);
        loopQuantizeHost(ref_h, c.dt);

        const fin_t = try loopMakeTensor(s, fin_h, &.{ @intCast(c.m), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(fin_t);
        const ref_t = try loopMakeTensor(s, ref_h, &.{ @intCast(c.m), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(ref_t);

        const out_t = if (c.mode == .per_stream)
            try loop_ops.loopCdHidden(s, fin_t, ref_t, c.omega, c.mask)
        else
            try loop_ops.loopCdHiddenMode(s, fin_t, ref_t, c.omega, c.mask, .global, 1e-6);
        defer _ = mlx.mlx_array_free(out_t);

        const fin_raw = try loopReadBytes(alloc, fin_t);
        defer alloc.free(fin_raw);
        const out_raw = try loopReadBytes(alloc, out_t);
        defer alloc.free(out_raw);
        const got_f = try loopBytesToF32(alloc, out_raw, c.dt);
        defer alloc.free(got_f);

        const want = try alloc.alloc(f64, n);
        defer alloc.free(want);
        loopRefCdHidden(fin_h, ref_h, c.m, c.hc, c.d, c.omega, c.mask, c.mode, 1e-6, want);

        const row_bytes = c.hc * c.d * core.itemSize(c.dt);
        var max_err: f64 = 0;
        for (0..c.m) |r| {
            const on = (c.omega != 0.0) and (c.mask == 0xFFFF_FFFF or (r < 32 and ((c.mask >> @intCast(r)) & 1) != 0));
            if (!on) {
                // Masked-off row MUST be bit-for-bit identical to final_h!
                try testing.expectEqualSlices(u8, fin_raw[r * row_bytes .. (r + 1) * row_bytes], out_raw[r * row_bytes .. (r + 1) * row_bytes]);
            } else {
                const base = r * c.hc * c.d;
                for (0..c.hc * c.d) |k| {
                    const e = @abs(@as(f64, got_f[base + k]) - want[base + k]);
                    if (e > max_err) max_err = e;
                }
            }
        }
        try testing.expect(max_err <= c.tol);

        // Masked-on rows match solo M=1 bit-for-bit!
        if (c.m >= 8 and c.m <= 32 and c.omega != 0.0) {
            for ([_]usize{ 2, 3, 7 }) |r| {
                if (((c.mask >> @intCast(r)) & 1) == 0) continue;
                const f1 = try loopSliceRow(s, fin_t, 0, r);
                defer _ = mlx.mlx_array_free(f1);
                const r1 = try loopSliceRow(s, ref_t, 0, r);
                defer _ = mlx.mlx_array_free(r1);
                const o1 = try loop_ops.loopCdHiddenMode(s, f1, r1, c.omega, 1, c.mode, 1e-6);
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, out_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }
}

test "stock loop_ops Into: entryUpMixInto, entryApplyInto, loopCdHiddenInto, loopCdHiddenModeInto match returning APIs bit-for-bit with 0 late PSOs" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    for ([_]core.Dtype{ .bfloat16, .float32 }) |dt| {
        try loop_ops.warmLoopPipelines(s, dt);
    }

    const was_sealed = core.sealed;
    core.sealed = true;
    defer core.sealed = was_sealed;
    const p0 = core.pipelines;

    for ([_]core.Dtype{ .bfloat16, .float32 }) |dt| {
        const m: usize = 4;
        const hc: usize = 4;
        const d: usize = 64;
        const r: usize = 8;
        const n = m * hc * d;

        const anc_h = try alloc.alloc(f32, n);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, n);
        defer alloc.free(prv_h);
        const gs_h = try alloc.alloc(f32, hc * d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, hc * d);
        defer alloc.free(gm_h);
        const a_h = try alloc.alloc(f32, 2 * d * r);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, r * d);
        defer alloc.free(b_h);
        loopFillDeterministic(anc_h, 0xA101, 1.4);
        loopFillDeterministic(prv_h, 0xA202, 1.4);
        loopFillDeterministic(gs_h, 0xA303, 0.4);
        loopFillDeterministic(gm_h, 0xA404, 0.3);
        loopFillDeterministic(a_h, 0xA505, 0.15);
        loopFillDeterministic(b_h, 0xA606, 0.15);

        const anc_t = try loopMakeTensor(s, anc_h, &.{ m, hc, d }, dt);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ m, hc, d }, dt);
        defer _ = mlx.mlx_array_free(prv_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ hc, d }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ hc, d }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        // Build pre-transposed [r, 2*d] directly so load-time prepareLoraAT doesn't compile an unwarmed transpose under seal.
        const a_t = try loopMakeTensor(s, a_h, &.{ r, 2 * d }, .float32);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ r, d }, .float32);
        defer _ = mlx.mlx_array_free(b_t);

        for ([_]bool{ false, true }) |delta_rms| {
            const eb: loop_ops.EntryBuffers = .{
                .gs = gs_t,
                .gm = gm_t,
                .a_t = a_t,
                .b = b_t,
                .gs_is_tanh = true,
                .delta_rms_match = delta_rms,
            };
            const ref_out = try loop_ops.entryApply(s, anc_t, prv_t, eb);
            defer _ = mlx.mlx_array_free(ref_out);
            const ref_raw = try loopReadBytes(alloc, ref_out);
            defer alloc.free(ref_raw);

            // 1. Direct write into oversized flat [cap, 1] pre-allocated buffer (matching PassFixed layout).
            const cap_elems = n + 32;
            const zero_cap = try alloc.alloc(f32, cap_elems);
            defer alloc.free(zero_cap);
            @memset(zero_cap, 3.25);
            const flat_dst = try loopMakeTensor(s, zero_cap, &.{ @intCast(cap_elems), 1 }, dt);
            defer _ = mlx.mlx_array_free(flat_dst);
            const flat_ptr = mlx.engine.storePointer(flat_dst);
            try testing.expect(try loop_ops.entryApplyInto(s, flat_dst, anc_t, prv_t, eb));
            try testing.expectEqual(flat_ptr, mlx.engine.storePointer(flat_dst));
            const flat_raw = try loopReadBytes(alloc, flat_dst);
            defer alloc.free(flat_raw);
            try testing.expectEqualSlices(u8, ref_raw, flat_raw[0..ref_raw.len]);

            // 2. Direct in-place write over sole `prev` tensor (zero output allocation on non-fixed arena).
            const prv_ip = try loopMakeTensor(s, prv_h, &.{ m, hc, d }, dt);
            defer _ = mlx.mlx_array_free(prv_ip);
            const prv_ptr = mlx.engine.storePointer(prv_ip);
            try testing.expect(try loop_ops.entryApplyInto(s, prv_ip, anc_t, prv_ip, eb));
            try testing.expectEqual(prv_ptr, mlx.engine.storePointer(prv_ip));
            const ip_raw = try loopReadBytes(alloc, prv_ip);
            defer alloc.free(ip_raw);
            try testing.expectEqualSlices(u8, ref_raw, ip_raw);

            // 3. Non-sole destination returns false without mutating destination bytes.
            var alias = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(alias);
            try mlx.check(mlx.mlx_array_set(&alias, flat_dst));
            try testing.expect(!(try loop_ops.entryApplyInto(s, flat_dst, anc_t, prv_t, eb)));
        }

        // 4. LoopCD-Hidden Into: distinct flat dest, in-place over final_h, mixed mask, .global, and omega == 0.
        for ([_]struct { omega: f32, mask: u32, mode: loop_ops.CdRmsMode }{
            .{ .omega = 0.15, .mask = 0b0101, .mode = .per_stream },
            .{ .omega = 0.25, .mask = 0xFFFF_FFFF, .mode = .global },
            .{ .omega = 0.0, .mask = 0xFFFF_FFFF, .mode = .per_stream },
        }) |cc| {
            const ref_cd = try loop_ops.loopCdHiddenMode(s, prv_t, anc_t, cc.omega, cc.mask, cc.mode, 1e-6);
            defer _ = mlx.mlx_array_free(ref_cd);
            const ref_raw = try loopReadBytes(alloc, ref_cd);
            defer alloc.free(ref_raw);

            const cap_elems = n + 16;
            const zbuf = try alloc.alloc(f32, cap_elems);
            defer alloc.free(zbuf);
            @memset(zbuf, 0.0);
            const flat_dst = try loopMakeTensor(s, zbuf, &.{ @intCast(cap_elems), 1 }, dt);
            defer _ = mlx.mlx_array_free(flat_dst);
            const flat_ptr = mlx.engine.storePointer(flat_dst);
            try testing.expect(try loop_ops.loopCdHiddenModeInto(s, flat_dst, prv_t, anc_t, cc.omega, cc.mask, cc.mode, 1e-6));
            try testing.expectEqual(flat_ptr, mlx.engine.storePointer(flat_dst));
            const flat_raw = try loopReadBytes(alloc, flat_dst);
            defer alloc.free(flat_raw);
            try testing.expectEqualSlices(u8, ref_raw, flat_raw[0..ref_raw.len]);

            const ip_fin = try loopMakeTensor(s, prv_h, &.{ m, hc, d }, dt);
            defer _ = mlx.mlx_array_free(ip_fin);
            const ip_ptr = mlx.engine.storePointer(ip_fin);
            if (cc.mode == .per_stream) {
                try testing.expect(try loop_ops.loopCdHiddenModeInto(s, ip_fin, ip_fin, anc_t, cc.omega, cc.mask, cc.mode, 1e-6));
                try testing.expectEqual(ip_ptr, mlx.engine.storePointer(ip_fin));
                const ip_raw = try loopReadBytes(alloc, ip_fin);
                defer alloc.free(ip_raw);
                try testing.expectEqualSlices(u8, ref_raw, ip_raw);
            } else {
                // `.global` reshapes `[m, hc, d]` -> `[m, 1, hc*d]`, so aliased `ip_fin` declines in-place cleanly without COW.
                try testing.expect(!(try loop_ops.loopCdHiddenModeInto(s, ip_fin, ip_fin, anc_t, cc.omega, cc.mask, cc.mode, 1e-6)));
                try testing.expectEqual(ip_ptr, mlx.engine.storePointer(ip_fin));
            }
        }

        // 5. Same-store non-zero-offset slice on omega == 0 must NOT falsely short-circuit!
        {
            const two_rows = try loopMakeTensor(s, prv_h, &.{ m, hc, d }, dt);
            defer _ = mlx.mlx_array_free(two_rows);
            const row0 = try loopSliceRow(s, two_rows, 0, 0);
            defer _ = mlx.mlx_array_free(row0);
            const row1 = try loopSliceRow(s, two_rows, 0, 1);
            defer _ = mlx.mlx_array_free(row1);
            try testing.expect(!(try loop_ops.loopCdHiddenInto(s, row1, row0, row0, 0.0, 0xFFFF_FFFF)));
        }

        // 6. Validation errors: too-small destination or mismatched dtype.
        const tiny_dst = try loopMakeTensor(s, anc_h[0..d], &.{ 1, d }, dt);
        defer _ = mlx.mlx_array_free(tiny_dst);
        try expectError(error.TensorShape, loop_ops.loopCdHiddenInto(s, tiny_dst, prv_t, anc_t, 0.15, 0xFFFF_FFFF));
        try expectError(error.TensorShape, loop_ops.entryApplyInto(s, tiny_dst, anc_t, prv_t, .{ .gs = gs_t, .gm = gm_t, .a_t = a_t, .b = b_t }));
    }

    // Zero late Metal pipeline compilations across all Into variants!
    try testing.expectEqual(p0, core.pipelines);
}

test "stock loop_ops loraAdd: trainer vs sushi rounding, 2D and grouped 3D, pre-folded bf16, zero-B bit-exactness, and joined M=1..32 parity" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();
    const exact = mlx.engine.exactF32();
    defer exact.end();

    const in_dim: usize = 128;
    const rank: usize = 16;
    const out_dim: usize = 192;
    const groups: usize = 4;

    // 1. 2D LoRA (f32 trainer, f32 sushi, pre-folded bf16 scale=1.0) across decode M=1, joined M=16,32, prefill M=128.
    for ([_]struct { dt: core.Dtype, w_dt: core.Dtype, round: loop_ops.Round, scale: f32, tol: f64 }{
        .{ .dt = .bfloat16, .w_dt = .float32, .round = .trainer, .scale = 0.25, .tol = 2e-2 },
        .{ .dt = .bfloat16, .w_dt = .float32, .round = .sushi, .scale = 0.25, .tol = 2e-2 },
        .{ .dt = .float32, .w_dt = .float32, .round = .trainer, .scale = 0.5, .tol = 1e-4 },
        .{ .dt = .bfloat16, .w_dt = .bfloat16, .round = .sushi, .scale = 1.0, .tol = 3e-2 },
    }) |c| {
        const a_h = try alloc.alloc(f32, in_dim * rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, rank * out_dim);
        defer alloc.free(b_h);
        loopFillDeterministic(a_h, 0x5100, 0.15);
        loopFillDeterministic(b_h, 0x5200, 0.15);
        loopQuantizeHost(a_h, c.w_dt);
        loopQuantizeHost(b_h, c.w_dt);
        const a_raw_t = try loopMakeTensor(s, a_h, &.{ in_dim, rank }, c.w_dt);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ rank, out_dim }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const pair: loop_ops.LoraPair = .{ .a_t = a_t, .b = b_t, .scale = c.scale, .round = c.round };

        for ([_]usize{ 1, 16, 32, 128 }) |m| {
            const x_h = try alloc.alloc(f32, m * in_dim);
            defer alloc.free(x_h);
            const base_h = try alloc.alloc(f32, m * out_dim);
            defer alloc.free(base_h);
            loopFillDeterministic(x_h, 0x5300 + m, 1.0);
            loopFillDeterministic(base_h, 0x5400 + m, 1.0);
            loopQuantizeHost(x_h, c.dt);
            loopQuantizeHost(base_h, c.dt);

            const x_t = try loopMakeTensor(s, x_h, &.{ @intCast(m), in_dim }, c.dt);
            defer _ = mlx.mlx_array_free(x_t);
            const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(m), out_dim }, c.dt);
            defer _ = mlx.mlx_array_free(base_t);

            const out_t = try loop_ops.loraAdd(s, base_t, x_t, pair);
            defer _ = mlx.mlx_array_free(out_t);
            const got_raw = try loopReadBytes(alloc, out_t);
            defer alloc.free(got_raw);
            const got_f = try loopBytesToF32(alloc, got_raw, c.dt);
            defer alloc.free(got_f);

            // Verify loraAddInto matches loraAdd bit-for-bit on a separate writable base copy,
            // and shared-input loraDown + loraUpAddInto matches bit-for-bit.
            const base_ip = try loopMakeTensor(s, base_h, &.{ @intCast(m), out_dim }, c.dt);
            defer _ = mlx.mlx_array_free(base_ip);
            const out_ip = try loop_ops.loraAddInto(s, base_ip, x_t, pair);
            defer _ = mlx.mlx_array_free(out_ip);
            const ip_raw = try loopReadBytes(alloc, out_ip);
            defer alloc.free(ip_raw);
            try testing.expectEqualSlices(u8, got_raw, ip_raw);

            const mid_t = try loop_ops.loraDown(s, x_t, a_t);
            defer _ = mlx.mlx_array_free(mid_t);
            const base_ip2 = try loopMakeTensor(s, base_h, &.{ @intCast(m), out_dim }, c.dt);
            defer _ = mlx.mlx_array_free(base_ip2);
            const out_ip2 = try loop_ops.loraUpAddInto(s, base_ip2, mid_t, b_t, c.scale, c.round, null);
            defer _ = mlx.mlx_array_free(out_ip2);
            const ip2_raw = try loopReadBytes(alloc, out_ip2);
            defer alloc.free(ip2_raw);
            try testing.expectEqualSlices(u8, got_raw, ip2_raw);

            // Check f64 reference on first min(m, 8) rows.
            const ref_m = @min(m, 8);
            var mid: [rank]f64 = undefined;
            var max_err: f64 = 0;
            for (0..ref_m) |r| {
                for (0..rank) |k| {
                    var acc: f64 = 0;
                    for (0..in_dim) |i| acc += @as(f64, x_h[r * in_dim + i]) * @as(f64, a_h[i * rank + k]);
                    mid[k] = acc;
                }
                for (0..out_dim) |j| {
                    var dv: f64 = 0;
                    for (0..rank) |k| dv += mid[k] * @as(f64, b_h[k * out_dim + j]);
                    const want = @as(f64, base_h[r * out_dim + j]) + @as(f64, c.scale) * dv;
                    const err = @abs(@as(f64, got_f[r * out_dim + j]) - want);
                    if (err > max_err) max_err = err;
                }
            }
            try testing.expect(max_err <= c.tol);

            // Joined M=16, 32 bitwise parity vs solo M=1!
            if (m == 16 or m == 32) {
                const row_bytes = out_dim * core.itemSize(c.dt);
                for ([_]usize{ 0, m / 2, m - 1 }) |r| {
                    const x1 = try loopSliceRow(s, x_t, 0, r);
                    defer _ = mlx.mlx_array_free(x1);
                    const b1 = try loopSliceRow(s, base_t, 0, r);
                    defer _ = mlx.mlx_array_free(b1);
                    const o1 = try loop_ops.loraAdd(s, b1, x1, pair);
                    defer _ = mlx.mlx_array_free(o1);
                    const solo_raw = try loopReadBytes(alloc, o1);
                    defer alloc.free(solo_raw);
                    try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
                }
            }
        }
    }

    // 2. Grouped 3D LoRA `[G, r, in]/[G, r, out]` with `[G, M, in]` (G = 4 & G = 8; M = 1, 16, 32, 128).
    for ([_]usize{ groups, 8 }) |g_cnt| {
        const a_h = try alloc.alloc(f32, g_cnt * in_dim * rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, g_cnt * rank * out_dim);
        defer alloc.free(b_h);
        loopFillDeterministic(a_h, 0x5500 + g_cnt, 0.15);
        loopFillDeterministic(b_h, 0x5600 + g_cnt, 0.15);
        const a_raw_t = try loopMakeTensor(s, a_h, &.{ @intCast(g_cnt), in_dim, rank }, .float32);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ @intCast(g_cnt), rank, out_dim }, .float32);
        defer _ = mlx.mlx_array_free(b_t);
        const pair: loop_ops.LoraPair = .{ .a_t = a_t, .b = b_t, .scale = 0.25, .round = .trainer };

        const ms_g: []const usize = if (g_cnt == 4) &.{ 1, 16, 32, 128 } else &.{ 1, 32, 128 };
        for (ms_g) |m| {
            const x_h = try alloc.alloc(f32, g_cnt * m * in_dim);
            defer alloc.free(x_h);
            const base_h = try alloc.alloc(f32, g_cnt * m * out_dim);
            defer alloc.free(base_h);
            loopFillDeterministic(x_h, 0x5700 + m + g_cnt, 1.0);
            loopFillDeterministic(base_h, 0x5800 + m + g_cnt, 1.0);
            loopQuantizeHost(x_h, .bfloat16);
            loopQuantizeHost(base_h, .bfloat16);
            const x_t = try loopMakeTensor(s, x_h, &.{ @intCast(g_cnt), @intCast(m), in_dim }, .bfloat16);
            defer _ = mlx.mlx_array_free(x_t);
            const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(g_cnt), @intCast(m), out_dim }, .bfloat16);
            defer _ = mlx.mlx_array_free(base_t);

            const out_t = try loop_ops.loraAdd(s, base_t, x_t, pair);
            defer _ = mlx.mlx_array_free(out_t);
            const got_raw = try loopReadBytes(alloc, out_t);
            defer alloc.free(got_raw);
            const got_f = try loopBytesToF32(alloc, got_raw, .bfloat16);
            defer alloc.free(got_f);

            const ref_m = @min(m, 4);
            var mid: [rank]f64 = undefined;
            var max_err: f64 = 0;
            for (0..g_cnt) |g| {
                for (0..ref_m) |r| {
                    for (0..rank) |k| {
                        var acc: f64 = 0;
                        for (0..in_dim) |i| acc += @as(f64, x_h[(g * m + r) * in_dim + i]) * @as(f64, a_h[(g * in_dim + i) * rank + k]);
                        mid[k] = acc;
                    }
                    for (0..out_dim) |j| {
                        var dv: f64 = 0;
                        for (0..rank) |k| dv += mid[k] * @as(f64, b_h[(g * rank + k) * out_dim + j]);
                        const want = @as(f64, base_h[(g * m + r) * out_dim + j]) + 0.25 * dv;
                        const err = @abs(@as(f64, got_f[(g * m + r) * out_dim + j]) - want);
                        if (err > max_err) max_err = err;
                    }
                }
            }
            try testing.expect(max_err <= 2e-2);

            if (m == 16 or m == 32) {
                const row_bytes = out_dim * core.itemSize(.bfloat16);
                for ([_]usize{ 0, m - 1 }) |r| {
                    const x1 = try loopSliceRow(s, x_t, 1, r);
                    defer _ = mlx.mlx_array_free(x1);
                    const b1 = try loopSliceRow(s, base_t, 1, r);
                    defer _ = mlx.mlx_array_free(b1);
                    const o1 = try loop_ops.loraAdd(s, b1, x1, pair);
                    defer _ = mlx.mlx_array_free(o1);
                    const solo_raw = try loopReadBytes(alloc, o1);
                    defer alloc.free(solo_raw);
                    for (0..g_cnt) |g| {
                        try testing.expectEqualSlices(
                            u8,
                            solo_raw[g * row_bytes .. (g + 1) * row_bytes],
                            got_raw[(g * m + r) * row_bytes .. (g * m + r + 1) * row_bytes],
                        );
                    }
                }
            }
        }
    }

    // 3. Exact .trainer vs .sushi rounding distinction (1 bf16 ULP difference on crafted exact inputs).
    {
        var x_v: [16]f32 = @splat(0.0);
        x_v[0] = 1.0;
        var a_v: [16 * 2]f32 = @splat(0.0);
        a_v[0] = 1.0;
        var b_v: [2 * 16]f32 = @splat(0.0);
        b_v[0] = 0.00391;
        var base_v: [16]f32 = @splat(1.0);

        const x_t = try loopMakeTensor(s, &x_v, &.{ 1, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(x_t);
        const base_t = try loopMakeTensor(s, &base_v, &.{ 1, 16 }, .bfloat16);
        defer _ = mlx.mlx_array_free(base_t);
        const a_raw_t = try loopMakeTensor(s, &a_v, &.{ 16, 2 }, .float32);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, &b_v, &.{ 2, 16 }, .float32);
        defer _ = mlx.mlx_array_free(b_t);

        const tr_out = try loop_ops.loraAdd(s, base_t, x_t, .{ .a_t = a_t, .b = b_t, .scale = 1.0, .round = .trainer });
        defer _ = mlx.mlx_array_free(tr_out);
        const su_out = try loop_ops.loraAdd(s, base_t, x_t, .{ .a_t = a_t, .b = b_t, .scale = 1.0, .round = .sushi });
        defer _ = mlx.mlx_array_free(su_out);

        const tr_raw = try loopReadBytes(alloc, tr_out);
        defer alloc.free(tr_raw);
        const su_raw = try loopReadBytes(alloc, su_out);
        defer alloc.free(su_raw);
        const tr_f = try loopBytesToF32(alloc, tr_raw, .bfloat16);
        defer alloc.free(tr_f);
        const su_f = try loopBytesToF32(alloc, su_raw, .bfloat16);
        defer alloc.free(su_f);

        try testing.expectEqual(loopRoundBf16ToF32(1.0 + 0.00391), tr_f[0]);
        try testing.expectEqual(loopRoundBf16ToF32(1.0 + loopRoundBf16ToF32(0.00391)), su_f[0]);
        try testing.expect(tr_f[0] != su_f[0]);
    }

    // 4. Odd-K scalar fallback (K = 35, not a multiple of 4) + Zero B bit-exactness.
    {
        const odd_k: usize = 35;
        const odd_r: usize = 6;
        const odd_n: usize = 19;
        var ox: [4 * odd_k]f32 = undefined;
        var ob: [4 * odd_n]f32 = undefined;
        var oa: [odd_k * odd_r]f32 = undefined;
        var obw: [odd_r * odd_n]f32 = undefined;
        loopFillDeterministic(&ox, 0x5850, 1.0);
        loopFillDeterministic(&ob, 0x5851, 1.0);
        loopFillDeterministic(&oa, 0x5852, 0.2);
        loopFillDeterministic(&obw, 0x5853, 0.2);
        const ox_t = try loopMakeTensor(s, &ox, &.{ 4, odd_k }, .float32);
        defer _ = mlx.mlx_array_free(ox_t);
        const ob_t = try loopMakeTensor(s, &ob, &.{ 4, odd_n }, .float32);
        defer _ = mlx.mlx_array_free(ob_t);
        const oa_raw = try loopMakeTensor(s, &oa, &.{ odd_k, odd_r }, .float32);
        defer _ = mlx.mlx_array_free(oa_raw);
        const oa_t = try loop_ops.prepareLoraAT(s, oa_raw);
        defer _ = mlx.mlx_array_free(oa_t);
        const obw_t = try loopMakeTensor(s, &obw, &.{ odd_r, odd_n }, .float32);
        defer _ = mlx.mlx_array_free(obw_t);
        const odd_out = try loop_ops.loraAdd(s, ob_t, ox_t, .{ .a_t = oa_t, .b = obw_t, .scale = 0.5, .round = .trainer });
        defer _ = mlx.mlx_array_free(odd_out);
        const odd_raw = try loopReadBytes(alloc, odd_out);
        defer alloc.free(odd_raw);
        const odd_f = try loopBytesToF32(alloc, odd_raw, .float32);
        defer alloc.free(odd_f);
        var max_err: f64 = 0;
        for (0..4) |r| {
            var mid: [odd_r]f64 = undefined;
            for (0..odd_r) |k| {
                var acc: f64 = 0;
                for (0..odd_k) |i| acc += @as(f64, ox[r * odd_k + i]) * @as(f64, oa[i * odd_r + k]);
                mid[k] = acc;
            }
            for (0..odd_n) |j| {
                var dv: f64 = 0;
                for (0..odd_r) |k| dv += mid[k] * @as(f64, obw[k * odd_n + j]);
                const err = @abs(@as(f64, odd_f[r * odd_n + j]) - (@as(f64, ob[r * odd_n + j]) + 0.5 * dv));
                if (err > max_err) max_err = err;
            }
        }
        try testing.expect(max_err <= 1e-4);
    }

    // 5. Zero B bit-exactness (both zero=false with all-zero B and zero=true).
    {
        const x_h = try alloc.alloc(f32, 4 * in_dim);
        defer alloc.free(x_h);
        const base_h = try alloc.alloc(f32, 4 * out_dim);
        defer alloc.free(base_h);
        const a_h = try alloc.alloc(f32, in_dim * rank);
        defer alloc.free(a_h);
        const zb_h = try alloc.alloc(f32, rank * out_dim);
        defer alloc.free(zb_h);
        loopFillDeterministic(x_h, 0x5900, 1.5);
        loopFillDeterministic(base_h, 0x5901, 1.5);
        base_h[0] = -0.0;
        loopFillDeterministic(a_h, 0x5902, 0.5);
        @memset(zb_h, 0.0);

        const x_t = try loopMakeTensor(s, x_h, &.{ 4, in_dim }, .bfloat16);
        defer _ = mlx.mlx_array_free(x_t);
        const base_t = try loopMakeTensor(s, base_h, &.{ 4, out_dim }, .bfloat16);
        defer _ = mlx.mlx_array_free(base_t);
        const a_raw_t = try loopMakeTensor(s, a_h, &.{ in_dim, rank }, .float32);
        defer _ = mlx.mlx_array_free(a_raw_t);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw_t);
        defer _ = mlx.mlx_array_free(a_t);
        const zb_t = try loopMakeTensor(s, zb_h, &.{ rank, out_dim }, .float32);
        defer _ = mlx.mlx_array_free(zb_t);

        const base_raw = try loopReadBytes(alloc, base_t);
        defer alloc.free(base_raw);
        for ([_]struct { round: loop_ops.Round, zero: bool }{
            .{ .round = .trainer, .zero = false },
            .{ .round = .sushi, .zero = false },
            .{ .round = .sushi, .zero = true },
        }) |cfg| {
            const o = try loop_ops.loraAdd(s, base_t, x_t, .{ .a_t = a_t, .b = zb_t, .scale = 0.5, .round = cfg.round, .zero = cfg.zero });
            defer _ = mlx.mlx_array_free(o);
            const o_raw = try loopReadBytes(alloc, o);
            defer alloc.free(o_raw);
            try testing.expectEqualSlices(u8, base_raw, o_raw);
        }
    }

    // 6. Shared-buffer safety vs sole-owned 0-B in-place reuse for loraAddInto & crossMixInto.
    {
        const m_ip: usize = 4;
        const hc_ip: usize = 2;
        const d_ip: usize = 64;
        const r_ip: usize = 8;

        const base2_h = try alloc.alloc(f32, m_ip * d_ip);
        defer alloc.free(base2_h);
        const x2_h = try alloc.alloc(f32, m_ip * d_ip);
        defer alloc.free(x2_h);
        const a2_h = try alloc.alloc(f32, d_ip * r_ip);
        defer alloc.free(a2_h);
        const b2_h = try alloc.alloc(f32, r_ip * d_ip);
        defer alloc.free(b2_h);
        loopFillDeterministic(base2_h, 0x6100, 1.2);
        loopFillDeterministic(x2_h, 0x6101, 1.2);
        loopFillDeterministic(a2_h, 0x6102, 0.25);
        loopFillDeterministic(b2_h, 0x6103, 0.25);

        const x2_t = try loopMakeTensor(s, x2_h, &.{ m_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(x2_t);
        const a2_raw = try loopMakeTensor(s, a2_h, &.{ d_ip, r_ip }, .float32);
        defer _ = mlx.mlx_array_free(a2_raw);
        const a2_t = try loop_ops.prepareLoraAT(s, a2_raw);
        defer _ = mlx.mlx_array_free(a2_t);
        const b2_t = try loopMakeTensor(s, b2_h, &.{ r_ip, d_ip }, .float32);
        defer _ = mlx.mlx_array_free(b2_t);
        const lpair: loop_ops.LoraPair = .{ .a_t = a2_t, .b = b2_t, .scale = 0.5, .round = .sushi };

        // Reference non-aliasing loraAdd.
        const ref_base2 = try loopMakeTensor(s, base2_h, &.{ m_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(ref_base2);
        const ref_lo = try loop_ops.loraAdd(s, ref_base2, x2_t, lpair);
        defer _ = mlx.mlx_array_free(ref_lo);
        const ref_lo_raw = try loopReadBytes(alloc, ref_lo);
        defer alloc.free(ref_lo_raw);

        // Shared base2 -> loraAddInto MUST NOT mutate alias.
        const shared_b2 = try loopMakeTensor(s, base2_h, &.{ m_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(shared_b2);
        var alias_b2 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&alias_b2, shared_b2, .bfloat16, s));
        defer _ = mlx.mlx_array_free(alias_b2);
        try testing.expectEqual(core.of(shared_b2).store, core.of(alias_b2).store);
        const alias_b2_before = try loopReadBytes(alloc, alias_b2);
        defer alloc.free(alias_b2_before);

        const shared_lo_out = try loop_ops.loraAddInto(s, shared_b2, x2_t, lpair);
        defer _ = mlx.mlx_array_free(shared_lo_out);
        try testing.expect(core.of(shared_lo_out).store != core.of(alias_b2).store);
        const shared_lo_raw = try loopReadBytes(alloc, shared_lo_out);
        defer alloc.free(shared_lo_raw);
        const alias_b2_after = try loopReadBytes(alloc, alias_b2);
        defer alloc.free(alias_b2_after);
        try testing.expectEqualSlices(u8, alias_b2_before, alias_b2_after);
        try testing.expectEqualSlices(u8, ref_lo_raw, shared_lo_raw);

        // Sole-owned base2 -> loraAddInto MUST reuse the exact same store pointer (0-B in-place).
        const sole_b2 = try loopMakeTensor(s, base2_h, &.{ m_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(sole_b2);
        const sole_b2_store = core.of(sole_b2).store;
        const sole_lo_out = try loop_ops.loraAddInto(s, sole_b2, x2_t, lpair);
        defer _ = mlx.mlx_array_free(sole_lo_out);
        try testing.expectEqual(sole_b2_store, core.of(sole_lo_out).store);
        const sole_lo_raw = try loopReadBytes(alloc, sole_lo_out);
        defer alloc.free(sole_lo_raw);
        try testing.expectEqualSlices(u8, ref_lo_raw, sole_lo_raw);

        // Repeat for crossMixInto ([L, hc, D]): shared alias untouched vs sole-owned 0-B store reuse.
        const h3_h = try alloc.alloc(f32, m_ip * hc_ip * d_ip);
        defer alloc.free(h3_h);
        const m3_h = try alloc.alloc(f32, m_ip * hc_ip * d_ip);
        defer alloc.free(m3_h);
        const dk_h = try alloc.alloc(f32, hc_ip * d_ip);
        defer alloc.free(dk_h);
        const gm_h = try alloc.alloc(f32, hc_ip * d_ip);
        defer alloc.free(gm_h);
        loopFillDeterministic(h3_h, 0x6200, 1.2);
        loopFillDeterministic(m3_h, 0x6201, 1.2);
        loopFillDeterministic(dk_h, 0x6202, 0.3);
        loopFillDeterministic(gm_h, 0x6203, 0.3);
        for (dk_h) |*v| v.* += 1.0;

        const m3_t = try loopMakeTensor(s, m3_h, &.{ m_ip, hc_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(m3_t);
        const dk_t = try loopMakeTensor(s, dk_h, &.{ hc_ip, d_ip }, .float32);
        defer _ = mlx.mlx_array_free(dk_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ hc_ip, d_ip }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const cm_cfg: loop_ops.CrossMixBuffers = .{ .a_t = a2_t, .b = b2_t, .one_plus_dk = dk_t, .gamma = gm_t };

        const ref_h3 = try loopMakeTensor(s, h3_h, &.{ m_ip, hc_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(ref_h3);
        const ref_cm = try loop_ops.crossMix(s, ref_h3, m3_t, cm_cfg);
        defer _ = mlx.mlx_array_free(ref_cm);
        const ref_cm_raw = try loopReadBytes(alloc, ref_cm);
        defer alloc.free(ref_cm_raw);

        // Shared h_cur -> crossMixInto MUST NOT mutate alias.
        const shared_h3 = try loopMakeTensor(s, h3_h, &.{ m_ip, hc_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(shared_h3);
        var alias_h3 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&alias_h3, shared_h3, .bfloat16, s));
        defer _ = mlx.mlx_array_free(alias_h3);
        try testing.expectEqual(core.of(shared_h3).store, core.of(alias_h3).store);
        const alias_h3_before = try loopReadBytes(alloc, alias_h3);
        defer alloc.free(alias_h3_before);

        const shared_cm_out = try loop_ops.crossMixInto(s, shared_h3, m3_t, cm_cfg);
        defer _ = mlx.mlx_array_free(shared_cm_out);
        try testing.expect(core.of(shared_cm_out).store != core.of(alias_h3).store);
        const shared_cm_raw = try loopReadBytes(alloc, shared_cm_out);
        defer alloc.free(shared_cm_raw);
        const alias_h3_after = try loopReadBytes(alloc, alias_h3);
        defer alloc.free(alias_h3_after);
        try testing.expectEqualSlices(u8, alias_h3_before, alias_h3_after);
        try testing.expectEqualSlices(u8, ref_cm_raw, shared_cm_raw);

        // Sole-owned h_cur -> crossMixInto MUST reuse the exact same store pointer (0-B in-place).
        const sole_h3 = try loopMakeTensor(s, h3_h, &.{ m_ip, hc_ip, d_ip }, .bfloat16);
        defer _ = mlx.mlx_array_free(sole_h3);
        const sole_h3_store = core.of(sole_h3).store;
        const sole_cm_out = try loop_ops.crossMixInto(s, sole_h3, m3_t, cm_cfg);
        defer _ = mlx.mlx_array_free(sole_cm_out);
        try testing.expectEqual(sole_h3_store, core.of(sole_cm_out).store);
        const sole_cm_raw = try loopReadBytes(alloc, sole_cm_out);
        defer alloc.free(sole_cm_raw);
        try testing.expectEqualSlices(u8, ref_cm_raw, sole_cm_raw);
    }
}

test "stock loop_ops warmLoopPipelines: zero late pipelines after seal, mlx_at_rest, zero leaks, and bounds errors" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Warm bf16 & f32 loop pipelines before sealing.
    try loop_ops.warmLoopPipelines(s, .bfloat16);
    try loop_ops.warmLoopPipelines(s, .float32);

    const late_before = core.pipelines_late;
    const mlx_calls_before = mlx.engine.mlxCalls();
    const was_sealed = core.sealed;
    core.sealed = true;
    defer core.sealed = was_sealed;

    // Exercise every op across decode M=1,7,32 and wide prefill M=128 (2D + grouped 3D + in-place +
    // f32/bf16 weights + trainer f32->bf16): 0 late pipelines and 0 MLX calls!
    const alloc = testing.allocator;
    for ([_]struct { dt: core.Dtype, m: usize, hc: usize, d: usize, r: usize }{
        .{ .dt = .bfloat16, .m = 1, .hc = 4, .d = 256, .r = 16 },
        .{ .dt = .bfloat16, .m = 7, .hc = 4, .d = 256, .r = 16 },
        .{ .dt = .bfloat16, .m = 32, .hc = 4, .d = 5120, .r = 16 },
        .{ .dt = .bfloat16, .m = 128, .hc = 4, .d = 256, .r = 16 },
        .{ .dt = .float32, .m = 64, .hc = 4, .d = 256, .r = 16 },
    }) |c| {
        const x_h = try alloc.alloc(f32, c.m * c.hc * c.d);
        defer alloc.free(x_h);
        @memset(x_h, 0.25);
        const g_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(g_h);
        @memset(g_h, 0.1);
        const a2_h = try alloc.alloc(f32, c.r * 2 * c.d);
        defer alloc.free(a2_h);
        @memset(a2_h, 0.05);
        const b2_h = try alloc.alloc(f32, c.r * c.d);
        defer alloc.free(b2_h);
        @memset(b2_h, 0.05);
        const la_h = try alloc.alloc(f32, c.r * c.d);
        defer alloc.free(la_h);
        @memset(la_h, 0.05);

        const x_t = try loopMakeTensor(s, x_h, &.{ @intCast(c.m), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(x_t);
        const g_t = try loopMakeTensor(s, g_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(g_t);
        const x2d = try loopMakeTensor(s, x_h[0 .. c.m * c.d], &.{ @intCast(c.m), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(x2d);
        const xg_t = try loopMakeTensor(s, x_h, &.{ @intCast(c.hc), @intCast(c.m), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(xg_t);

        const cd_out = try loop_ops.loopCdHidden(s, x_t, x_t, 0.5, 0xA5A5_5A5A);
        defer _ = mlx.mlx_array_free(cd_out);
        try mlx.check(mlx.mlx_array_eval(cd_out));

        const cd_glob = try loop_ops.loopCdHiddenMode(s, x_t, x_t, 0.5, 0xFFFF_FFFF, .global, 1e-6);
        defer _ = mlx.mlx_array_free(cd_glob);
        try mlx.check(mlx.mlx_array_eval(cd_glob));

        const w_dtypes: []const core.Dtype = if (c.dt == .float32) &.{.float32} else &.{ .float32, c.dt };
        for (w_dtypes) |wdt| {
            const a2_t = try loopMakeTensor(s, a2_h, &.{ @intCast(c.r), @intCast(2 * c.d) }, wdt);
            defer _ = mlx.mlx_array_free(a2_t);
            const b2_t = try loopMakeTensor(s, b2_h, &.{ @intCast(c.r), @intCast(c.d) }, wdt);
            defer _ = mlx.mlx_array_free(b2_t);
            const la_t = try loopMakeTensor(s, la_h, &.{ @intCast(c.r), @intCast(c.d) }, wdt);
            defer _ = mlx.mlx_array_free(la_t);

            const e_out = try loop_ops.entryApply(s, x_t, x_t, .{ .gs = g_t, .gm = g_t, .a_t = a2_t, .b = b2_t });
            defer _ = mlx.mlx_array_free(e_out);
            try mlx.check(mlx.mlx_array_eval(e_out));

            const e_rms_out = try loop_ops.entryApply(s, x_t, x_t, .{ .gs = g_t, .gm = g_t, .a_t = a2_t, .b = b2_t, .delta_rms_match = true });
            defer _ = mlx.mlx_array_free(e_rms_out);
            try mlx.check(mlx.mlx_array_eval(e_rms_out));

            const cm_out = try loop_ops.crossMix(s, x_t, x_t, .{ .a_t = la_t, .b = b2_t, .one_plus_dk = g_t, .gamma = g_t });
            defer _ = mlx.mlx_array_free(cm_out);
            try mlx.check(mlx.mlx_array_eval(cm_out));

            const cm_ip = try loop_ops.crossMixInto(s, cm_out, x_t, .{ .a_t = la_t, .b = b2_t, .one_plus_dk = g_t, .gamma = g_t });
            defer _ = mlx.mlx_array_free(cm_ip);
            try mlx.check(mlx.mlx_array_eval(cm_ip));

            const cm_rms_out = try loop_ops.crossMix(s, x_t, x_t, .{ .a_t = la_t, .b = b2_t, .one_plus_dk = g_t, .gamma = g_t, .delta_rms_match = true });
            defer _ = mlx.mlx_array_free(cm_rms_out);
            try mlx.check(mlx.mlx_array_eval(cm_rms_out));

            const lo_tr = try loop_ops.loraAdd(s, x2d, x2d, .{ .a_t = la_t, .b = b2_t, .scale = 0.5, .round = .trainer });
            defer _ = mlx.mlx_array_free(lo_tr);
            try mlx.check(mlx.mlx_array_eval(lo_tr));
            const lo_su = try loop_ops.loraAddInto(s, lo_tr, x2d, .{ .a_t = la_t, .b = b2_t, .scale = 0.5, .round = .sushi });
            defer _ = mlx.mlx_array_free(lo_su);
            try mlx.check(mlx.mlx_array_eval(lo_su));

            // Grouped 3D weights & trainer f32-base -> bf16-out on non-5120 shapes (keeps test fast).
            if (c.d <= 256) {
                const a3_h = try alloc.alloc(f32, c.hc * c.r * 2 * c.d);
                defer alloc.free(a3_h);
                @memset(a3_h, 0.05);
                const b3_h = try alloc.alloc(f32, c.hc * c.r * c.d);
                defer alloc.free(b3_h);
                @memset(b3_h, 0.05);

                const a3_t = try loopMakeTensor(s, a3_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(2 * c.d) }, wdt);
                defer _ = mlx.mlx_array_free(a3_t);
                const b3_t = try loopMakeTensor(s, b3_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, wdt);
                defer _ = mlx.mlx_array_free(b3_t);
                const la3_t = try loopMakeTensor(s, b3_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, wdt);
                defer _ = mlx.mlx_array_free(la3_t);

                const e3_out = try loop_ops.entryApply(s, x_t, x_t, .{ .gs = g_t, .gm = g_t, .a_t = a3_t, .b = b3_t, .s_hat_mode = .mul_ref_rms, .gs_is_tanh = true });
                defer _ = mlx.mlx_array_free(e3_out);
                try mlx.check(mlx.mlx_array_eval(e3_out));

                const cm3_out = try loop_ops.crossMix(s, x_t, x_t, .{ .a_t = la3_t, .b = b3_t, .one_plus_dk = g_t, .gamma = g_t });
                defer _ = mlx.mlx_array_free(cm3_out);
                try mlx.check(mlx.mlx_array_eval(cm3_out));

                const lo3_out = try loop_ops.loraAdd(s, xg_t, xg_t, .{ .a_t = la3_t, .b = b3_t, .scale = 0.5, .round = .trainer });
                defer _ = mlx.mlx_array_free(lo3_out);
                try mlx.check(mlx.mlx_array_eval(lo3_out));

                const lo3_rm = try loop_ops.loraAddRowMajor(s, xg_t, xg_t, .{ .a_t = la3_t, .b = b3_t, .scale = 0.5, .round = .sushi });
                defer _ = mlx.mlx_array_free(lo3_rm);
                try mlx.check(mlx.mlx_array_eval(lo3_rm));

                const mid2_s = try loop_ops.loraDown(s, x2d, la_t);
                defer _ = mlx.mlx_array_free(mid2_s);
                const sw_s = try loop_ops.loraUpPairSwiglu(s, x2d, x2d, mid2_s, mid2_s, b2_t, b2_t, 0.5, 0.5, .sushi, .sushi, 7.0, c.dt);
                defer _ = mlx.mlx_array_free(sw_s);
                try mlx.check(mlx.mlx_array_eval(sw_s));

                const nw_s = try loopMakeTensor(s, x_h[0..c.d], &.{@intCast(c.d)}, c.dt);
                defer _ = mlx.mlx_array_free(nw_s);
                const rn_s = try loop_ops.loraUpAddRmsNorm(s, x2d, mid2_s, b2_t, 0.5, .sushi, nw_s, 1e-6, c.dt);
                defer _ = mlx.mlx_array_free(rn_s);
                try mlx.check(mlx.mlx_array_eval(rn_s));

                const post_h = try alloc.alloc(f32, c.m * c.hc);
                defer alloc.free(post_h);
                @memset(post_h, 0.5);
                const comb_h = try alloc.alloc(f32, c.m * c.hc * c.hc);
                defer alloc.free(comb_h);
                @memset(comb_h, 0.25);
                const post_t = try loopMakeTensor(s, post_h, &.{ @intCast(c.m), @intCast(c.hc) }, .float32);
                defer _ = mlx.mlx_array_free(post_t);
                const comb_t = try loopMakeTensor(s, comb_h, &.{ @intCast(c.m), @intCast(c.hc), @intCast(c.hc) }, .float32);
                defer _ = mlx.mlx_array_free(comb_t);
                const exp_out = try loop_ops.loraAddExpand(s, x2d, x2d, .{ .a_t = la_t, .b = b2_t, .scale = 0.5, .round = .sushi }, .{ .x = x_t, .post = post_t, .comb = comb_t });
                defer _ = mlx.mlx_array_free(exp_out);
                try mlx.check(mlx.mlx_array_eval(exp_out));

                const rp_freqs = try loopMakeTensor(s, x_h[0..32], &.{32}, .float32);
                defer _ = mlx.mlx_array_free(rp_freqs);
                const pos_h = try alloc.alloc(i32, c.m);
                defer alloc.free(pos_h);
                for (pos_h, 0..) |*v, idx_p| v.* = @intCast(idx_p * 3 + 1);
                const rp_pos = blk_p: {
                    const host = mlx.engine.enter(s);
                    defer host.end();
                    break :blk_p try mlx.newData(pos_h.ptr, &.{@intCast(c.m)}, .int32);
                };
                defer _ = mlx.mlx_array_free(rp_pos);
                const rp_su = try loop_ops.loraUpAddRope(s, x2d, mid2_s, b2_t, 0.5, .sushi, rp_freqs, rp_pos, 128, 64, c.dt);
                defer _ = mlx.mlx_array_free(rp_su);
                try mlx.check(mlx.mlx_array_eval(rp_su));
                const rp_ip = try loop_ops.loraUpAddRopeInto(s, rp_su, mid2_s, b2_t, 0.5, .sushi, rp_freqs, rp_pos, 128, 64, c.dt);
                defer _ = mlx.mlx_array_free(rp_ip);
                try mlx.check(mlx.mlx_array_eval(rp_ip));

                if (c.dt != .float32) {
                    const b2_f32 = try loopMakeTensor(s, x_h[0 .. c.m * c.d], &.{ @intCast(c.m), @intCast(c.d) }, .float32);
                    defer _ = mlx.mlx_array_free(b2_f32);
                    const lo_f2b = try loop_ops.loraAdd(s, b2_f32, x2d, .{ .a_t = la_t, .b = b2_t, .scale = 0.5, .round = .trainer, .out_dtype = c.dt });
                    defer _ = mlx.mlx_array_free(lo_f2b);
                    try mlx.check(mlx.mlx_array_eval(lo_f2b));

                    const bg_f32 = try loopMakeTensor(s, x_h, &.{ @intCast(c.hc), @intCast(c.m), @intCast(c.d) }, .float32);
                    defer _ = mlx.mlx_array_free(bg_f32);
                    const lo3_f2b = try loop_ops.loraAdd(s, bg_f32, xg_t, .{ .a_t = la3_t, .b = b3_t, .scale = 0.5, .round = .trainer, .out_dtype = c.dt });
                    defer _ = mlx.mlx_array_free(lo3_f2b);
                    try mlx.check(mlx.mlx_array_eval(lo3_f2b));

                    const lo3_rm_tr = try loop_ops.loraAddRowMajor(s, bg_f32, xg_t, .{ .a_t = la3_t, .b = b3_t, .scale = 0.5, .round = .trainer, .out_dtype = c.dt });
                    defer _ = mlx.mlx_array_free(lo3_rm_tr);
                    try mlx.check(mlx.mlx_array_eval(lo3_rm_tr));

                    const sw_tr = try loop_ops.loraUpPairSwiglu(s, b2_f32, b2_f32, mid2_s, mid2_s, b2_t, b2_t, 0.5, 0.5, .trainer, .trainer, 7.0, c.dt);
                    defer _ = mlx.mlx_array_free(sw_tr);
                    try mlx.check(mlx.mlx_array_eval(sw_tr));

                    const rn_tr = try loop_ops.loraUpAddRmsNorm(s, b2_f32, mid2_s, b2_t, 0.5, .trainer, nw_s, 1e-6, c.dt);
                    defer _ = mlx.mlx_array_free(rn_tr);
                    try mlx.check(mlx.mlx_array_eval(rn_tr));

                    const exp_tr = try loop_ops.loraAddExpand(s, b2_f32, x2d, .{ .a_t = la_t, .b = b2_t, .scale = 0.5, .round = .trainer, .out_dtype = c.dt }, .{ .x = x_t, .post = post_t, .comb = comb_t });
                    defer _ = mlx.mlx_array_free(exp_tr);
                    try mlx.check(mlx.mlx_array_eval(exp_tr));

                    const rp_tr = try loop_ops.loraUpAddRope(s, b2_f32, mid2_s, b2_t, 0.5, .trainer, rp_freqs, rp_pos, 128, 64, c.dt);
                    defer _ = mlx.mlx_array_free(rp_tr);
                    try mlx.check(mlx.mlx_array_eval(rp_tr));
                }
            } else {
                // Also exercise CAP=32 (d=5120) rmsnorm under seal!
                const mid2_w = try loop_ops.loraDown(s, x2d, la_t);
                defer _ = mlx.mlx_array_free(mid2_w);
                const nw_w = try loopMakeTensor(s, x_h[0..c.d], &.{@intCast(c.d)}, c.dt);
                defer _ = mlx.mlx_array_free(nw_w);
                const rn_w = try loop_ops.loraUpAddRmsNorm(s, x2d, mid2_w, b2_t, 0.5, .sushi, nw_w, 1e-6, c.dt);
                defer _ = mlx.mlx_array_free(rn_w);
                try mlx.check(mlx.mlx_array_eval(rn_w));
            }
        }
    }

    try testing.expectEqual(late_before, core.pipelines_late);
    try testing.expectEqual(mlx_calls_before, mlx.engine.mlxCalls());

    // Bounds & dtype rejection checks (0 leaked handles), including zero-rank/dim rejection on zero/scale=0 short-circuit.
    var buf16: [16]f32 = @splat(0.5);
    const t2x8 = try loopMakeTensor(s, &buf16, &.{ 2, 8 }, .bfloat16);
    defer _ = mlx.mlx_array_free(t2x8);
    const t4x4 = try loopMakeTensor(s, &buf16, &.{ 4, 4 }, .bfloat16);
    defer _ = mlx.mlx_array_free(t4x4);
    const t2x8_f32 = try loopMakeTensor(s, &buf16, &.{ 2, 8 }, .float32);
    defer _ = mlx.mlx_array_free(t2x8_f32);
    try expectError(error.TensorShape, loop_ops.loopCdHidden(s, t2x8, t4x4, 0.5, 0xFFFF_FFFF));
    try expectError(error.TensorDtype, loop_ops.loopCdHidden(s, t2x8, t2x8_f32, 0.5, 0xFFFF_FFFF));
    try expectError(error.TensorShape, loop_ops.loraAdd(s, t2x8, t4x4, .{ .a_t = t2x8_f32, .b = t2x8_f32 }));

    var z_rank_a = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&z_rank_a, &[_]c_int{ 0, 8 }, 2, .float32, s));
    defer _ = mlx.mlx_array_free(z_rank_a);
    var z_rank_b = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&z_rank_b, &[_]c_int{ 0, 8 }, 2, .float32, s));
    defer _ = mlx.mlx_array_free(z_rank_b);
    try expectError(error.TensorShape, loop_ops.loraAdd(s, t2x8, t2x8, .{ .a_t = z_rank_a, .b = z_rank_b, .scale = 0.0, .zero = true }));
    var z_in = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&z_in, &[_]c_int{ 2, 0 }, 2, .bfloat16, s));
    defer _ = mlx.mlx_array_free(z_in);
    var z_a2 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&z_a2, &[_]c_int{ 4, 0 }, 2, .float32, s));
    defer _ = mlx.mlx_array_free(z_a2);
    var z_b2 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&z_b2, &[_]c_int{ 4, 8 }, 2, .float32, s));
    defer _ = mlx.mlx_array_free(z_b2);
    try expectError(error.TensorShape, loop_ops.loraAdd(s, t2x8, z_in, .{ .a_t = z_a2, .b = z_b2, .scale = 0.0, .zero = true }));
    try expectError(error.TensorShape, loop_ops.loraAddRowMajor(s, t2x8, t2x8, .{ .a_t = t2x8_f32, .b = t2x8_f32 }));
    try expectError(error.TensorShape, loop_ops.loraUpPairSwiglu(s, t2x8, t4x4, t2x8_f32, t2x8_f32, t2x8_f32, t2x8_f32, 1.0, 1.0, .sushi, .sushi, 7.0, .bfloat16));
    try expectError(error.TensorShape, loop_ops.loraUpAddRmsNorm(s, t2x8, t2x8_f32, t2x8_f32, 1.0, .sushi, t2x8, 1e-6, .bfloat16));
    var t1x8 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&t1x8, &[_]c_int{8}, 1, .bfloat16, s));
    defer _ = mlx.mlx_array_free(t1x8);
    try expectError(error.TensorShape, loop_ops.loraUpAddRmsNorm(s, t2x8, t2x8_f32, t2x8_f32, 1.0, .sushi, t1x8, 1e-6, .bfloat16));
    var bad_ex_x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&bad_ex_x, &[_]c_int{ 2, 9, 8 }, 3, .bfloat16, s));
    defer _ = mlx.mlx_array_free(bad_ex_x);
    var bad_post = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&bad_post, &[_]c_int{ 2, 9 }, 2, .float32, s));
    defer _ = mlx.mlx_array_free(bad_post);
    var bad_comb = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_zeros(&bad_comb, &[_]c_int{ 2, 9, 9 }, 3, .float32, s));
    defer _ = mlx.mlx_array_free(bad_comb);
    try expectError(error.TensorShape, loop_ops.loraAddExpand(s, t2x8, t2x8, .{ .a_t = t2x8_f32, .b = t2x8_f32 }, .{ .x = bad_ex_x, .post = bad_post, .comb = bad_comb }));
}

fn loopRefClampedSwiglu(s: @import("../mlx.zig").mlx_stream, gate: @import("../mlx.zig").mlx_array, up: @import("../mlx.zig").mlx_array, limit: f32, out_dt: @import("../mlx.zig").mlx_dtype) !@import("../mlx.zig").mlx_array {
    const mlx = @import("../mlx.zig");
    var gf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gf);
    try mlx.check(mlx.mlx_astype(&gf, gate, .float32, s));
    var uf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(uf);
    try mlx.check(mlx.mlx_astype(&uf, up, .float32, s));

    var g_cur = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_cur);
    var u_cur = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(u_cur);
    if (limit > 0.0) {
        const host = mlx.engine.enter(s);
        const hi = try mlx.newFloat(limit);
        const lo = try mlx.newFloat(-limit);
        host.end();
        defer _ = mlx.mlx_array_free(hi);
        defer _ = mlx.mlx_array_free(lo);
        try mlx.check(mlx.mlx_minimum(&g_cur, gf, hi, s));
        var u_hi = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_hi);
        try mlx.check(mlx.mlx_maximum(&u_hi, uf, lo, s));
        try mlx.check(mlx.mlx_minimum(&u_cur, u_hi, hi, s));
    } else {
        try mlx.check(mlx.mlx_array_set(&g_cur, gf));
        try mlx.check(mlx.mlx_array_set(&u_cur, uf));
    }
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g_cur, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g_cur, sig, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, silu, u_cur, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, prod, out_dt, s));
    return out;
}

test "stock loop_ops loraUpPairSwiglu: bit-exact parity vs 2x loraUpAdd + clampedSwiglu, stacked zero-slice, trainer/sushi, and joined M=1..40" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const Cases = [_]struct {
        l: usize,
        n: usize,
        rg: usize,
        ru: usize,
        base_g_dt: core.Dtype,
        base_u_dt: core.Dtype,
        w_dt: core.Dtype,
        out_dt: core.Dtype,
        rg_round: loop_ops.Round,
        ru_round: loop_ops.Round,
        sg: f32,
        su: f32,
        limit: f32,
    }{
        .{ .l = 1, .n = 256, .rg = 16, .ru = 16, .base_g_dt = .float32, .base_u_dt = .float32, .w_dt = .float32, .out_dt = .bfloat16, .rg_round = .trainer, .ru_round = .trainer, .sg = 0.5, .su = 0.75, .limit = 7.0 },
        .{ .l = 16, .n = 256, .rg = 16, .ru = 24, .base_g_dt = .bfloat16, .base_u_dt = .bfloat16, .w_dt = .bfloat16, .out_dt = .bfloat16, .rg_round = .sushi, .ru_round = .sushi, .sg = 0.5, .su = 0.25, .limit = 7.0 },
        .{ .l = 32, .n = 300, .rg = 140, .ru = 20, .base_g_dt = .float32, .base_u_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .rg_round = .trainer, .ru_round = .sushi, .sg = 0.4, .su = 0.6, .limit = 7.0 },
        .{ .l = 40, .n = 192, .rg = 12, .ru = 12, .base_g_dt = .float16, .base_u_dt = .float16, .w_dt = .float16, .out_dt = .float16, .rg_round = .sushi, .ru_round = .sushi, .sg = 0.5, .su = 0.5, .limit = 5.0 },
        .{ .l = 7, .n = 131, .rg = 8, .ru = 8, .base_g_dt = .float32, .base_u_dt = .float32, .w_dt = .float32, .out_dt = .float32, .rg_round = .trainer, .ru_round = .trainer, .sg = 0.5, .su = 0.0, .limit = 0.0 },
        .{ .l = 4, .n = 64, .rg = 8, .ru = 8, .base_g_dt = .float32, .base_u_dt = .float32, .w_dt = .float32, .out_dt = .bfloat16, .rg_round = .trainer, .ru_round = .sushi, .sg = 0.0, .su = 0.0, .limit = 7.0 },
    };

    for (Cases, 0..) |c, ci_idx| {
        const bg_h = try alloc.alloc(f32, c.l * c.n);
        defer alloc.free(bg_h);
        const bu_h = try alloc.alloc(f32, c.l * c.n);
        defer alloc.free(bu_h);
        const mid_h = try alloc.alloc(f32, c.l * (c.rg + c.ru));
        defer alloc.free(mid_h);
        const mg_h = try alloc.alloc(f32, c.l * c.rg);
        defer alloc.free(mg_h);
        const mu_h = try alloc.alloc(f32, c.l * c.ru);
        defer alloc.free(mu_h);
        const wg_h = try alloc.alloc(f32, c.rg * c.n);
        defer alloc.free(wg_h);
        const wu_h = try alloc.alloc(f32, c.ru * c.n);
        defer alloc.free(wu_h);

        loopFillDeterministic(bg_h, 0x7100 + ci_idx * 17, 10.0);
        loopFillDeterministic(bu_h, 0x7101 + ci_idx * 17, 10.0);
        bg_h[0] = -0.0;
        bu_h[0] = -0.0;
        loopFillDeterministic(mid_h, 0x7102 + ci_idx * 17, 1.5);
        loopFillDeterministic(wg_h, 0x7103 + ci_idx * 17, 0.2);
        loopFillDeterministic(wu_h, 0x7104 + ci_idx * 17, 0.2);
        for (0..c.l) |r| {
            @memcpy(mg_h[r * c.rg .. (r + 1) * c.rg], mid_h[r * (c.rg + c.ru) .. r * (c.rg + c.ru) + c.rg]);
            @memcpy(mu_h[r * c.ru .. (r + 1) * c.ru], mid_h[r * (c.rg + c.ru) + c.rg .. (r + 1) * (c.rg + c.ru)]);
        }

        const bg_t = try loopMakeTensor(s, bg_h, &.{ @intCast(c.l), @intCast(c.n) }, c.base_g_dt);
        defer _ = mlx.mlx_array_free(bg_t);
        const bu_t = try loopMakeTensor(s, bu_h, &.{ @intCast(c.l), @intCast(c.n) }, c.base_u_dt);
        defer _ = mlx.mlx_array_free(bu_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(c.rg + c.ru) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const mg_t = try loopMakeTensor(s, mg_h, &.{ @intCast(c.l), @intCast(c.rg) }, .float32);
        defer _ = mlx.mlx_array_free(mg_t);
        const mu_t = try loopMakeTensor(s, mu_h, &.{ @intCast(c.l), @intCast(c.ru) }, .float32);
        defer _ = mlx.mlx_array_free(mu_t);
        const wg_t = try loopMakeTensor(s, wg_h, &.{ @intCast(c.rg), @intCast(c.n) }, c.w_dt);
        defer _ = mlx.mlx_array_free(wg_t);
        const wu_t = try loopMakeTensor(s, wu_h, &.{ @intCast(c.ru), @intCast(c.n) }, c.w_dt);
        defer _ = mlx.mlx_array_free(wu_t);

        const ref_g = try loop_ops.loraUpAdd(s, bg_t, mg_t, wg_t, c.sg, c.rg_round, c.out_dt);
        defer _ = mlx.mlx_array_free(ref_g);
        const ref_u = try loop_ops.loraUpAdd(s, bu_t, mu_t, wu_t, c.su, c.ru_round, c.out_dt);
        defer _ = mlx.mlx_array_free(ref_u);
        const ref_out = try loopRefClampedSwiglu(s, ref_g, ref_u, c.limit, c.out_dt);
        defer _ = mlx.mlx_array_free(ref_out);

        const got_sep = try loop_ops.loraUpPairSwiglu(s, bg_t, bu_t, mg_t, mu_t, wg_t, wu_t, c.sg, c.su, c.rg_round, c.ru_round, c.limit, c.out_dt);
        defer _ = mlx.mlx_array_free(got_sep);
        const got_stk = try loop_ops.loraUpPairSwigluStacked(s, bg_t, bu_t, mid_t, c.rg, wg_t, wu_t, c.sg, c.su, c.rg_round, c.ru_round, c.limit, c.out_dt);
        defer _ = mlx.mlx_array_free(got_stk);

        const ref_raw = try loopReadBytes(alloc, ref_out);
        defer alloc.free(ref_raw);
        const sep_raw = try loopReadBytes(alloc, got_sep);
        defer alloc.free(sep_raw);
        const stk_raw = try loopReadBytes(alloc, got_stk);
        defer alloc.free(stk_raw);
        try testing.expectEqualSlices(u8, ref_raw, sep_raw);
        try testing.expectEqualSlices(u8, ref_raw, stk_raw);

        // Joined-row L=16/32 bit-exact parity vs solo L=1.
        if (c.l == 16 or c.l == 32) {
            const row_bytes = c.n * core.itemSize(c.out_dt);
            for ([_]usize{ 0, 1, c.l - 1 }) |r| {
                const bg1 = try loopSliceRow(s, bg_t, 0, r);
                defer _ = mlx.mlx_array_free(bg1);
                const bu1 = try loopSliceRow(s, bu_t, 0, r);
                defer _ = mlx.mlx_array_free(bu1);
                const m1 = try loopSliceRow(s, mid_t, 0, r);
                defer _ = mlx.mlx_array_free(m1);
                const o1 = try loop_ops.loraUpPairSwigluStacked(s, bg1, bu1, m1, c.rg, wg_t, wu_t, c.sg, c.su, c.rg_round, c.ru_round, c.limit, c.out_dt);
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, stk_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }
}

test "stock loop_ops loraUpAddRmsNorm: parity vs loraUpAdd + mlx_fast_rms_norm across CAP=8/16/32/fallback, trainer/sushi, and joined M=1..33" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const Cases = [_]struct {
        l: usize,
        n: usize,
        r: usize,
        base_dt: core.Dtype,
        w_dt: core.Dtype,
        nw_dt: core.Dtype,
        out_dt: core.Dtype,
        round: loop_ops.Round,
        scale: f32,
        tol: f64,
    }{
        // Exact DSv41 wq_a width N=1536 (CAP=8), both .trainer and .sushi.
        .{ .l = 1, .n = 1536, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 4, .n = 1536, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 8, .n = 1536, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .tol = 2e-2 },
        // CAP=16 (N=2560), CAP=32 (N=5120), odd N=131, R>128 multi-tile, scale=0 with base_dt!=out_dt (-0.0), and N=8448 fallback (>8192).
        .{ .l = 2, .n = 2560, .r = 12, .base_dt = .bfloat16, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 2, .n = 5120, .r = 8, .base_dt = .float32, .w_dt = .float32, .nw_dt = .float32, .out_dt = .float32, .round = .trainer, .scale = 0.5, .tol = 2e-5 },
        .{ .l = 33, .n = 131, .r = 16, .base_dt = .float16, .w_dt = .float16, .nw_dt = .float16, .out_dt = .float16, .round = .sushi, .scale = 0.5, .tol = 5e-3 },
        .{ .l = 4, .n = 512, .r = 140, .base_dt = .bfloat16, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 2, .n = 128, .r = 8, .base_dt = .float32, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .trainer, .scale = 0.0, .tol = 2e-2 },
        .{ .l = 2, .n = 8448, .r = 4, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 0.0 },
    };

    for (Cases, 0..) |c, ci_idx| {
        const base_h = try alloc.alloc(f32, c.l * c.n);
        defer alloc.free(base_h);
        const mid_h = try alloc.alloc(f32, c.l * c.r);
        defer alloc.free(mid_h);
        const b_h = try alloc.alloc(f32, c.r * c.n);
        defer alloc.free(b_h);
        const nw_h = try alloc.alloc(f32, c.n);
        defer alloc.free(nw_h);
        loopFillDeterministic(base_h, 0x7200 + ci_idx * 13, 2.0);
        base_h[0] = -0.0;
        loopFillDeterministic(mid_h, 0x7201 + ci_idx * 13, 1.0);
        loopFillDeterministic(b_h, 0x7202 + ci_idx * 13, 0.2);
        loopFillDeterministic(nw_h, 0x7203 + ci_idx * 13, 1.5);

        const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(c.l), @intCast(c.n) }, c.base_dt);
        defer _ = mlx.mlx_array_free(base_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.n) }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const nw_t = try loopMakeTensor(s, nw_h, &.{@intCast(c.n)}, c.nw_dt);
        defer _ = mlx.mlx_array_free(nw_t);

        const ref_y = try loop_ops.loraUpAdd(s, base_t, mid_t, b_t, c.scale, c.round, c.out_dt);
        defer _ = mlx.mlx_array_free(ref_y);
        var ref_rn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_rn);
        try mlx.check(mlx.mlx_fast_rms_norm(&ref_rn, ref_y, nw_t, 1e-6, s));
        var ref_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_out);
        try mlx.check(mlx.mlx_astype(&ref_out, ref_rn, c.out_dt, s));

        const got_out = try loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, c.scale, c.round, nw_t, 1e-6, c.out_dt);
        defer _ = mlx.mlx_array_free(got_out);

        const ref_raw = try loopReadBytes(alloc, ref_out);
        defer alloc.free(ref_raw);
        const got_raw = try loopReadBytes(alloc, got_out);
        defer alloc.free(got_raw);

        if (c.n > loop_ops.rmsnorm_fast_max_n) {
            try testing.expectEqualSlices(u8, ref_raw, got_raw);
        } else {
            const ref_f = try loopBytesToF32(alloc, ref_raw, c.out_dt);
            defer alloc.free(ref_f);
            const got_f = try loopBytesToF32(alloc, got_raw, c.out_dt);
            defer alloc.free(got_f);
            var max_err: f64 = 0;
            var ulp_diffs: usize = 0;
            for (ref_f, got_f) |rv, gv| {
                const err = @abs(@as(f64, gv) - @as(f64, rv));
                if (err > max_err) max_err = err;
                if (rv != gv) ulp_diffs += 1;
            }
            try testing.expect(max_err <= c.tol);
            // For bf16/f16 outputs, nearly all elements match bit-for-bit (only rare 1-ULP boundary ties).
            if (c.out_dt != .float32) try testing.expect(ulp_diffs * 20 <= ref_f.len + 20);
        }

        // Joined-row parity vs solo L=1 (exact bit-for-bit for every L, including L=8 and L=33!).
        if (c.l == 8 or c.l == 33) {
            const row_bytes = c.n * core.itemSize(c.out_dt);
            for ([_]usize{ 0, 1, c.l - 1 }) |r| {
                const b1 = try loopSliceRow(s, base_t, 0, r);
                defer _ = mlx.mlx_array_free(b1);
                const m1 = try loopSliceRow(s, mid_t, 0, r);
                defer _ = mlx.mlx_array_free(m1);
                const o1 = try loop_ops.loraUpAddRmsNorm(s, b1, m1, b_t, c.scale, c.round, nw_t, 1e-6, c.out_dt);
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }
}

test "stock loop_ops loraAddRowMajor: bit-exact parity vs reshape(transpose(loraAdd, {1,0,2}), {L, G*N}) across L=1..40, trainer/sushi, zero" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const g_cnt: usize = 4;
    const in_dim: usize = 192;
    const out_dim: usize = 128;
    const rank: usize = 16;

    const Cases = [_]struct { l: usize, base_dt: core.Dtype, x_dt: core.Dtype, w_dt: core.Dtype, out_dt: core.Dtype, round: loop_ops.Round, scale: f32, zero: bool }{
        .{ .l = 1, .base_dt = .float32, .x_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .zero = false },
        .{ .l = 2, .base_dt = .bfloat16, .x_dt = .bfloat16, .w_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .zero = false },
        .{ .l = 4, .base_dt = .float32, .x_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .zero = false },
        .{ .l = 16, .base_dt = .bfloat16, .x_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .zero = false },
        .{ .l = 40, .base_dt = .float16, .x_dt = .float16, .w_dt = .float16, .out_dt = .float16, .round = .sushi, .scale = 0.25, .zero = false },
        .{ .l = 4, .base_dt = .bfloat16, .x_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .sushi, .scale = 0.0, .zero = true },
        .{ .l = 1, .base_dt = .float32, .x_dt = .float32, .w_dt = .float32, .out_dt = .float32, .round = .trainer, .scale = 0.0, .zero = true },
    };

    for (Cases, 0..) |c, ci_idx| {
        const x_h = try alloc.alloc(f32, g_cnt * c.l * in_dim);
        defer alloc.free(x_h);
        const base_h = try alloc.alloc(f32, g_cnt * c.l * out_dim);
        defer alloc.free(base_h);
        const a_h = try alloc.alloc(f32, g_cnt * in_dim * rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, g_cnt * rank * out_dim);
        defer alloc.free(b_h);
        loopFillDeterministic(x_h, 0x7300 + ci_idx * 19, 1.5);
        loopFillDeterministic(base_h, 0x7301 + ci_idx * 19, 1.5);
        base_h[0] = -0.0;
        loopFillDeterministic(a_h, 0x7302 + ci_idx * 19, 0.15);
        loopFillDeterministic(b_h, 0x7303 + ci_idx * 19, 0.15);

        const x_t = try loopMakeTensor(s, x_h, &.{ g_cnt, @intCast(c.l), in_dim }, c.x_dt);
        defer _ = mlx.mlx_array_free(x_t);
        const base_t = try loopMakeTensor(s, base_h, &.{ g_cnt, @intCast(c.l), out_dim }, c.base_dt);
        defer _ = mlx.mlx_array_free(base_t);
        const a_raw = try loopMakeTensor(s, a_h, &.{ g_cnt, in_dim, rank }, c.w_dt);
        defer _ = mlx.mlx_array_free(a_raw);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ g_cnt, rank, out_dim }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);

        const pair: loop_ops.LoraPair = .{ .a_t = a_t, .b = b_t, .scale = c.scale, .round = c.round, .out_dtype = c.out_dt, .zero = c.zero };
        const ref_g = try loop_ops.loraAdd(s, base_t, x_t, pair);
        defer _ = mlx.mlx_array_free(ref_g);
        var ref_tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_tr);
        try mlx.check(mlx.mlx_transpose_axes(&ref_tr, ref_g, &[_]c_int{ 1, 0, 2 }, 3, s));
        var ref_rm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_rm);
        try mlx.check(mlx.mlx_reshape(&ref_rm, ref_tr, &[_]c_int{ @intCast(c.l), @intCast(g_cnt * out_dim) }, 2, s));

        const got_rm = try loop_ops.loraAddRowMajor(s, base_t, x_t, pair);
        defer _ = mlx.mlx_array_free(got_rm);

        const ref_raw = try loopReadBytes(alloc, ref_rm);
        defer alloc.free(ref_raw);
        const got_raw = try loopReadBytes(alloc, got_rm);
        defer alloc.free(got_raw);
        try testing.expectEqualSlices(u8, ref_raw, got_raw);

        if (c.l == 16) {
            const row_bytes = g_cnt * out_dim * core.itemSize(c.out_dt);
            for ([_]usize{ 0, 1, c.l - 1 }) |r| {
                const x1 = try loopSliceRow(s, x_t, 1, r);
                defer _ = mlx.mlx_array_free(x1);
                const b1 = try loopSliceRow(s, base_t, 1, r);
                defer _ = mlx.mlx_array_free(b1);
                const o1 = try loop_ops.loraAddRowMajor(s, b1, x1, pair);
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }
}

test "stock loop_ops loraAddExpand: bit-exact parity vs loraAdd + hcExpand FMA formula across L=1..40, hc=2/4, trainer/sushi, zero" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const in_dim: usize = 192;
    const out_dim: usize = 256;

    const Cases = [_]struct { l: usize, hc: usize, rank: usize, base_dt: core.Dtype, x_dt: core.Dtype, w_dt: core.Dtype, round: loop_ops.Round, scale: f32, zero: bool }{
        .{ .l = 1, .hc = 4, .rank = 16, .base_dt = .float32, .x_dt = .bfloat16, .w_dt = .float32, .round = .trainer, .scale = 0.5, .zero = false },
        .{ .l = 2, .hc = 4, .rank = 16, .base_dt = .bfloat16, .x_dt = .bfloat16, .w_dt = .bfloat16, .round = .sushi, .scale = 0.5, .zero = false },
        .{ .l = 4, .hc = 2, .rank = 140, .base_dt = .float32, .x_dt = .bfloat16, .w_dt = .float32, .round = .trainer, .scale = 0.5, .zero = false },
        .{ .l = 16, .hc = 4, .rank = 16, .base_dt = .bfloat16, .x_dt = .bfloat16, .w_dt = .float32, .round = .sushi, .scale = 0.5, .zero = false },
        .{ .l = 40, .hc = 4, .rank = 16, .base_dt = .float16, .x_dt = .float16, .w_dt = .float16, .round = .sushi, .scale = 0.25, .zero = false },
        .{ .l = 4, .hc = 4, .rank = 16, .base_dt = .float32, .x_dt = .float32, .w_dt = .float32, .round = .trainer, .scale = 0.5, .zero = false },
        .{ .l = 4, .hc = 4, .rank = 16, .base_dt = .float32, .x_dt = .bfloat16, .w_dt = .float32, .round = .trainer, .scale = 0.0, .zero = true },
    };

    for (Cases, 0..) |c, ci_idx| {
        const rank = c.rank;
        const xin_h = try alloc.alloc(f32, c.l * in_dim);
        defer alloc.free(xin_h);
        const base_h = try alloc.alloc(f32, c.l * out_dim);
        defer alloc.free(base_h);
        const a_h = try alloc.alloc(f32, in_dim * rank);
        defer alloc.free(a_h);
        const b_h = try alloc.alloc(f32, rank * out_dim);
        defer alloc.free(b_h);
        const ex_x_h = try alloc.alloc(f32, c.l * c.hc * out_dim);
        defer alloc.free(ex_x_h);
        const post_h = try alloc.alloc(f32, c.l * c.hc);
        defer alloc.free(post_h);
        const comb_h = try alloc.alloc(f32, c.l * c.hc * c.hc);
        defer alloc.free(comb_h);

        loopFillDeterministic(xin_h, 0x7400 + ci_idx * 23, 1.5);
        loopFillDeterministic(base_h, 0x7401 + ci_idx * 23, 1.5);
        base_h[0] = -0.0;
        if (c.scale == 0.0) {
            @memset(ex_x_h, 0.0);
            @memset(comb_h, 0.0);
            @memset(post_h, 1.0);
        } else {
            loopFillDeterministic(ex_x_h, 0x7404 + ci_idx * 23, 2.0);
            loopFillDeterministic(post_h, 0x7405 + ci_idx * 23, 1.5);
            loopFillDeterministic(comb_h, 0x7406 + ci_idx * 23, 0.8);
        }
        loopFillDeterministic(a_h, 0x7402 + ci_idx * 23, 0.15);
        loopFillDeterministic(b_h, 0x7403 + ci_idx * 23, 0.15);

        const xin_t = try loopMakeTensor(s, xin_h, &.{ @intCast(c.l), in_dim }, c.x_dt);
        defer _ = mlx.mlx_array_free(xin_t);
        const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(c.l), out_dim }, c.base_dt);
        defer _ = mlx.mlx_array_free(base_t);
        const a_raw = try loopMakeTensor(s, a_h, &.{ in_dim, @intCast(rank) }, c.w_dt);
        defer _ = mlx.mlx_array_free(a_raw);
        const a_t = try loop_ops.prepareLoraAT(s, a_raw);
        defer _ = mlx.mlx_array_free(a_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ @intCast(rank), out_dim }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const ex_x_t = try loopMakeTensor(s, ex_x_h, &.{ @intCast(c.l), @intCast(c.hc), out_dim }, c.x_dt);
        defer _ = mlx.mlx_array_free(ex_x_t);
        const post_t = try loopMakeTensor(s, post_h, &.{ @intCast(c.l), @intCast(c.hc) }, .float32);
        defer _ = mlx.mlx_array_free(post_t);
        const comb_t = try loopMakeTensor(s, comb_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.hc) }, .float32);
        defer _ = mlx.mlx_array_free(comb_t);

        const pair: loop_ops.LoraPair = .{ .a_t = a_t, .b = b_t, .scale = c.scale, .round = c.round, .out_dtype = c.x_dt, .zero = c.zero };
        const exp: loop_ops.HcExpand = .{ .x = ex_x_t, .post = post_t, .comb = comb_t };

        // Step 1: unfused loraAdd -> y in dtype(x), then host exact FMA hcExpand (matching ROWS_FINISH_EXPAND_SOURCE).
        const y_ref = try loop_ops.loraAdd(s, base_t, xin_t, pair);
        defer _ = mlx.mlx_array_free(y_ref);
        const y_raw = try loopReadBytes(alloc, y_ref);
        defer alloc.free(y_raw);
        const y_f = try loopBytesToF32(alloc, y_raw, c.x_dt);
        defer alloc.free(y_f);
        const ex_x_raw = try loopReadBytes(alloc, ex_x_t);
        defer alloc.free(ex_x_raw);
        const ex_x_f = try loopBytesToF32(alloc, ex_x_raw, c.x_dt);
        defer alloc.free(ex_x_f);

        const want_f = try alloc.alloc(f32, c.l * c.hc * out_dim);
        defer alloc.free(want_f);
        for (0..c.l) |r| {
            for (0..c.hc) |i| {
                for (0..out_dim) |d| {
                    var acc: f32 = 0;
                    for (0..c.hc) |j| acc = @mulAdd(f32, comb_h[(r * c.hc + j) * c.hc + i], ex_x_f[(r * c.hc + j) * out_dim + d], acc);
                    want_f[(r * c.hc + i) * out_dim + d] = @mulAdd(f32, post_h[r * c.hc + i], y_f[r * out_dim + d], acc);
                }
            }
        }
        const want_t = try loopMakeTensor(s, want_f, &.{ @intCast(c.l), @intCast(c.hc), out_dim }, c.x_dt);
        defer _ = mlx.mlx_array_free(want_t);
        const want_raw = try loopReadBytes(alloc, want_t);
        defer alloc.free(want_raw);

        const got_t = try loop_ops.loraAddExpand(s, base_t, xin_t, pair, exp);
        defer _ = mlx.mlx_array_free(got_t);
        const got_raw = try loopReadBytes(alloc, got_t);
        defer alloc.free(got_raw);
        try testing.expectEqualSlices(u8, want_raw, got_raw);

        // Joined-row L=16 bit-exact parity vs solo L=1.
        if (c.l == 16) {
            const row_bytes = c.hc * out_dim * core.itemSize(c.x_dt);
            for ([_]usize{ 0, 1, c.l - 1 }) |r| {
                const xin1 = try loopSliceRow(s, xin_t, 0, r);
                defer _ = mlx.mlx_array_free(xin1);
                const b1 = try loopSliceRow(s, base_t, 0, r);
                defer _ = mlx.mlx_array_free(b1);
                const ex1 = try loopSliceRow(s, ex_x_t, 0, r);
                defer _ = mlx.mlx_array_free(ex1);
                const p1 = try loopSliceRow(s, post_t, 0, r);
                defer _ = mlx.mlx_array_free(p1);
                const c1 = try loopSliceRow(s, comb_t, 0, r);
                defer _ = mlx.mlx_array_free(c1);
                const o1 = try loop_ops.loraAddExpand(s, b1, xin1, pair, .{ .x = ex1, .post = p1, .comb = c1 });
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, got_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }
}

test "stock loop_ops v4 delta_rms_match: entryUpMix and crossUpMixInto parity vs f32 ref, zero-acc guard, L=1 vs L=4, and 0-B in-place reuse" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Test Qwen4-35B-A3B shape (D=2048, hc=4, R=128 -> CAP=8), CAP=16 (D=2560), R>128 multi-tile, and zero-acc guard.
    const Cases = [_]struct { l: usize, hc: usize, d: usize, r: usize, dt: core.Dtype, wdt: core.Dtype, grouped: bool, zero_b: bool, tol: f64 }{
        .{ .l = 4, .hc = 4, .d = 2048, .r = 128, .dt = .bfloat16, .wdt = .bfloat16, .grouped = true, .zero_b = false, .tol = 2.5e-2 },
        .{ .l = 4, .hc = 4, .d = 2048, .r = 128, .dt = .float32, .wdt = .float32, .grouped = true, .zero_b = false, .tol = 2e-5 },
        .{ .l = 2, .hc = 2, .d = 2560, .r = 16, .dt = .bfloat16, .wdt = .float32, .grouped = false, .zero_b = false, .tol = 2.5e-2 },
        .{ .l = 2, .hc = 2, .d = 256, .r = 140, .dt = .bfloat16, .wdt = .float32, .grouped = true, .zero_b = false, .tol = 2.5e-2 },
        .{ .l = 4, .hc = 4, .d = 256, .r = 16, .dt = .bfloat16, .wdt = .float32, .grouped = true, .zero_b = true, .tol = 0.0 },
    };

    for (Cases, 0..) |c, ci_idx| {
        const eps: f32 = 1e-6;
        const anc_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(prv_h);
        const mid_h = try alloc.alloc(f32, c.l * c.hc * c.r);
        defer alloc.free(mid_h);
        const b_g: usize = if (c.grouped) c.hc else 1;
        const b_h = try alloc.alloc(f32, b_g * c.r * c.d);
        defer alloc.free(b_h);
        const gs_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gm_h);
        const nw_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(nw_h);
        const dk_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(dk_h);

        loopFillDeterministic(anc_h, 0x7500 + ci_idx * 29, 1.5);
        loopFillDeterministic(prv_h, 0x7501 + ci_idx * 29, 1.5);
        loopFillDeterministic(mid_h, 0x7502 + ci_idx * 29, 0.8);
        if (c.zero_b) {
            @memset(b_h, 0.0);
        } else {
            loopFillDeterministic(b_h, 0x7503 + ci_idx * 29, 0.12);
        }
        loopFillDeterministic(gs_h, 0x7504 + ci_idx * 29, 0.35);
        loopFillDeterministic(gm_h, 0x7505 + ci_idx * 29, 0.3);
        loopFillDeterministic(nw_h, 0x7506 + ci_idx * 29, 0.2);
        loopFillDeterministic(dk_h, 0x7507 + ci_idx * 29, 0.2);
        for (dk_h) |*v| v.* += 1.0;

        const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(prv_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = if (c.grouped)
            try loopMakeTensor(s, b_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, c.wdt)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.d) }, c.wdt);
        defer _ = mlx.mlx_array_free(b_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const nw_t = try loopMakeTensor(s, nw_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(nw_t);
        const dk_t = try loopMakeTensor(s, dk_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(dk_t);

        // Build exact stats via entryNormConcat so entryUpMix uses identical stats.
        const nc = try loop_ops.entryNormConcat(s, anc_t, prv_t, nw_t, nw_t, c.wdt, .mul_ref_rms, eps, gs_t);
        defer nc.deinit();

        const anc_raw = try loopReadBytes(alloc, anc_t);
        defer alloc.free(anc_raw);
        const anc_q = try loopBytesToF32(alloc, anc_raw, c.dt);
        defer alloc.free(anc_q);
        const prv_raw = try loopReadBytes(alloc, prv_t);
        defer alloc.free(prv_raw);
        const prv_q = try loopBytesToF32(alloc, prv_raw, c.dt);
        defer alloc.free(prv_q);
        const b_raw = try loopReadBytes(alloc, b_t);
        defer alloc.free(b_raw);
        const b_q = try loopBytesToF32(alloc, b_raw, c.wdt);
        defer alloc.free(b_q);
        const stats_raw = try loopReadBytes(alloc, nc.stats);
        defer alloc.free(stats_raw);
        const stats_q = try loopBytesToF32(alloc, stats_raw, .float32);
        defer alloc.free(stats_q);

        // 1. entryUpMix with delta_rms_match = true.
        const e_cfg: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = b_t,
            .b = b_t,
            .norm_s_w = nw_t,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
            .delta_rms_match = true,
            .eps = eps,
        };
        const e_out = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid_t, e_cfg);
        defer _ = mlx.mlx_array_free(e_out);
        const e_raw = try loopReadBytes(alloc, e_out);
        defer alloc.free(e_raw);
        const e_got = try loopBytesToF32(alloc, e_raw, c.dt);
        defer alloc.free(e_got);

        // 2. crossUpMixIntoWith with delta_rms_match = true (test both sole-owned 0-B in-place & alias safety).
        const h_sole = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(h_sole);
        const h_sole_store = core.of(h_sole).store;
        const c_out = try loop_ops.crossUpMixIntoWith(s, h_sole, mid_t, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
        defer _ = mlx.mlx_array_free(c_out);
        try testing.expectEqual(h_sole_store, core.of(c_out).store);
        const c_raw = try loopReadBytes(alloc, c_out);
        defer alloc.free(c_raw);
        const c_got = try loopBytesToF32(alloc, c_raw, c.dt);
        defer alloc.free(c_got);

        if (ci_idx == 0) {
            const h_shared = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
            defer _ = mlx.mlx_array_free(h_shared);
            var h_alias = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h_alias, h_shared, c.dt, s));
            defer _ = mlx.mlx_array_free(h_alias);
            try testing.expectEqual(core.of(h_shared).store, core.of(h_alias).store);
            const alias_before = try loopReadBytes(alloc, h_alias);
            defer alloc.free(alias_before);
            const c_shared = try loop_ops.crossUpMixIntoWith(s, h_shared, mid_t, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
            defer _ = mlx.mlx_array_free(c_shared);
            try testing.expect(core.of(c_shared).store != core.of(h_alias).store);
            const c_shared_raw = try loopReadBytes(alloc, c_shared);
            defer alloc.free(c_shared_raw);
            const alias_after = try loopReadBytes(alloc, h_alias);
            defer alloc.free(alias_after);
            try testing.expectEqualSlices(u8, alias_before, alias_after);
            try testing.expectEqualSlices(u8, c_raw, c_shared_raw);
        }

        // Host f64 reference for both entryUpMix and crossUpMixIntoWith.
        const acc_buf = try alloc.alloc(f64, c.d);
        defer alloc.free(acc_buf);
        var max_e_err: f64 = 0;
        var max_c_err: f64 = 0;
        for (0..c.l) |r| {
            for (0..c.hc) |g| {
                const ri = r * c.hc + g;
                const b_off: usize = if (c.grouped) g * c.r * c.d else 0;
                var ss_acc: f64 = 0;
                var ss_x: f64 = 0;
                for (0..c.d) |d| {
                    var a_val: f64 = 0;
                    for (0..c.r) |k| a_val += @as(f64, mid_h[ri * c.r + k]) * @as(f64, b_q[b_off + k * c.d + d]);
                    acc_buf[d] = a_val;
                    ss_acc += a_val * a_val;
                    const xv = @as(f64, anc_q[ri * c.d + d]);
                    ss_x += xv * xv;
                }
                const rms_s: f64 = stats_q[ri * 3 + 0];
                const rms_a: f64 = stats_q[ri * 3 + 1];
                const s_scale: f64 = stats_q[ri * 3 + 2];
                const rms_x: f64 = @sqrt(ss_x / @as(f64, @floatFromInt(c.d)) + eps);
                const d_scale_e: f64 = if (ss_acc > 0.0) rms_a / @sqrt(ss_acc / @as(f64, @floatFromInt(c.d)) + eps) else 0.0;
                const d_scale_c: f64 = if (ss_acc > 0.0) rms_x / @sqrt(ss_acc / @as(f64, @floatFromInt(c.d)) + eps) else 0.0;
                for (0..c.d) |d| {
                    const idx = ri * c.d + d;
                    const af: f64 = anc_q[idx];
                    const pf: f64 = prv_q[idx];
                    const gsv: f64 = gs_h[g * c.d + d];
                    const gmv: f64 = gm_h[g * c.d + d];
                    const nwv: f64 = 1.0 + @as(f64, nw_h[g * c.d + d]);
                    const s_hat = ((pf / rms_s) * nwv) * s_scale;
                    const want_e = (af + gsv * (s_hat - af)) + gmv * (acc_buf[d] * d_scale_e);
                    const want_c = @as(f64, dk_h[g * c.d + d]) * af + gmv * (acc_buf[d] * d_scale_c);
                    const ee = @abs(@as(f64, e_got[idx]) - want_e);
                    const ce = @abs(@as(f64, c_got[idx]) - want_c);
                    if (ee > max_e_err) max_e_err = ee;
                    if (ce > max_c_err) max_c_err = ce;
                }
            }
        }
        if (c.zero_b) {
            // Zero-acc guard: delta_rms_match=true must be BIT-EXACT to delta_rms_match=false when B == 0!
            var e_cfg_off = e_cfg;
            e_cfg_off.delta_rms_match = false;
            const e_off = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid_t, e_cfg_off);
            defer _ = mlx.mlx_array_free(e_off);
            const e_off_raw = try loopReadBytes(alloc, e_off);
            defer alloc.free(e_off_raw);
            try testing.expectEqualSlices(u8, e_off_raw, e_raw);

            const c_off = try loop_ops.crossUpMix(s, anc_t, mid_t, b_t, dk_t, gm_t);
            defer _ = mlx.mlx_array_free(c_off);
            const c_off_raw = try loopReadBytes(alloc, c_off);
            defer alloc.free(c_off_raw);
            try testing.expectEqualSlices(u8, c_off_raw, c_raw);
        } else {
            try testing.expect(max_e_err <= c.tol);
            try testing.expect(max_c_err <= c.tol);
        }

        // L=1 vs L=4 bit-exact joined-row parity for both entryUpMix and crossUpMixWith!
        if (c.l == 4) {
            const row_bytes = c.hc * c.d * core.itemSize(c.dt);
            for ([_]usize{ 0, 3 }) |r| {
                const a1 = try loopSliceRow(s, anc_t, 0, r);
                defer _ = mlx.mlx_array_free(a1);
                const p1 = try loopSliceRow(s, prv_t, 0, r);
                defer _ = mlx.mlx_array_free(p1);
                const st1 = try loopSliceRow(s, nc.stats, 0, r);
                defer _ = mlx.mlx_array_free(st1);
                const m1 = try loopSliceRow(s, mid_t, 0, r);
                defer _ = mlx.mlx_array_free(m1);
                const eo1 = try loop_ops.entryUpMix(s, a1, p1, st1, m1, e_cfg);
                defer _ = mlx.mlx_array_free(eo1);
                const eo1_raw = try loopReadBytes(alloc, eo1);
                defer alloc.free(eo1_raw);
                try testing.expectEqualSlices(u8, eo1_raw, e_raw[r * row_bytes .. (r + 1) * row_bytes]);

                const co1 = try loop_ops.crossUpMixWith(s, a1, m1, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
                defer _ = mlx.mlx_array_free(co1);
                const co1_raw = try loopReadBytes(alloc, co1);
                defer alloc.free(co1_raw);
                try testing.expectEqualSlices(u8, co1_raw, c_raw[r * row_bytes .. (r + 1) * row_bytes]);
            }
        }
    }

    // Arbitrary wide D > 8192 (D = 8448), non-multiple-of-4 D (D = 259), mid_hc == 1 broadcast,
    // and wide prefill L = 36 (both NAX direct_acc_ss and TILE_M = 4 fallback) all work cleanly
    // with 2-stage delta_rms_match (including in-place crossUpMixIntoWith and L=1 vs L=ec.l parity).
    const ExtraCases = [_]struct { l: usize, hc: usize, d: usize, r: usize, grouped: bool, mid_bcast: bool }{
        .{ .l = 2, .hc = 1, .d = 8448, .r = 8, .grouped = true, .mid_bcast = false },
        .{ .l = 4, .hc = 4, .d = 259, .r = 16, .grouped = true, .mid_bcast = true },
        .{ .l = 7, .hc = 4, .d = 2048, .r = 64, .grouped = true, .mid_bcast = true },
        .{ .l = 36, .hc = 2, .d = 259, .r = 16, .grouped = true, .mid_bcast = true },
        .{ .l = 36, .hc = 2, .d = 128, .r = 16, .grouped = false, .mid_bcast = true },
    };
    for (ExtraCases, 0..) |ec, eci| {
        const eps: f32 = 1e-6;
        const m_hc: usize = if (ec.mid_bcast) 1 else ec.hc;
        const b_g: usize = if (ec.grouped) ec.hc else 1;
        const anc_h = try alloc.alloc(f32, ec.l * ec.hc * ec.d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, ec.l * ec.hc * ec.d);
        defer alloc.free(prv_h);
        const mid_h = try alloc.alloc(f32, ec.l * m_hc * ec.r);
        defer alloc.free(mid_h);
        const b_h = try alloc.alloc(f32, b_g * ec.r * ec.d);
        defer alloc.free(b_h);
        const gs_h = try alloc.alloc(f32, ec.hc * ec.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, ec.hc * ec.d);
        defer alloc.free(gm_h);
        const dk_h = try alloc.alloc(f32, ec.hc * ec.d);
        defer alloc.free(dk_h);

        loopFillDeterministic(anc_h, 0x8100 + eci * 17, 1.2);
        loopFillDeterministic(prv_h, 0x8101 + eci * 17, 1.2);
        loopFillDeterministic(mid_h, 0x8102 + eci * 17, 0.7);
        loopFillDeterministic(b_h, 0x8103 + eci * 17, 0.1);
        loopFillDeterministic(gs_h, 0x8104 + eci * 17, 0.3);
        loopFillDeterministic(gm_h, 0x8105 + eci * 17, 0.25);
        loopFillDeterministic(dk_h, 0x8106 + eci * 17, 0.15);
        for (dk_h) |*v| v.* += 1.0;

        const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(ec.l), @intCast(ec.hc), @intCast(ec.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(ec.l), @intCast(ec.hc), @intCast(ec.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(prv_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(ec.l), @intCast(m_hc), @intCast(ec.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = if (ec.grouped)
            try loopMakeTensor(s, b_h, &.{ @intCast(ec.hc), @intCast(ec.r), @intCast(ec.d) }, .bfloat16)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(ec.r), @intCast(ec.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(b_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(ec.hc), @intCast(ec.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(ec.hc), @intCast(ec.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const dk_t = try loopMakeTensor(s, dk_h, &.{ @intCast(ec.hc), @intCast(ec.d) }, .float32);
        defer _ = mlx.mlx_array_free(dk_t);

        const nc = try loop_ops.entryNormConcat(s, anc_t, prv_t, null, null, .bfloat16, .mul_ref_rms, eps, gs_t);
        defer nc.deinit();

        const e_cfg: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = b_t,
            .b = b_t,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
            .delta_rms_match = true,
            .eps = eps,
        };
        const e_out = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid_t, e_cfg);
        defer _ = mlx.mlx_array_free(e_out);
        const e_raw = try loopReadBytes(alloc, e_out);
        defer alloc.free(e_raw);
        const e_got = try loopBytesToF32(alloc, e_raw, .bfloat16);
        defer alloc.free(e_got);

        const h_sole = try loopMakeTensor(s, anc_h, &.{ @intCast(ec.l), @intCast(ec.hc), @intCast(ec.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(h_sole);
        const h_sole_store = core.of(h_sole).store;
        const c_out = try loop_ops.crossUpMixIntoWith(s, h_sole, mid_t, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
        defer _ = mlx.mlx_array_free(c_out);
        try testing.expectEqual(h_sole_store, core.of(c_out).store);
        const c_raw = try loopReadBytes(alloc, c_out);
        defer alloc.free(c_raw);
        const c_got = try loopBytesToF32(alloc, c_raw, .bfloat16);
        defer alloc.free(c_got);

        const anc_raw = try loopReadBytes(alloc, anc_t);
        defer alloc.free(anc_raw);
        const anc_q = try loopBytesToF32(alloc, anc_raw, .bfloat16);
        defer alloc.free(anc_q);
        const prv_raw = try loopReadBytes(alloc, prv_t);
        defer alloc.free(prv_raw);
        const prv_q = try loopBytesToF32(alloc, prv_raw, .bfloat16);
        defer alloc.free(prv_q);
        const b_raw = try loopReadBytes(alloc, b_t);
        defer alloc.free(b_raw);
        const b_q = try loopBytesToF32(alloc, b_raw, .bfloat16);
        defer alloc.free(b_q);
        const stats_raw = try loopReadBytes(alloc, nc.stats);
        defer alloc.free(stats_raw);
        const stats_q = try loopBytesToF32(alloc, stats_raw, .float32);
        defer alloc.free(stats_q);

        const acc_buf = try alloc.alloc(f64, ec.d);
        defer alloc.free(acc_buf);
        var max_e_err: f64 = 0;
        var max_c_err: f64 = 0;
        for (0..ec.l) |r| {
            for (0..ec.hc) |g| {
                const ri = r * ec.hc + g;
                const mi = if (ec.mid_bcast) r else ri;
                const b_off: usize = if (ec.grouped) g * ec.r * ec.d else 0;
                var ss_acc: f64 = 0;
                var ss_x: f64 = 0;
                for (0..ec.d) |d| {
                    var a_val: f64 = 0;
                    for (0..ec.r) |k| a_val += @as(f64, mid_h[mi * ec.r + k]) * @as(f64, b_q[b_off + k * ec.d + d]);
                    acc_buf[d] = a_val;
                    ss_acc += a_val * a_val;
                    const xv = @as(f64, anc_q[ri * ec.d + d]);
                    ss_x += xv * xv;
                }
                const rms_s: f64 = stats_q[ri * 3 + 0];
                const rms_a: f64 = stats_q[ri * 3 + 1];
                const s_scale: f64 = stats_q[ri * 3 + 2];
                const rms_x: f64 = @sqrt(ss_x / @as(f64, @floatFromInt(ec.d)) + eps);
                const d_scale_e: f64 = if (ss_acc > 0.0) rms_a / @sqrt(ss_acc / @as(f64, @floatFromInt(ec.d)) + eps) else 0.0;
                const d_scale_c: f64 = if (ss_acc > 0.0) rms_x / @sqrt(ss_acc / @as(f64, @floatFromInt(ec.d)) + eps) else 0.0;
                for (0..ec.d) |d| {
                    const idx = ri * ec.d + d;
                    const af: f64 = anc_q[idx];
                    const pf: f64 = prv_q[idx];
                    const gsv: f64 = gs_h[g * ec.d + d];
                    const gmv: f64 = gm_h[g * ec.d + d];
                    const s_hat = (pf / rms_s) * s_scale;
                    const want_e = (af + gsv * (s_hat - af)) + gmv * (acc_buf[d] * d_scale_e);
                    const want_c = @as(f64, dk_h[g * ec.d + d]) * af + gmv * (acc_buf[d] * d_scale_c);
                    const ee = @abs(@as(f64, e_got[idx]) - want_e);
                    const ce = @abs(@as(f64, c_got[idx]) - want_c);
                    if (ee > max_e_err) max_e_err = ee;
                    if (ce > max_c_err) max_c_err = ce;
                }
            }
        }
        try testing.expect(max_e_err <= 2.5e-2);
        try testing.expect(max_c_err <= 2.5e-2);

        // Verify L=1 vs L=ec.l bit-exact joined-row parity for all L <= joined_rows_cap (and TILE_M=4 fallback).
        if (ec.l <= loop_ops.joined_rows_cap or !ec.grouped) {
            const row_bytes = ec.hc * ec.d * core.itemSize(.bfloat16);
            const r_chk = ec.l - 1;
            const a1 = try loopSliceRow(s, anc_t, 0, r_chk);
            defer _ = mlx.mlx_array_free(a1);
            const p1 = try loopSliceRow(s, prv_t, 0, r_chk);
            defer _ = mlx.mlx_array_free(p1);
            const st1 = try loopSliceRow(s, nc.stats, 0, r_chk);
            defer _ = mlx.mlx_array_free(st1);
            const m1 = try loopSliceRow(s, mid_t, 0, r_chk);
            defer _ = mlx.mlx_array_free(m1);
            const eo1 = try loop_ops.entryUpMix(s, a1, p1, st1, m1, e_cfg);
            defer _ = mlx.mlx_array_free(eo1);
            const eo1_raw = try loopReadBytes(alloc, eo1);
            defer alloc.free(eo1_raw);
            try testing.expectEqualSlices(u8, eo1_raw, e_raw[r_chk * row_bytes .. (r_chk + 1) * row_bytes]);
            const co1 = try loop_ops.crossUpMixWith(s, a1, m1, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
            defer _ = mlx.mlx_array_free(co1);
            const co1_raw = try loopReadBytes(alloc, co1);
            defer alloc.free(co1_raw);
            try testing.expectEqualSlices(u8, co1_raw, c_raw[r_chk * row_bytes .. (r_chk + 1) * row_bytes]);
        }
    }
}

test "stock loop_ops loraUpAddRope: bit-exact parity across L=1..32, R=16..140, hd=192/rd=64, mixed dtypes, non-seq pos, scale=0/-0.0, in-place, seal, and fault sweep" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Warm all dtypes and seal to prove 0 late pipelines fire across arbitrary (hd, rd, L, R).
    try loop_ops.warmLoopPipelines(s, .bfloat16);
    try loop_ops.warmLoopPipelines(s, .float16);
    try loop_ops.warmLoopPipelines(s, .float32);

    const late_before = core.pipelines_late;
    const mlx_before = mlx.engine.mlxCalls();
    const was_sealed = core.sealed;
    core.sealed = true;
    defer core.sealed = was_sealed;

    const Case = struct {
        l: usize,
        heads: usize,
        hd: usize,
        rd: usize,
        r: usize,
        base_dt: core.Dtype,
        w_dt: core.Dtype,
        out_dt: core.Dtype,
        round: loop_ops.Round,
        scale: f32,
    };
    const cases = [_]Case{
        // Exact DSv4.1 wq_b geometry (hd=192, rd=64), .trainer & .sushi, L=1..32, R=16..140 (multi-tile K).
        .{ .l = 1, .heads = 4, .hd = 192, .rd = 64, .r = 16, .base_dt = .float32, .w_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5 },
        .{ .l = 4, .heads = 4, .hd = 192, .rd = 64, .r = 64, .base_dt = .bfloat16, .w_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5 },
        .{ .l = 16, .heads = 4, .hd = 192, .rd = 64, .r = 128, .base_dt = .float32, .w_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.25 },
        .{ .l = 32, .heads = 2, .hd = 192, .rd = 64, .r = 140, .base_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .sushi, .scale = 0.75 },
        // Full-RoPE (hd == rd), non-128-multiple N (3*64=192), float16, float32, and mixed f32->f16.
        .{ .l = 7, .heads = 3, .hd = 64, .rd = 64, .r = 16, .base_dt = .float16, .w_dt = .float16, .out_dt = .float16, .round = .sushi, .scale = 0.5 },
        .{ .l = 5, .heads = 3, .hd = 64, .rd = 16, .r = 32, .base_dt = .float32, .w_dt = .float32, .out_dt = .float16, .round = .trainer, .scale = 0.5 },
        .{ .l = 3, .heads = 2, .hd = 128, .rd = 32, .r = 16, .base_dt = .float32, .w_dt = .float32, .out_dt = .float32, .round = .trainer, .scale = 0.5 },
        // scale == 0.0 and -0.0 with -0.0 in base (both base_dt == out_dt and base_dt != out_dt).
        .{ .l = 4, .heads = 2, .hd = 192, .rd = 64, .r = 16, .base_dt = .bfloat16, .w_dt = .float32, .out_dt = .bfloat16, .round = .sushi, .scale = 0.0 },
        .{ .l = 4, .heads = 2, .hd = 192, .rd = 64, .r = 16, .base_dt = .float32, .w_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = -0.0 },
    };

    for (cases, 0..) |c, ci_idx| {
        const n = c.heads * c.hd;
        const base_h = try alloc.alloc(f32, c.l * n);
        defer alloc.free(base_h);
        const mid_h = try alloc.alloc(f32, c.l * c.r);
        defer alloc.free(mid_h);
        const b_h = try alloc.alloc(f32, c.r * n);
        defer alloc.free(b_h);
        const freqs_h = try alloc.alloc(f32, c.rd / 2);
        defer alloc.free(freqs_h);
        const pos_h = try alloc.alloc(i32, c.l);
        defer alloc.free(pos_h);

        loopFillDeterministic(base_h, 0xA100 + ci_idx * 19, 2.0);
        base_h[0] = -0.0;
        base_h[c.hd - c.rd] = -0.0;
        loopFillDeterministic(mid_h, 0xA101 + ci_idx * 19, 1.0);
        loopFillDeterministic(b_h, 0xA102 + ci_idx * 19, 0.2);
        for (freqs_h, 0..) |*f, p| {
            const exp: f64 = -@as(f64, @floatFromInt(2 * p)) / @as(f64, @floatFromInt(c.rd));
            f.* = @floatCast(std.math.pow(f64, 10000.0, exp));
        }
        // Deliberately non-sequential positions (including 0 and large positions).
        for (pos_h, 0..) |*p, r| {
            p.* = switch (r % 5) {
                0 => 0,
                1 => @intCast(17 + r * 13),
                2 => @intCast(3 + r),
                3 => @intCast(4095 - r * 7),
                else => @intCast(512 + r * 31),
            };
        }

        const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(c.l), @intCast(n) }, c.base_dt);
        defer _ = mlx.mlx_array_free(base_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(n) }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const freqs_t = try loopMakeTensor(s, freqs_h, &.{@intCast(c.rd / 2)}, .float32);
        defer _ = mlx.mlx_array_free(freqs_t);
        const pos_t = blk_pos: {
            const host = mlx.engine.enter(s);
            defer host.end();
            break :blk_pos try mlx.newData(pos_h.ptr, &.{@intCast(c.l)}, .int32);
        };
        defer _ = mlx.mlx_array_free(pos_t);

        // 1. Fused loraUpAddRope vs unfused loraUpAdd + pure tail-RoPE (scale=0): 0-byte diff!
        const unfused_q = try loop_ops.loraUpAdd(s, base_t, mid_t, b_t, c.scale, c.round, c.out_dt);
        defer _ = mlx.mlx_array_free(unfused_q);
        const ref_roped = try loop_ops.loraUpAddRope(s, unfused_q, mid_t, b_t, 0.0, .sushi, freqs_t, pos_t, c.hd, c.rd, c.out_dt);
        defer _ = mlx.mlx_array_free(ref_roped);
        const got_fused = try loop_ops.loraUpAddRope(s, base_t, mid_t, b_t, c.scale, c.round, freqs_t, pos_t, c.hd, c.rd, c.out_dt);
        defer _ = mlx.mlx_array_free(got_fused);

        const ref_raw = try loopReadBytes(alloc, ref_roped);
        defer alloc.free(ref_raw);
        const got_raw = try loopReadBytes(alloc, got_fused);
        defer alloc.free(got_raw);
        try testing.expectEqualSlices(u8, ref_raw, got_raw);

        // 2. Verify nope channels match unfused_q bit-for-bit (including -0.0) and rotated tail matches CPU cos/sin math.
        const unfused_raw = try loopReadBytes(alloc, unfused_q);
        defer alloc.free(unfused_raw);
        const unfused_f = try loopBytesToF32(alloc, unfused_raw, c.out_dt);
        defer alloc.free(unfused_f);
        const got_f = try loopBytesToF32(alloc, got_raw, c.out_dt);
        defer alloc.free(got_f);
        const elem_sz = core.itemSize(c.out_dt);
        const head = c.hd - c.rd;
        for (0..c.l) |r| {
            for (0..c.heads) |h_i| {
                const h_off = r * n + h_i * c.hd;
                // Nope prefix: exact byte-for-byte identity.
                if (head > 0) {
                    try testing.expectEqualSlices(
                        u8,
                        unfused_raw[h_off * elem_sz .. (h_off + head) * elem_sz],
                        got_raw[h_off * elem_sz .. (h_off + head) * elem_sz],
                    );
                }
                // Rope tail: exact adjacent-pair rotation.
                for (0..c.rd / 2) |p| {
                    const idx0 = h_off + head + p * 2;
                    const x1: f64 = unfused_f[idx0];
                    const x2: f64 = unfused_f[idx0 + 1];
                    const theta: f64 = @as(f64, @floatFromInt(pos_h[r])) * @as(f64, freqs_h[p]);
                    const cs = @cos(theta);
                    const sn = @sin(theta);
                    const w0 = x1 * cs - x2 * sn;
                    const w1 = x1 * sn + x2 * cs;
                    const e0 = @abs(@as(f64, got_f[idx0]) - w0);
                    const e1 = @abs(@as(f64, got_f[idx0 + 1]) - w1);
                    const tol0 = switch (c.out_dt) {
                        .float32 => 1e-5 + 1e-5 * @abs(w0),
                        .float16 => 2e-3 + 2e-3 * @abs(w0),
                        else => 1e-2 + 1e-2 * @abs(w0),
                    };
                    const tol1 = switch (c.out_dt) {
                        .float32 => 1e-5 + 1e-5 * @abs(w1),
                        .float16 => 2e-3 + 2e-3 * @abs(w1),
                        else => 1e-2 + 1e-2 * @abs(w1),
                    };
                    try testing.expect(e0 <= tol0);
                    try testing.expect(e1 <= tol1);
                }
            }
        }

        // 3. In-place loraUpAddRopeInto: 0-B output allocation (same store) when base_dt == out_dt, bit-exact match.
        if (c.base_dt == c.out_dt) {
            const sole = try loopMakeTensor(s, base_h, &.{ @intCast(c.l), @intCast(n) }, c.base_dt);
            defer _ = mlx.mlx_array_free(sole);
            const sole_store = core.of(sole).store;
            const ip_out = try loop_ops.loraUpAddRopeInto(s, sole, mid_t, b_t, c.scale, c.round, freqs_t, pos_t, c.hd, c.rd, c.out_dt);
            defer _ = mlx.mlx_array_free(ip_out);
            try testing.expectEqual(sole_store, core.of(ip_out).store);
            const ip_raw = try loopReadBytes(alloc, ip_out);
            defer alloc.free(ip_raw);
            try testing.expectEqualSlices(u8, got_raw, ip_raw);
        }

        // 4. Joined L=16/32 vs solo L=1 row-by-row: 0-byte diff!
        if (c.l == 16 or c.l == 32) {
            const row_bytes = n * elem_sz;
            for ([_]usize{ 0, 1, c.l - 1 }) |r_chk| {
                const b1 = try loopSliceRow(s, base_t, 0, r_chk);
                defer _ = mlx.mlx_array_free(b1);
                const m1 = try loopSliceRow(s, mid_t, 0, r_chk);
                defer _ = mlx.mlx_array_free(m1);
                const p1 = blk_p1: {
                    const host = mlx.engine.enter(s);
                    defer host.end();
                    var pv = [1]i32{pos_h[r_chk]};
                    break :blk_p1 try mlx.newData(&pv, &.{1}, .int32);
                };
                defer _ = mlx.mlx_array_free(p1);
                const o1 = try loop_ops.loraUpAddRope(s, b1, m1, b_t, c.scale, c.round, freqs_t, p1, c.hd, c.rd, c.out_dt);
                defer _ = mlx.mlx_array_free(o1);
                const o1_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(o1_raw);
                try testing.expectEqualSlices(u8, o1_raw, got_raw[r_chk * row_bytes .. (r_chk + 1) * row_bytes]);
            }
        }
    }

    try testing.expectEqual(late_before, core.pipelines_late);
    try testing.expectEqual(mlx_before, mlx.engine.mlxCalls());

    // 5. Bounds & dtype rejection checks (0 leaked handles).
    var buf_sm: [32]f32 = @splat(0.25);
    const t2x16 = try loopMakeTensor(s, &buf_sm, &.{ 2, 16 }, .bfloat16);
    defer _ = mlx.mlx_array_free(t2x16);
    const m2x4 = try loopMakeTensor(s, buf_sm[0..8], &.{ 2, 4 }, .float32);
    defer _ = mlx.mlx_array_free(m2x4);
    const w4x16 = try loopMakeTensor(s, &buf_sm, &.{ 2, 16 }, .float32);
    defer _ = mlx.mlx_array_free(w4x16);
    const fr4 = try loopMakeTensor(s, buf_sm[0..4], &.{4}, .float32);
    defer _ = mlx.mlx_array_free(fr4);
    const pos2 = blk_pos2: {
        const host = mlx.engine.enter(s);
        defer host.end();
        var pv = [2]i32{ 0, 1 };
        break :blk_pos2 try mlx.newData(&pv, &.{2}, .int32);
    };
    defer _ = mlx.mlx_array_free(pos2);
    try expectError(error.TensorShape, loop_ops.loraUpAddRope(s, t2x16, m2x4, w4x16, 1.0, .sushi, fr4, pos2, 16, 8, .bfloat16)); // wsh[0]=2 != msh[1]=4
    const m2x2 = try loopMakeTensor(s, buf_sm[0..4], &.{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(m2x2);
    try expectError(error.TensorShape, loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 1.0, .sushi, fr4, pos2, 16, 0, .bfloat16)); // rd == 0
    try expectError(error.TensorShape, loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 1.0, .sushi, fr4, pos2, 16, 7, .bfloat16)); // rd odd
    try expectError(error.TensorShape, loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 1.0, .sushi, fr4, pos2, 14, 8, .bfloat16)); // N % hd != 0
    try expectError(error.TensorShape, loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 1.0, .sushi, fr4, pos2, 8, 16, .bfloat16)); // rd > hd
    try expectError(error.TensorDtype, loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 1.0, .sushi, fr4, m2x2, 16, 8, .bfloat16)); // pos not int32

    // 6. Cooler pool fault sweep (`core.fault`): every allocation fault inside loraUpAddRope unwinds with 0 leaks.
    const asks_before = core.fault.count();
    const probe = try loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 0.5, .sushi, fr4, pos2, 16, 8, .bfloat16);
    _ = mlx.mlx_array_free(probe);
    const n_asks = core.fault.count() - asks_before;
    try testing.expect(n_asks > 0 and n_asks < 64);
    for (1..n_asks + 1) |k| {
        core.fault.arm(k);
        defer core.fault.disarm();
        const res = loop_ops.loraUpAddRope(s, t2x16, m2x2, w4x16, 0.5, .sushi, fr4, pos2, 16, 8, .bfloat16);
        if (res) |arr| {
            _ = mlx.mlx_array_free(arr);
            return error.TestExpectedError;
        } else |e| {
            try testing.expectEqualStrings("TransientCapExceeded", mlx.settledErrorName(e));
        }
    }
}

test "stock loop_ops loraDown split-K: parity across L=1..33, K=1024..8192, R=1..256, G=1..8, layouts 0/1/2, stacked vs unstacked 0-ULP, ctr reset, seal, and fault sweep" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Warm all dtypes and seal to prove 0 late pipelines fire across all (K, G, R, L, layout, dtype).
    try loop_ops.warmLoopPipelines(s, .bfloat16);
    try loop_ops.warmLoopPipelines(s, .float16);
    try loop_ops.warmLoopPipelines(s, .float32);

    const late_before = core.pipelines_late;
    const mlx_before = mlx.engine.mlxCalls();
    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    const Case = struct {
        layout: u8, // 0 = 2D, 1 = stream shared-A, 2 = stream grouped-A, 3 = grouped [G,L,K]
        l: usize,
        g: usize,
        k: usize,
        r: usize,
        x_dt: core.Dtype,
        w_dt: core.Dtype,
        tol: f64,
    };
    const cases = [_]Case{
        // Exact DSv4.1 decode/verify shapes (K=1280, 2304, 4096, 5120, 8192), plus K=1024, non-256-mult K=1028,
        // non-4-mult R=1/3, R=64, L=1..4 split-K, and L=5 / K=1022 non-split-K fallback.
        .{ .layout = 0, .l = 1, .g = 1, .k = 1024, .r = 1, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 5e-2 },
        .{ .layout = 0, .l = 2, .g = 1, .k = 1028, .r = 3, .x_dt = .bfloat16, .w_dt = .float32, .tol = 5e-2 },
        .{ .layout = 0, .l = 3, .g = 1, .k = 1280, .r = 16, .x_dt = .float16, .w_dt = .float16, .tol = 3e-2 },
        .{ .layout = 0, .l = 4, .g = 1, .k = 2304, .r = 16, .x_dt = .bfloat16, .w_dt = .float32, .tol = 8e-2 },
        .{ .layout = 0, .l = 1, .g = 1, .k = 5120, .r = 32, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 1.5e-1 },
        .{ .layout = 0, .l = 4, .g = 1, .k = 5120, .r = 64, .x_dt = .float32, .w_dt = .float32, .tol = 5e-4 },
        .{ .layout = 0, .l = 2, .g = 1, .k = 8192, .r = 16, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 2e-1 },
        // Stream layouts (shared A and grouped A) with G=4.
        .{ .layout = 1, .l = 2, .g = 4, .k = 1280, .r = 16, .x_dt = .bfloat16, .w_dt = .float32, .tol = 8e-2 },
        .{ .layout = 2, .l = 3, .g = 4, .k = 2304, .r = 16, .x_dt = .float16, .w_dt = .float32, .tol = 5e-2 },
        // Grouped [G, L, K] with G=8 (wo_a K=4096) and G=4.
        .{ .layout = 3, .l = 1, .g = 8, .k = 4096, .r = 16, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 1.5e-1 },
        .{ .layout = 3, .l = 4, .g = 8, .k = 4096, .r = 16, .x_dt = .bfloat16, .w_dt = .float32, .tol = 1.5e-1 },
        .{ .layout = 3, .l = 2, .g = 4, .k = 1024, .r = 32, .x_dt = .float32, .w_dt = .float32, .tol = 2e-4 },
        // Joined L=32 (split-K cap), large-R/large-L (G=8 R=32 L=20 and G=1 R=256 L=20 exercising rk_i+=128),
        // and fallback paths: L=33 (>32) and K=1022 ((K & 3) != 0).
        .{ .layout = 0, .l = 32, .g = 1, .k = 1024, .r = 16, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 5e-2 },
        .{ .layout = 3, .l = 20, .g = 8, .k = 1024, .r = 32, .x_dt = .bfloat16, .w_dt = .bfloat16, .tol = 5e-2 },
        .{ .layout = 0, .l = 20, .g = 1, .k = 1024, .r = 256, .x_dt = .bfloat16, .w_dt = .float32, .tol = 5e-2 },
        .{ .layout = 0, .l = 33, .g = 1, .k = 1024, .r = 16, .x_dt = .bfloat16, .w_dt = .float32, .tol = 5e-2 },
        .{ .layout = 0, .l = 2, .g = 1, .k = 1022, .r = 16, .x_dt = .float32, .w_dt = .float32, .tol = 2e-4 },
    };

    for (cases, 0..) |c, ci_idx| {
        const grouped_w = (c.layout == 2 or c.layout == 3);
        const w_g: usize = if (grouped_w) c.g else 1;
        const x_h = try alloc.alloc(f32, c.l * c.g * c.k);
        defer alloc.free(x_h);
        const a_h = try alloc.alloc(f32, w_g * c.r * c.k);
        defer alloc.free(a_h);
        loopFillDeterministic(x_h, 0xB100 + ci_idx * 17, 1.0);
        loopFillDeterministic(a_h, 0xB101 + ci_idx * 17, 0.15);
        loopQuantizeHost(x_h, c.x_dt);
        loopQuantizeHost(a_h, c.w_dt);

        const x_t = switch (c.layout) {
            0 => try loopMakeTensor(s, x_h, &.{ @intCast(c.l), @intCast(c.k) }, c.x_dt),
            1, 2 => try loopMakeTensor(s, x_h, &.{ @intCast(c.l), @intCast(c.g), @intCast(c.k) }, c.x_dt),
            else => try loopMakeTensor(s, x_h, &.{ @intCast(c.g), @intCast(c.l), @intCast(c.k) }, c.x_dt),
        };
        defer _ = mlx.mlx_array_free(x_t);
        const a_t = if (grouped_w)
            try loopMakeTensor(s, a_h, &.{ @intCast(c.g), @intCast(c.r), @intCast(c.k) }, c.w_dt)
        else
            try loopMakeTensor(s, a_h, &.{ @intCast(c.r), @intCast(c.k) }, c.w_dt);
        defer _ = mlx.mlx_array_free(a_t);

        const out_t = blk_down: {
            core.sealed = true;
            defer core.sealed = false;
            break :blk_down if (c.layout == 1 or c.layout == 2)
                try loop_ops.loraDownStream(s, x_t, a_t)
            else
                try loop_ops.loraDown(s, x_t, a_t);
        };
        defer _ = mlx.mlx_array_free(out_t);

        const got_raw = try loopReadBytes(alloc, out_t);
        defer alloc.free(got_raw);
        const got_f = try loopBytesToF32(alloc, got_raw, .float32);
        defer alloc.free(got_f);

        // Verify f64 dot-product parity across every (g, l, r).
        var max_err: f64 = 0;
        for (0..c.g) |g_i| {
            for (0..c.l) |l_i| {
                const ri: usize = switch (c.layout) {
                    0 => l_i,
                    1, 2 => l_i * c.g + g_i,
                    else => g_i * c.l + l_i,
                };
                for (0..c.r) |rk| {
                    const a_off: usize = (if (grouped_w) (g_i * c.r + rk) else rk) * c.k;
                    var acc: f64 = 0;
                    for (0..c.k) |ki| acc += @as(f64, x_h[ri * c.k + ki]) * @as(f64, a_h[a_off + ki]);
                    const err = @abs(@as(f64, got_f[ri * c.r + rk]) - acc);
                    if (err > max_err) max_err = err;
                }
            }
        }
        try testing.expect(max_err <= c.tol);

        // Joined L=4 / L=20 / L=32 vs solo L=1 bit-exact parity (identical split-K S and chunk_k).
        if ((c.l == 4 or c.l == 20 or c.l == 32) and (c.layout == 0 or c.layout == 3)) {
            const slice_axis: usize = if (c.layout == 0) 0 else 1;
            const row_bytes = c.r * @sizeOf(f32);
            for ([_]usize{ 0, c.l - 1 }) |r_chk| {
                const x1_view = try loopSliceRow(s, x_t, slice_axis, r_chk);
                defer _ = mlx.mlx_array_free(x1_view);
                var x1 = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x1);
                try mlx.check(mlx.mlx_contiguous(&x1, x1_view, false, s));
                const o1 = blk_o1: {
                    core.sealed = true;
                    defer core.sealed = false;
                    break :blk_o1 try loop_ops.loraDown(s, x1, a_t);
                };
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                for (0..c.g) |g_i| {
                    const got_off = (if (c.layout == 0) r_chk else g_i * c.l + r_chk) * row_bytes;
                    try testing.expectEqualSlices(u8, solo_raw[g_i * row_bytes .. (g_i + 1) * row_bytes], got_raw[got_off .. got_off + row_bytes]);
                }
            }
        }
    }

    // Stacked (R=32) vs unstacked (R=16 + R=16) 0-ULP bit-exact parity for K=5120 G=1 and K=4096 G=8 (L=1, 4, 20)!
    for ([_]struct { g: usize, k: usize }{ .{ .g = 1, .k = 5120 }, .{ .g = 8, .k = 4096 } }) |sc_case| {
        for ([_]usize{ 1, 4, 20 }) |l| {
            const r_stk: usize = 32;
            const r_half: usize = 16;
            const x_h = try alloc.alloc(f32, sc_case.g * l * sc_case.k);
            defer alloc.free(x_h);
            const a_stk_h = try alloc.alloc(f32, sc_case.g * r_stk * sc_case.k);
            defer alloc.free(a_stk_h);
            const a0_h = try alloc.alloc(f32, sc_case.g * r_half * sc_case.k);
            defer alloc.free(a0_h);
            const a1_h = try alloc.alloc(f32, sc_case.g * r_half * sc_case.k);
            defer alloc.free(a1_h);
            loopFillDeterministic(x_h, 0xB400 + l * 7 + sc_case.g, 1.0);
            loopFillDeterministic(a_stk_h, 0xB401 + l * 7 + sc_case.g, 0.15);
            for (0..sc_case.g) |g_i| {
                const src_g = a_stk_h[g_i * r_stk * sc_case.k .. (g_i + 1) * r_stk * sc_case.k];
                @memcpy(a0_h[g_i * r_half * sc_case.k .. (g_i + 1) * r_half * sc_case.k], src_g[0 .. r_half * sc_case.k]);
                @memcpy(a1_h[g_i * r_half * sc_case.k .. (g_i + 1) * r_half * sc_case.k], src_g[r_half * sc_case.k .. r_stk * sc_case.k]);
            }

            const x_t = if (sc_case.g == 1)
                try loopMakeTensor(s, x_h, &.{ @intCast(l), @intCast(sc_case.k) }, .bfloat16)
            else
                try loopMakeTensor(s, x_h, &.{ @intCast(sc_case.g), @intCast(l), @intCast(sc_case.k) }, .bfloat16);
            defer _ = mlx.mlx_array_free(x_t);
            const a_stk_t = if (sc_case.g == 1)
                try loopMakeTensor(s, a_stk_h, &.{ r_stk, @intCast(sc_case.k) }, .bfloat16)
            else
                try loopMakeTensor(s, a_stk_h, &.{ @intCast(sc_case.g), r_stk, @intCast(sc_case.k) }, .bfloat16);
            defer _ = mlx.mlx_array_free(a_stk_t);
            const a0_t = if (sc_case.g == 1)
                try loopMakeTensor(s, a0_h, &.{ r_half, @intCast(sc_case.k) }, .bfloat16)
            else
                try loopMakeTensor(s, a0_h, &.{ @intCast(sc_case.g), r_half, @intCast(sc_case.k) }, .bfloat16);
            defer _ = mlx.mlx_array_free(a0_t);
            const a1_t = if (sc_case.g == 1)
                try loopMakeTensor(s, a1_h, &.{ r_half, @intCast(sc_case.k) }, .bfloat16)
            else
                try loopMakeTensor(s, a1_h, &.{ @intCast(sc_case.g), r_half, @intCast(sc_case.k) }, .bfloat16);
            defer _ = mlx.mlx_array_free(a1_t);

            const o_stk, const o0, const o1 = blk_stk: {
                core.sealed = true;
                defer core.sealed = false;
                const a_o = try loop_ops.loraDown(s, x_t, a_stk_t);
                errdefer _ = mlx.mlx_array_free(a_o);
                const b_o = try loop_ops.loraDown(s, x_t, a0_t);
                errdefer _ = mlx.mlx_array_free(b_o);
                const c_o = try loop_ops.loraDown(s, x_t, a1_t);
                break :blk_stk .{ a_o, b_o, c_o };
            };
            defer _ = mlx.mlx_array_free(o_stk);
            defer _ = mlx.mlx_array_free(o0);
            defer _ = mlx.mlx_array_free(o1);

            const stk_raw = try loopReadBytes(alloc, o_stk);
            defer alloc.free(stk_raw);
            const o0_raw = try loopReadBytes(alloc, o0);
            defer alloc.free(o0_raw);
            const o1_raw = try loopReadBytes(alloc, o1);
            defer alloc.free(o1_raw);

            const half_bytes = r_half * @sizeOf(f32);
            const full_bytes = r_stk * @sizeOf(f32);
            for (0..sc_case.g * l) |row| {
                try testing.expectEqualSlices(u8, o0_raw[row * half_bytes .. (row + 1) * half_bytes], stk_raw[row * full_bytes .. row * full_bytes + half_bytes]);
                try testing.expectEqualSlices(u8, o1_raw[row * half_bytes .. (row + 1) * half_bytes], stk_raw[row * full_bytes + half_bytes .. (row + 1) * full_bytes]);
            }
        }
    }

    // Repeated back-to-back launches (16 iterations) + verify counter page self-resets to 0!
    {
        const x_h = try alloc.alloc(f32, 4 * 5120);
        defer alloc.free(x_h);
        const a_h = try alloc.alloc(f32, 32 * 5120);
        defer alloc.free(a_h);
        loopFillDeterministic(x_h, 0xB700, 1.0);
        loopFillDeterministic(a_h, 0xB701, 0.1);
        const x_t = try loopMakeTensor(s, x_h, &.{ 4, 5120 }, .bfloat16);
        defer _ = mlx.mlx_array_free(x_t);
        const a_t = try loopMakeTensor(s, a_h, &.{ 32, 5120 }, .bfloat16);
        defer _ = mlx.mlx_array_free(a_t);

        core.sealed = true;
        defer core.sealed = false;
        const ref = try loop_ops.loraDown(s, x_t, a_t);
        defer _ = mlx.mlx_array_free(ref);
        const ref_raw = try loopReadBytes(alloc, ref);
        defer alloc.free(ref_raw);
        for (0..16) |_| {
            const cur = try loop_ops.loraDown(s, x_t, a_t);
            defer _ = mlx.mlx_array_free(cur);
            const cur_raw = try loopReadBytes(alloc, cur);
            defer alloc.free(cur_raw);
            try testing.expectEqualSlices(u8, ref_raw, cur_raw);
        }
        const ctr = try core.counterPage();
        defer core.release(ctr);
        for (std.mem.bytesAsSlice(u32, try core.hostBytes(ctr))[0..core.counter_words]) |w| {
            try testing.expectEqual(@as(u32, 0), w);
        }

        // Cooler pool fault sweep (`core.fault`): every allocation fault unwinds with 0 leaks.
        const asks_before = core.fault.count();
        const probe = try loop_ops.loraDown(s, x_t, a_t);
        _ = mlx.mlx_array_free(probe);
        const n_asks = core.fault.count() - asks_before;
        try testing.expect(n_asks > 0 and n_asks < 64);
        for (1..n_asks + 1) |k| {
            core.fault.arm(k);
            defer core.fault.disarm();
            const res = loop_ops.loraDown(s, x_t, a_t);
            if (res) |arr| {
                _ = mlx.mlx_array_free(arr);
                return error.TestExpectedError;
            } else |e| {
                try testing.expectEqualStrings("TransientCapExceeded", mlx.settledErrorName(e));
            }
        }
    }

    try testing.expectEqual(late_before, core.pipelines_late);
    try testing.expectEqual(mlx_before, mlx.engine.mlxCalls());
}

test "stock loop_ops loraUpAddRmsNorm multi-TG counted: parity across L=1..33, N=512..5123, R=16/140, trainer/sushi, scale=0/-0.0, ctr reset, seal, and fault sweep" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    // Warm all dtypes and seal to prove 0 late pipelines fire across MT and 1-TG fallback paths.
    try loop_ops.warmLoopPipelines(s, .bfloat16);
    try loop_ops.warmLoopPipelines(s, .float16);
    try loop_ops.warmLoopPipelines(s, .float32);

    const late_before = core.pipelines_late;
    const mlx_before = mlx.engine.mlxCalls();
    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;

    const Case = struct {
        l: usize,
        n: usize,
        r: usize,
        base_dt: core.Dtype,
        w_dt: core.Dtype,
        nw_dt: core.Dtype,
        out_dt: core.Dtype,
        round: loop_ops.Round,
        scale: f32,
        tol: f64,
    };
    const cases = [_]Case{
        // Multi-TG counted decode & narrow verify (L=1..4) across N=512, 1280, 1536, 5120, odd 5123.
        .{ .l = 1, .n = 512, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 2, .n = 1280, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 3, .n = 1536, .r = 16, .base_dt = .bfloat16, .w_dt = .float32, .nw_dt = .float32, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 4, .n = 5120, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .float32, .out_dt = .float32, .round = .trainer, .scale = 0.5, .tol = 2e-5 },
        .{ .l = 2, .n = 5123, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        // Multi-tile R=140 (>128), float16, and scale=0.0 / -0.0 with -0.0 in base.
        .{ .l = 4, .n = 1536, .r = 140, .base_dt = .bfloat16, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 2, .n = 1280, .r = 16, .base_dt = .float16, .w_dt = .float16, .nw_dt = .float16, .out_dt = .float16, .round = .sushi, .scale = 0.5, .tol = 5e-3 },
        .{ .l = 3, .n = 1536, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.0, .tol = 2e-2 },
        .{ .l = 2, .n = 1536, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .trainer, .scale = -0.0, .tol = 2e-2 },
        // Joined L=32 (multi-TG cap, including max scratch N=8192 -> 32*64=2048 words) and L=33 (1-TG fallback).
        .{ .l = 32, .n = 1536, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 32, .n = 8192, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 33, .n = 2064, .r = 16, .base_dt = .bfloat16, .w_dt = .bfloat16, .nw_dt = .bfloat16, .out_dt = .bfloat16, .round = .sushi, .scale = 0.5, .tol = 2e-2 },
        .{ .l = 33, .n = 4112, .r = 16, .base_dt = .float32, .w_dt = .float32, .nw_dt = .float32, .out_dt = .bfloat16, .round = .trainer, .scale = 0.5, .tol = 2e-2 },
    };

    for (cases, 0..) |c, ci_idx| {
        const base_h = try alloc.alloc(f32, c.l * c.n);
        defer alloc.free(base_h);
        const mid_h = try alloc.alloc(f32, c.l * c.r);
        defer alloc.free(mid_h);
        const b_h = try alloc.alloc(f32, c.r * c.n);
        defer alloc.free(b_h);
        const nw_h = try alloc.alloc(f32, c.n);
        defer alloc.free(nw_h);
        loopFillDeterministic(base_h, 0xC100 + ci_idx * 19, 2.0);
        base_h[0] = -0.0;
        loopFillDeterministic(mid_h, 0xC101 + ci_idx * 19, 1.0);
        loopFillDeterministic(b_h, 0xC102 + ci_idx * 19, 0.2);
        loopFillDeterministic(nw_h, 0xC103 + ci_idx * 19, 1.5);

        const base_t = try loopMakeTensor(s, base_h, &.{ @intCast(c.l), @intCast(c.n) }, c.base_dt);
        defer _ = mlx.mlx_array_free(base_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.n) }, c.w_dt);
        defer _ = mlx.mlx_array_free(b_t);
        const nw_t = try loopMakeTensor(s, nw_h, &.{@intCast(c.n)}, c.nw_dt);
        defer _ = mlx.mlx_array_free(nw_t);

        const ref_y = blk_ry: {
            core.sealed = true;
            defer core.sealed = false;
            break :blk_ry try loop_ops.loraUpAdd(s, base_t, mid_t, b_t, c.scale, c.round, c.out_dt);
        };
        defer _ = mlx.mlx_array_free(ref_y);
        var ref_rn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_rn);
        try mlx.check(mlx.mlx_fast_rms_norm(&ref_rn, ref_y, nw_t, 1e-6, s));
        var ref_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_out);
        try mlx.check(mlx.mlx_astype(&ref_out, ref_rn, c.out_dt, s));

        const got_out = blk_got: {
            core.sealed = true;
            defer core.sealed = false;
            break :blk_got try loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, c.scale, c.round, nw_t, 1e-6, c.out_dt);
        };
        defer _ = mlx.mlx_array_free(got_out);

        const ref_raw = try loopReadBytes(alloc, ref_out);
        defer alloc.free(ref_raw);
        const got_raw = try loopReadBytes(alloc, got_out);
        defer alloc.free(got_raw);

        const ref_f = try loopBytesToF32(alloc, ref_raw, c.out_dt);
        defer alloc.free(ref_f);
        const got_f = try loopBytesToF32(alloc, got_raw, c.out_dt);
        defer alloc.free(got_f);
        var max_err: f64 = 0;
        var ulp_diffs: usize = 0;
        for (ref_f, got_f) |rv, gv| {
            const err = @abs(@as(f64, gv) - @as(f64, rv));
            if (err > max_err) max_err = err;
            if (rv != gv) ulp_diffs += 1;
        }
        try testing.expect(max_err <= c.tol);
        if (c.out_dt != .float32) try testing.expect(ulp_diffs * 20 <= ref_f.len + 20);

        // Joined L=2..32 vs solo L=1 bit-exact parity!
        if (c.l >= 2 and c.l <= loop_ops.joined_rows_cap) {
            const row_bytes = c.n * core.itemSize(c.out_dt);
            for ([_]usize{ 0, c.l - 1 }) |r_chk| {
                const b1 = try loopSliceRow(s, base_t, 0, r_chk);
                defer _ = mlx.mlx_array_free(b1);
                const m1 = try loopSliceRow(s, mid_t, 0, r_chk);
                defer _ = mlx.mlx_array_free(m1);
                const o1 = blk_o1r: {
                    core.sealed = true;
                    defer core.sealed = false;
                    break :blk_o1r try loop_ops.loraUpAddRmsNorm(s, b1, m1, b_t, c.scale, c.round, nw_t, 1e-6, c.out_dt);
                };
                defer _ = mlx.mlx_array_free(o1);
                const solo_raw = try loopReadBytes(alloc, o1);
                defer alloc.free(solo_raw);
                try testing.expectEqualSlices(u8, solo_raw, got_raw[r_chk * row_bytes .. (r_chk + 1) * row_bytes]);
            }
        }
    }

    // Repeated back-to-back launches (16 iterations), counter self-reset check, and Cooler pool fault sweep!
    {
        const n: usize = 1536;
        const r: usize = 16;
        const base_h = try alloc.alloc(f32, 4 * n);
        defer alloc.free(base_h);
        const mid_h = try alloc.alloc(f32, 4 * r);
        defer alloc.free(mid_h);
        const b_h = try alloc.alloc(f32, r * n);
        defer alloc.free(b_h);
        const nw_h = try alloc.alloc(f32, n);
        defer alloc.free(nw_h);
        loopFillDeterministic(base_h, 0xC700, 1.5);
        loopFillDeterministic(mid_h, 0xC701, 0.8);
        loopFillDeterministic(b_h, 0xC702, 0.2);
        loopFillDeterministic(nw_h, 0xC703, 1.2);
        const base_t = try loopMakeTensor(s, base_h, &.{ 4, n }, .bfloat16);
        defer _ = mlx.mlx_array_free(base_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ 4, r }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = try loopMakeTensor(s, b_h, &.{ r, n }, .bfloat16);
        defer _ = mlx.mlx_array_free(b_t);
        const nw_t = try loopMakeTensor(s, nw_h, &.{n}, .bfloat16);
        defer _ = mlx.mlx_array_free(nw_t);

        core.sealed = true;
        defer core.sealed = false;
        const ref = try loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, 0.5, .sushi, nw_t, 1e-6, .bfloat16);
        defer _ = mlx.mlx_array_free(ref);
        const ref_raw = try loopReadBytes(alloc, ref);
        defer alloc.free(ref_raw);
        for (0..16) |_| {
            const cur = try loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, 0.5, .sushi, nw_t, 1e-6, .bfloat16);
            defer _ = mlx.mlx_array_free(cur);
            const cur_raw = try loopReadBytes(alloc, cur);
            defer alloc.free(cur_raw);
            try testing.expectEqualSlices(u8, ref_raw, cur_raw);
        }
        const ctr = try core.counterPage();
        defer core.release(ctr);
        for (std.mem.bytesAsSlice(u32, try core.hostBytes(ctr))[0..core.counter_words]) |w| {
            try testing.expectEqual(@as(u32, 0), w);
        }

        const asks_before = core.fault.count();
        const probe = try loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, 0.5, .sushi, nw_t, 1e-6, .bfloat16);
        _ = mlx.mlx_array_free(probe);
        const n_asks = core.fault.count() - asks_before;
        try testing.expect(n_asks > 0 and n_asks < 64);
        for (1..n_asks + 1) |k| {
            core.fault.arm(k);
            defer core.fault.disarm();
            const res = loop_ops.loraUpAddRmsNorm(s, base_t, mid_t, b_t, 0.5, .sushi, nw_t, 1e-6, .bfloat16);
            if (res) |arr| {
                _ = mlx.mlx_array_free(arr);
                return error.TestExpectedError;
            } else |e| {
                try testing.expectEqualStrings("TransientCapExceeded", mlx.settledErrorName(e));
            }
        }
    }

    try testing.expectEqual(late_before, core.pipelines_late);
    try testing.expectEqual(mlx_before, mlx.engine.mlxCalls());
}

test "stock loop_ops: v3 zero-copy mid_hc==1 broadcast bit-exact vs tiled mid at edge L/R/D" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const Cases = [_]struct { l: usize, hc: usize, d: usize, r: usize, grouped: bool }{
        .{ .l = 1, .hc = 2, .d = 259, .r = 17, .grouped = true },
        .{ .l = 3, .hc = 2, .d = 259, .r = 17, .grouped = false },
        .{ .l = 5, .hc = 3, .d = 257, .r = 129, .grouped = true },
        .{ .l = 17, .hc = 2, .d = 2048, .r = 64, .grouped = true },
        .{ .l = 32, .hc = 2, .d = 259, .r = 17, .grouped = true },
        .{ .l = 33, .hc = 2, .d = 259, .r = 17, .grouped = true },
        .{ .l = 36, .hc = 4, .d = 128, .r = 33, .grouped = false },
        .{ .l = 65, .hc = 2, .d = 128, .r = 1, .grouped = true },
    };
    for (Cases, 0..) |c, ci_idx| {
        const anc_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(prv_h);
        const mid_row = try alloc.alloc(f32, c.l * c.r);
        defer alloc.free(mid_row);
        const mid3_h = try alloc.alloc(f32, c.l * c.hc * c.r);
        defer alloc.free(mid3_h);
        const b_g: usize = if (c.grouped) c.hc else 1;
        const b_h = try alloc.alloc(f32, b_g * c.r * c.d);
        defer alloc.free(b_h);
        const gs_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gm_h);
        const dk_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(dk_h);

        loopFillDeterministic(anc_h, 0xA700 + ci_idx * 31, 1.1);
        loopFillDeterministic(prv_h, 0xA701 + ci_idx * 31, 1.1);
        loopFillDeterministic(mid_row, 0xA702 + ci_idx * 31, 0.6);
        loopFillDeterministic(b_h, 0xA703 + ci_idx * 31, 0.1);
        loopFillDeterministic(gs_h, 0xA704 + ci_idx * 31, 0.4);
        loopFillDeterministic(gm_h, 0xA705 + ci_idx * 31, 0.3);
        loopFillDeterministic(dk_h, 0xA706 + ci_idx * 31, 0.2);
        for (dk_h) |*v| v.* += 1.0;
        for (0..c.l) |r| for (0..c.hc) |h|
            @memcpy(mid3_h[(r * c.hc + h) * c.r ..][0..c.r], mid_row[r * c.r ..][0..c.r]);

        const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(prv_t);
        const mid1_t = try loopMakeTensor(s, mid_row, &.{ @intCast(c.l), 1, @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid1_t);
        const mid3_t = try loopMakeTensor(s, mid3_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid3_t);
        const b_t = if (c.grouped)
            try loopMakeTensor(s, b_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, .bfloat16)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.d) }, .bfloat16);
        defer _ = mlx.mlx_array_free(b_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const dk_t = try loopMakeTensor(s, dk_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(dk_t);

        const nc = try loop_ops.entryNormConcat(s, anc_t, prv_t, null, null, .bfloat16, .mul_ref_rms, 1e-6, gs_t);
        defer nc.deinit();

        const e_cfg: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = b_t,
            .b = b_t,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
        };
        const e1 = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid1_t, e_cfg);
        defer _ = mlx.mlx_array_free(e1);
        const e3 = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid3_t, e_cfg);
        defer _ = mlx.mlx_array_free(e3);
        const e1_raw = try loopReadBytes(alloc, e1);
        defer alloc.free(e1_raw);
        const e3_raw = try loopReadBytes(alloc, e3);
        defer alloc.free(e3_raw);
        try testing.expectEqualSlices(u8, e3_raw, e1_raw);

        const c1 = try loop_ops.crossUpMix(s, anc_t, mid1_t, b_t, dk_t, gm_t);
        defer _ = mlx.mlx_array_free(c1);
        const c3 = try loop_ops.crossUpMix(s, anc_t, mid3_t, b_t, dk_t, gm_t);
        defer _ = mlx.mlx_array_free(c3);
        const c1_raw = try loopReadBytes(alloc, c1);
        defer alloc.free(c1_raw);
        const c3_raw = try loopReadBytes(alloc, c3);
        defer alloc.free(c3_raw);
        try testing.expectEqualSlices(u8, c3_raw, c1_raw);
    }
}

test "stock loop_ops: v4 delta_rms_match wide-prefill matmul and TILE_M=4 edge shapes vs f64 ref" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const Cases = [_]struct { l: usize, hc: usize, d: usize, r: usize, dt: core.Dtype, wdt: core.Dtype, grouped: bool, mid_bcast: bool, tol: f64 }{
        .{ .l = 36, .hc = 2, .d = 8193, .r = 17, .dt = .bfloat16, .wdt = .bfloat16, .grouped = true, .mid_bcast = true, .tol = 2.5e-2 },
        .{ .l = 36, .hc = 2, .d = 259, .r = 257, .dt = .bfloat16, .wdt = .float16, .grouped = true, .mid_bcast = false, .tol = 2.5e-2 },
        .{ .l = 33, .hc = 3, .d = 257, .r = 1, .dt = .float16, .wdt = .float16, .grouped = true, .mid_bcast = true, .tol = 2.5e-2 },
        .{ .l = 36, .hc = 2, .d = 129, .r = 3, .dt = .float32, .wdt = .float32, .grouped = true, .mid_bcast = true, .tol = 2e-5 },
        .{ .l = 65, .hc = 2, .d = 260, .r = 5, .dt = .bfloat16, .wdt = .bfloat16, .grouped = false, .mid_bcast = true, .tol = 2.5e-2 },
    };
    for (Cases, 0..) |c, ci_idx| {
        const eps: f32 = 1e-6;
        const m_hc: usize = if (c.mid_bcast) 1 else c.hc;
        const anc_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(prv_h);
        const mid_h = try alloc.alloc(f32, c.l * m_hc * c.r);
        defer alloc.free(mid_h);
        const b_g: usize = if (c.grouped) c.hc else 1;
        const b_h = try alloc.alloc(f32, b_g * c.r * c.d);
        defer alloc.free(b_h);
        const gs_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gm_h);
        const dk_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(dk_h);

        loopFillDeterministic(anc_h, 0xB800 + ci_idx * 37, 1.2);
        loopFillDeterministic(prv_h, 0xB801 + ci_idx * 37, 1.2);
        loopFillDeterministic(mid_h, 0xB802 + ci_idx * 37, 0.7);
        loopFillDeterministic(b_h, 0xB803 + ci_idx * 37, 0.1);
        loopFillDeterministic(gs_h, 0xB804 + ci_idx * 37, 0.35);
        loopFillDeterministic(gm_h, 0xB805 + ci_idx * 37, 0.3);
        loopFillDeterministic(dk_h, 0xB806 + ci_idx * 37, 0.2);
        for (dk_h) |*v| v.* += 1.0;

        const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(prv_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(m_hc), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = if (c.grouped)
            try loopMakeTensor(s, b_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, c.wdt)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.d) }, c.wdt);
        defer _ = mlx.mlx_array_free(b_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);
        const dk_t = try loopMakeTensor(s, dk_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(dk_t);

        const nc = try loop_ops.entryNormConcat(s, anc_t, prv_t, null, null, c.dt, .mul_ref_rms, eps, gs_t);
        defer nc.deinit();

        const e_cfg: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = b_t,
            .b = b_t,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
            .delta_rms_match = true,
            .eps = eps,
        };
        const e_out = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid_t, e_cfg);
        defer _ = mlx.mlx_array_free(e_out);
        const h_sole = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, c.dt);
        defer _ = mlx.mlx_array_free(h_sole);
        const c_out = try loop_ops.crossUpMixIntoWith(s, h_sole, mid_t, b_t, dk_t, gm_t, .{ .delta_rms_match = true, .eps = eps });
        defer _ = mlx.mlx_array_free(c_out);

        const e_raw = try loopReadBytes(alloc, e_out);
        defer alloc.free(e_raw);
        const e_got = try loopBytesToF32(alloc, e_raw, c.dt);
        defer alloc.free(e_got);
        const c_raw = try loopReadBytes(alloc, c_out);
        defer alloc.free(c_raw);
        const c_got = try loopBytesToF32(alloc, c_raw, c.dt);
        defer alloc.free(c_got);

        const anc_raw = try loopReadBytes(alloc, anc_t);
        defer alloc.free(anc_raw);
        const anc_q = try loopBytesToF32(alloc, anc_raw, c.dt);
        defer alloc.free(anc_q);
        const prv_raw = try loopReadBytes(alloc, prv_t);
        defer alloc.free(prv_raw);
        const prv_q = try loopBytesToF32(alloc, prv_raw, c.dt);
        defer alloc.free(prv_q);
        const b_raw = try loopReadBytes(alloc, b_t);
        defer alloc.free(b_raw);
        const b_q = try loopBytesToF32(alloc, b_raw, c.wdt);
        defer alloc.free(b_q);
        const stats_raw = try loopReadBytes(alloc, nc.stats);
        defer alloc.free(stats_raw);
        const stats_q = try loopBytesToF32(alloc, stats_raw, .float32);
        defer alloc.free(stats_q);

        const acc_buf = try alloc.alloc(f64, c.d);
        defer alloc.free(acc_buf);
        var max_e: f64 = 0;
        var max_c: f64 = 0;
        for (0..c.l) |r| {
            for (0..c.hc) |g| {
                const ri = r * c.hc + g;
                const mi = if (c.mid_bcast) r else ri;
                const b_off: usize = if (c.grouped) g * c.r * c.d else 0;
                var ss_acc: f64 = 0;
                var ss_x: f64 = 0;
                for (0..c.d) |d| {
                    var a_val: f64 = 0;
                    for (0..c.r) |k| a_val += @as(f64, mid_h[mi * c.r + k]) * @as(f64, b_q[b_off + k * c.d + d]);
                    acc_buf[d] = a_val;
                    ss_acc += a_val * a_val;
                    const xv = @as(f64, anc_q[ri * c.d + d]);
                    ss_x += xv * xv;
                }
                const rms_s: f64 = stats_q[ri * 3 + 0];
                const rms_a: f64 = stats_q[ri * 3 + 1];
                const s_scale: f64 = stats_q[ri * 3 + 2];
                const rms_x: f64 = @sqrt(ss_x / @as(f64, @floatFromInt(c.d)) + eps);
                const d_e: f64 = if (ss_acc > 0.0) rms_a / @sqrt(ss_acc / @as(f64, @floatFromInt(c.d)) + eps) else 0.0;
                const d_c: f64 = if (ss_acc > 0.0) rms_x / @sqrt(ss_acc / @as(f64, @floatFromInt(c.d)) + eps) else 0.0;
                for (0..c.d) |d| {
                    const idx = ri * c.d + d;
                    const af: f64 = anc_q[idx];
                    const pf: f64 = prv_q[idx];
                    const gsv: f64 = gs_h[g * c.d + d];
                    const gmv: f64 = gm_h[g * c.d + d];
                    const s_hat = (pf / rms_s) * s_scale;
                    const want_e = (af + gsv * (s_hat - af)) + gmv * (acc_buf[d] * d_e);
                    const want_c = @as(f64, dk_h[g * c.d + d]) * af + gmv * (acc_buf[d] * d_c);
                    const ee = @abs(@as(f64, e_got[idx]) - want_e);
                    const ce = @abs(@as(f64, c_got[idx]) - want_c);
                    if (ee > max_e) max_e = ee;
                    if (ce > max_c) max_c = ce;
                }
            }
        }
        errdefer std.debug.print("delta_rms_match case {d}: max_e={e:.6} max_c={e:.6} tol={e:.6}\n", .{ ci_idx, max_e, max_c, c.tol });
        try testing.expect(max_e <= c.tol);
        try testing.expect(max_c <= c.tol);
    }
}

test "stock loop_ops: v4 delta_rms_match wide-prefill keeps full f32 projection for bf16 weights" {
    const mlx = @import("../mlx.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    const was_enabled = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was_enabled);
    mlx.engine.hold();
    defer mlx.engine.unhold();
    const s = mlx.engine.stream();

    const Cases = [_]struct { l: usize, hc: usize, d: usize, r: usize, wdt: core.Dtype, grouped: bool, mid_bcast: bool }{
        .{ .l = 36, .hc = 2, .d = 257, .r = 17, .wdt = .bfloat16, .grouped = false, .mid_bcast = true },
        .{ .l = 36, .hc = 2, .d = 257, .r = 17, .wdt = .bfloat16, .grouped = true, .mid_bcast = true },
        .{ .l = 36, .hc = 2, .d = 257, .r = 17, .wdt = .bfloat16, .grouped = false, .mid_bcast = false },
        .{ .l = 36, .hc = 2, .d = 257, .r = 17, .wdt = .bfloat16, .grouped = true, .mid_bcast = false },
    };
    for (Cases, 0..) |c, ci_idx| {
        const eps: f32 = 1e-6;
        const m_hc: usize = if (c.mid_bcast) 1 else c.hc;
        const anc_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(anc_h);
        const prv_h = try alloc.alloc(f32, c.l * c.hc * c.d);
        defer alloc.free(prv_h);
        const mid_h = try alloc.alloc(f32, c.l * m_hc * c.r);
        defer alloc.free(mid_h);
        const b_g: usize = if (c.grouped) c.hc else 1;
        const b_h = try alloc.alloc(f32, b_g * c.r * c.d);
        defer alloc.free(b_h);
        const gs_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gs_h);
        const gm_h = try alloc.alloc(f32, c.hc * c.d);
        defer alloc.free(gm_h);
        loopFillDeterministic(anc_h, 0xC900 + ci_idx * 41, 1.0);
        loopFillDeterministic(prv_h, 0xC901 + ci_idx * 41, 1.0);
        loopFillDeterministic(mid_h, 0xC902 + ci_idx * 41, 0.7);
        loopFillDeterministic(b_h, 0xC903 + ci_idx * 41, 0.1);
        loopFillDeterministic(gs_h, 0xC904 + ci_idx * 41, 0.3);
        loopFillDeterministic(gm_h, 0xC905 + ci_idx * 41, 0.25);

        const anc_t = try loopMakeTensor(s, anc_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(anc_t);
        const prv_t = try loopMakeTensor(s, prv_h, &.{ @intCast(c.l), @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(prv_t);
        const mid_t = try loopMakeTensor(s, mid_h, &.{ @intCast(c.l), @intCast(m_hc), @intCast(c.r) }, .float32);
        defer _ = mlx.mlx_array_free(mid_t);
        const b_t = if (c.grouped)
            try loopMakeTensor(s, b_h, &.{ @intCast(c.hc), @intCast(c.r), @intCast(c.d) }, c.wdt)
        else
            try loopMakeTensor(s, b_h, &.{ @intCast(c.r), @intCast(c.d) }, c.wdt);
        defer _ = mlx.mlx_array_free(b_t);
        const gs_t = try loopMakeTensor(s, gs_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gs_t);
        const gm_t = try loopMakeTensor(s, gm_h, &.{ @intCast(c.hc), @intCast(c.d) }, .float32);
        defer _ = mlx.mlx_array_free(gm_t);

        const nc = try loop_ops.entryNormConcat(s, anc_t, prv_t, null, null, .float32, .mul_ref_rms, eps, gs_t);
        defer nc.deinit();
        const e_cfg: loop_ops.EntryBuffers = .{
            .gs = gs_t,
            .gm = gm_t,
            .a_t = b_t,
            .b = b_t,
            .s_hat_mode = .mul_ref_rms,
            .gs_is_tanh = true,
            .delta_rms_match = true,
            .eps = eps,
        };
        const e_out = try loop_ops.entryUpMix(s, anc_t, prv_t, nc.stats, mid_t, e_cfg);
        defer _ = mlx.mlx_array_free(e_out);
        const e_raw = try loopReadBytes(alloc, e_out);
        defer alloc.free(e_raw);
        const e_got = try loopBytesToF32(alloc, e_raw, .float32);
        defer alloc.free(e_got);

        const anc_raw = try loopReadBytes(alloc, anc_t);
        defer alloc.free(anc_raw);
        const anc_q = try loopBytesToF32(alloc, anc_raw, .float32);
        defer alloc.free(anc_q);
        const prv_raw = try loopReadBytes(alloc, prv_t);
        defer alloc.free(prv_raw);
        const prv_q = try loopBytesToF32(alloc, prv_raw, .float32);
        defer alloc.free(prv_q);
        const b_raw = try loopReadBytes(alloc, b_t);
        defer alloc.free(b_raw);
        const b_q = try loopBytesToF32(alloc, b_raw, c.wdt);
        defer alloc.free(b_q);
        const stats_raw = try loopReadBytes(alloc, nc.stats);
        defer alloc.free(stats_raw);
        const stats_q = try loopBytesToF32(alloc, stats_raw, .float32);
        defer alloc.free(stats_q);

        const acc_buf = try alloc.alloc(f64, c.d);
        defer alloc.free(acc_buf);
        var max_e: f64 = 0;
        for (0..c.l) |r| {
            for (0..c.hc) |g| {
                const ri = r * c.hc + g;
                const mi = if (c.mid_bcast) r else ri;
                const b_off: usize = if (c.grouped) g * c.r * c.d else 0;
                var ss_acc: f64 = 0;
                for (0..c.d) |d| {
                    var a_val: f64 = 0;
                    for (0..c.r) |k| a_val += @as(f64, mid_h[mi * c.r + k]) * @as(f64, b_q[b_off + k * c.d + d]);
                    acc_buf[d] = a_val;
                    ss_acc += a_val * a_val;
                }
                const rms_s: f64 = stats_q[ri * 3 + 0];
                const rms_a: f64 = stats_q[ri * 3 + 1];
                const s_scale: f64 = stats_q[ri * 3 + 2];
                const d_e: f64 = if (ss_acc > 0.0) rms_a / @sqrt(ss_acc / @as(f64, @floatFromInt(c.d)) + eps) else 0.0;
                for (0..c.d) |d| {
                    const idx = ri * c.d + d;
                    const af: f64 = anc_q[idx];
                    const pf: f64 = prv_q[idx];
                    const s_hat = (pf / rms_s) * s_scale;
                    const want = (af + gs_h[g * c.d + d] * (s_hat - af)) + gm_h[g * c.d + d] * (acc_buf[d] * d_e);
                    const e = @abs(@as(f64, e_got[idx]) - want);
                    if (e > max_e) max_e = e;
                }
            }
        }
        try testing.expect(max_e <= 2e-5);
    }
}

test "stock F1: Split-K NAX dense matmul and quantized gather NAX partial row/col tiles match reference without barrier divergence" {
    const mlx = @import("../mlx.zig");
    const quantized = @import("quantized.zig");
    try mlx.requireGpu();
    const alloc = testing.allocator;

    // 1. Dense BF16/FP16 Split-K NAX with unaligned M in 17..31 (BM=32, WM=2, SM=16),
    //    33..63 (BM=64, WM=2, SM=32), and unaligned N (33 <= N % 64 <= 63) at K=1024.
    const DenseCase = struct { m: usize, n: usize, k: usize, dt: Dtype, tol: f64 };
    const dense_cases = [_]DenseCase{
        .{ .m = 8, .n = 97, .k = 1024, .dt = .bfloat16, .tol = 0.25 }, // BM=16, WM=1, WN=2, N%64=33
        .{ .m = 17, .n = 128, .k = 1024, .dt = .bfloat16, .tol = 0.25 }, // BM=32, WM=2, SM=16 (warp 0..1 full, warp 2..3 tail=1)
        .{ .m = 20, .n = 109, .k = 1024, .dt = .bfloat16, .tol = 0.25 }, // BM=32, WM=2, WN=2, M=20, N%64=45
        .{ .m = 31, .n = 127, .k = 1024, .dt = .float16, .tol = 0.05 }, // BM=32, M=31, N%64=63
        .{ .m = 33, .n = 128, .k = 1024, .dt = .bfloat16, .tol = 0.25 }, // BM=64, WM=2, SM=32 (warp 0..1 full, warp 2..3 tail=1)
        .{ .m = 47, .n = 109, .k = 1024, .dt = .bfloat16, .tol = 0.25 }, // BM=64, M=47, N%64=45
        .{ .m = 63, .n = 97, .k = 1024, .dt = .float16, .tol = 0.05 }, // BM=64, M=63, N%64=33
    };
    for (dense_cases, 0..) |c, ci| {
        const a_f32 = try alloc.alloc(f32, c.m * c.k);
        defer alloc.free(a_f32);
        const b_f32 = try alloc.alloc(f32, c.n * c.k);
        defer alloc.free(b_f32);
        loopFillDeterministic(a_f32, 0xF100 + ci * 13, 0.25);
        loopFillDeterministic(b_f32, 0xF101 + ci * 13, 0.25);

        const a_raw = try alloc.alloc(u16, c.m * c.k);
        defer alloc.free(a_raw);
        const b_raw = try alloc.alloc(u16, c.n * c.k);
        defer alloc.free(b_raw);
        for (a_f32, a_raw) |v, *dst| {
            dst.* = if (c.dt == .bfloat16) @truncate(@as(u32, @bitCast(v)) >> 16) else @bitCast(@as(f16, @floatCast(v)));
        }
        for (b_f32, b_raw) |v, *dst| {
            dst.* = if (c.dt == .bfloat16) @truncate(@as(u32, @bitCast(v)) >> 16) else @bitCast(@as(f16, @floatCast(v)));
        }

        const a_t = try core.fromHost(std.mem.sliceAsBytes(a_raw), c.dt, &.{ @intCast(c.m), @intCast(c.k) });
        defer core.release(a_t);
        const b_t = try core.fromHost(std.mem.sliceAsBytes(b_raw), c.dt, &.{ @intCast(c.n), @intCast(c.k) });
        defer core.release(b_t);
        const bt_t = try ops.transpose(b_t, &.{ 1, 0 });
        defer core.release(bt_t);

        const y_t = try matmul.matmul(a_t, bt_t);
        defer core.release(y_t);
        const y_bytes = try core.hostBytes(y_t);
        const y_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, y_bytes));

        var max_err: f64 = 0;
        for (0..c.m) |row| {
            for (0..c.n) |col| {
                var acc: f64 = 0;
                for (0..c.k) |kk| {
                    const av: f64 = if (c.dt == .bfloat16)
                        @as(f32, @bitCast(@as(u32, a_raw[row * c.k + kk]) << 16))
                    else
                        @floatCast(@as(f16, @bitCast(a_raw[row * c.k + kk])));
                    const bv: f64 = if (c.dt == .bfloat16)
                        @as(f32, @bitCast(@as(u32, b_raw[col * c.k + kk]) << 16))
                    else
                        @floatCast(@as(f16, @bitCast(b_raw[col * c.k + kk])));
                    acc += av * bv;
                }
                const got: f64 = if (c.dt == .bfloat16)
                    @as(f32, @bitCast(@as(u32, y_u16[row * c.n + col]) << 16))
                else
                    @floatCast(@as(f16, @bitCast(y_u16[row * c.n + col])));
                const e = @abs(got - acc);
                if (e > max_err) max_err = e;
            }
        }
        errdefer std.debug.print("F1 dense split-K NAX case {d} (M={d} N={d} K={d}): max_err={e:.4} tol={e:.4}\n", .{ ci, c.m, c.n, c.k, max_err, c.tol });
        try testing.expect(max_err <= c.tol);
    }

    // 2. Quantized Gather NAX (`affine_gather_qmm_rhs_nax_fc_nt` and `fp_gather_qmm_rhs_nax_fc`)
    //    with partial expert row tiles `SM <= tgp_bm < BM` (both BM=32/SM=16 and BM=64/SM=32)
    //    and unaligned N/K.
    const GatherCase = struct { e0_rows: usize, e1_rows: usize, n: usize, k: usize };
    const gather_cases = [_]GatherCase{
        .{ .e0_rows = 20, .e1_rows = 25, .n = 128, .k = 128 }, // BM=32, SM=16, aligned N/K
        .{ .e0_rows = 20, .e1_rows = 25, .n = 109, .k = 96 }, // BM=32, SM=16, unaligned N/K
        .{ .e0_rows = 40, .e1_rows = 55, .n = 109, .k = 128 }, // BM=64, SM=32, unaligned N
    };
    for (gather_cases, 0..) |gc, gi| {
        const total_m = gc.e0_rows + gc.e1_rows;
        const w_f32 = try alloc.alloc(f32, 2 * gc.n * gc.k);
        defer alloc.free(w_f32);
        const x_f32 = try alloc.alloc(f32, total_m * gc.k);
        defer alloc.free(x_f32);
        loopFillDeterministic(w_f32, 0xF200 + gi * 17, 0.5);
        loopFillDeterministic(x_f32, 0xF201 + gi * 17, 0.5);

        const w_u16 = try alloc.alloc(u16, w_f32.len);
        defer alloc.free(w_u16);
        const x_u16 = try alloc.alloc(u16, x_f32.len);
        defer alloc.free(x_u16);
        for (w_f32, w_u16) |v, *dst| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        for (x_f32, x_u16) |v, *dst| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);

        const ids = try alloc.alloc(u32, total_m);
        defer alloc.free(ids);
        for (0..gc.e0_rows) |i| ids[i] = 0;
        for (gc.e0_rows..total_m) |i| ids[i] = 1;

        const w_bf16 = try core.fromHost(std.mem.sliceAsBytes(w_u16), .bfloat16, &.{ 2, @intCast(gc.n), @intCast(gc.k) });
        defer core.release(w_bf16);
        const x_bf16 = try core.fromHost(std.mem.sliceAsBytes(x_u16), .bfloat16, &.{ @intCast(total_m), 1, @intCast(gc.k) });
        defer core.release(x_bf16);
        const idx_t = try core.fromHost(std.mem.sliceAsBytes(ids), .uint32, &.{@intCast(total_m)});
        defer core.release(idx_t);

        // 2a. Affine 4-bit (group=32, hits affine_gather_qmm_rhs_nax_fc_nt).
        {
            const q = try stock.quantize(w_bf16, 32, 4);
            defer for (q) |t| core.release(t);
            const deq = try stock.dequantize(q[0], q[1], q[2], 32, 4, .affine, null, .bfloat16);
            defer core.release(deq);
            const deq_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(deq)));
            const deq_copy = try alloc.dupe(u16, deq_u16);
            defer alloc.free(deq_copy);

            const got_t = try quantized.gatherQmm(x_bf16, q[0], q[1], q[2], null, idx_t, .affine, 32, 4, true);
            defer core.release(got_t);
            const got_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(got_t)));

            var max_err: f64 = 0;
            for (0..total_m) |row| {
                const e = ids[row];
                for (0..gc.n) |col| {
                    var acc: f64 = 0;
                    for (0..gc.k) |kk| {
                        const av: f64 = @as(f32, @bitCast(@as(u32, x_u16[row * gc.k + kk]) << 16));
                        const wv: f64 = @as(f32, @bitCast(@as(u32, deq_copy[(e * gc.n + col) * gc.k + kk]) << 16));
                        acc += av * wv;
                    }
                    const gv: f64 = @as(f32, @bitCast(@as(u32, got_u16[row * gc.n + col]) << 16));
                    const err = @abs(gv - acc);
                    if (err > max_err) max_err = err;
                }
            }
            errdefer std.debug.print("F1 affine gather NAX case {d}: max_err={e:.4}\n", .{ gi, max_err });
            try testing.expect(max_err <= 0.25);
        }

        // 2b. MXFP4 (group=32, 4-bit, hits fp_gather_qmm_rhs_nax_fc -> fp_gather_qmm_rhs_nax_body).
        {
            const qw_words = try alloc.alloc(u32, 2 * gc.n * (gc.k / 8));
            defer alloc.free(qw_words);
            const qs_bytes = try alloc.alloc(u8, 2 * gc.n * (gc.k / 32));
            defer alloc.free(qs_bytes);
            for (qw_words, 0..) |*word, i| {
                const seed: u32 = @truncate((i *% 2654435761) ^ (gi *% 0x9E3779B9) ^ 0x5A3C_A519);
                word.* = seed;
            }
            for (qs_bytes, 0..) |*sc, i| {
                // E8M0 exponent around 2^-3 .. 2^-1 (124..126) so values stay well-scaled in BF16.
                sc.* = @intCast(124 + ((i + gi) % 3));
            }

            const qw_t = try core.fromHost(
                std.mem.sliceAsBytes(qw_words),
                .uint32,
                &.{ 2, @intCast(gc.n), @intCast(gc.k / 8) },
            );
            defer core.release(qw_t);
            const qs_t = try core.fromHost(
                qs_bytes,
                .uint8,
                &.{ 2, @intCast(gc.n), @intCast(gc.k / 32) },
            );
            defer core.release(qs_t);

            const deq = try stock.dequantize(qw_t, qs_t, null, 32, 4, .mxfp4, null, .bfloat16);
            defer core.release(deq);
            const deq_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(deq)));
            const deq_copy = try alloc.dupe(u16, deq_u16);
            defer alloc.free(deq_copy);

            const got_t = try quantized.gatherQmm(x_bf16, qw_t, qs_t, null, null, idx_t, .mxfp4, 32, 4, true);
            defer core.release(got_t);
            const got_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(got_t)));

            var max_err: f64 = 0;
            for (0..total_m) |row| {
                const e = ids[row];
                for (0..gc.n) |col| {
                    var acc: f64 = 0;
                    for (0..gc.k) |kk| {
                        const av: f64 = @as(f32, @bitCast(@as(u32, x_u16[row * gc.k + kk]) << 16));
                        const wv: f64 = @as(f32, @bitCast(@as(u32, deq_copy[(e * gc.n + col) * gc.k + kk]) << 16));
                        acc += av * wv;
                    }
                    const gv: f64 = @as(f32, @bitCast(@as(u32, got_u16[row * gc.n + col]) << 16));
                    const err = @abs(gv - acc);
                    if (err > max_err) max_err = err;
                }
            }
            errdefer std.debug.print("F1 mxfp4 gather NAX case {d}: max_err={e:.4}\n", .{ gi, max_err });
            try testing.expect(max_err <= 0.25);
        }
    }

    // 3. MXFP4 `fp_qmm_t_nax_fc` (non-split-K NAX via `m > 64` or wide `N`) with unaligned M/N tail warps.
    {
        const m: usize = 81; // BM=64, SM=32 -> tile 1 has 17 rows (warp 0..1 partial=17, warp 2..3 inactive=-15)
        const n: usize = 109;
        const k: usize = 128;
        const x_f32 = try alloc.alloc(f32, m * k);
        defer alloc.free(x_f32);
        loopFillDeterministic(x_f32, 0xF301, 0.5);
        const x_u16 = try alloc.alloc(u16, m * k);
        defer alloc.free(x_u16);
        for (x_f32, x_u16) |v, *dst| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        const qw_words = try alloc.alloc(u32, n * (k / 8));
        defer alloc.free(qw_words);
        const qs_bytes = try alloc.alloc(u8, n * (k / 32));
        defer alloc.free(qs_bytes);
        for (qw_words, 0..) |*word, i| word.* = @truncate((i *% 2654435761) ^ 0x5A3C_A519);
        for (qs_bytes, 0..) |*sc, i| sc.* = @intCast(124 + (i % 3));

        const x_t = try core.fromHost(std.mem.sliceAsBytes(x_u16), .bfloat16, &.{ @intCast(m), @intCast(k) });
        defer core.release(x_t);
        const qw_t = try core.fromHost(std.mem.sliceAsBytes(qw_words), .uint32, &.{ @intCast(n), @intCast(k / 8) });
        defer core.release(qw_t);
        const qs_t = try core.fromHost(qs_bytes, .uint8, &.{ @intCast(n), @intCast(k / 32) });
        defer core.release(qs_t);

        const deq = try stock.dequantize(qw_t, qs_t, null, 32, 4, .mxfp4, null, .bfloat16);
        defer core.release(deq);
        const deq_copy = try alloc.dupe(u16, @as([]const u16, @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(deq)))));
        defer alloc.free(deq_copy);

        const got_t = try quantized.quantizedMatmul(x_t, qw_t, qs_t, null, .mxfp4, 32, 4);
        defer core.release(got_t);
        const got_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, try core.hostBytes(got_t)));

        var max_err: f64 = 0;
        for (0..m) |row| {
            for (0..n) |col| {
                var acc: f64 = 0;
                for (0..k) |kk| {
                    const av: f64 = @as(f32, @bitCast(@as(u32, x_u16[row * k + kk]) << 16));
                    const wv: f64 = @as(f32, @bitCast(@as(u32, deq_copy[col * k + kk]) << 16));
                    acc += av * wv;
                }
                const gv: f64 = @as(f32, @bitCast(@as(u32, got_u16[row * n + col]) << 16));
                const err = @abs(gv - acc);
                if (err > max_err) max_err = err;
            }
        }
        errdefer std.debug.print("F1 mxfp4 qmm_t_nax_fc (M=81 N=109 K=128): max_err={e:.4}\n", .{max_err});
        try testing.expect(max_err <= 0.25);
    }
}

test "stock: StockKey packed u64 bijection has zero collisions across all kinds and forget invalidates fast cache" {
    const a = testing.allocator;
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(a);

    const record = struct {
        fn put(map: *std.AutoHashMapUnmanaged(u64, void), alloc: std.mem.Allocator, k: u64) !void {
            const gop = try map.getOrPut(alloc, k);
            try testing.expect(!gop.found_existing);
        }
    }.put;

    const dtypes = [_]core.Dtype{ .float16, .bfloat16, .float32, .int32, .uint32, .uint8, .bool_ };
    // Norm / unary-stock families
    for (dtypes) |d| {
        const dc = stock.StockKey.dtypeCode(d);
        for ([_]u1{ 0, 1 }) |looped| {
            try record(&seen, a, (stock.StockKey.Norm{ .kind = .rms_norm, .dtype = dc, .f0 = looped }).bits());
            try record(&seen, a, (stock.StockKey.Norm{ .kind = .layer_norm, .dtype = dc, .f0 = looped }).bits());
            try record(&seen, a, (stock.StockKey.Norm{ .kind = .logsumexp_last, .dtype = dc, .f0 = looped }).bits());
            for ([_]u1{ 0, 1 }) |prec| {
                try record(&seen, a, (stock.StockKey.Norm{ .kind = .softmax_last, .dtype = dc, .f0 = looped, .f1 = prec }).bits());
            }
        }
        try record(&seen, a, (stock.StockKey.Norm{ .kind = .depthwise_conv1d, .dtype = dc }).bits());
        for ([_]u1{ 0, 1 }) |s| for ([_]u1{ 0, 1 }) |f| for ([_]u1{ 0, 1 }) |tr| {
            try record(&seen, a, (stock.StockKey.Norm{ .kind = .rope, .dtype = dc, .f0 = s, .f1 = f, .f2 = tr }).bits());
        };
    }

    // Quantized families
    for ([_]u2{ 0, 1, 2 }) |mode| {
        for ([_]core.Dtype{ .float16, .bfloat16, .float32 }) |d| {
            const dc = stock.StockKey.dtypeCode(d);
            for ([_]u8{ 32, 64, 128 }) |g| {
                for ([_]u4{ 2, 3, 4, 6, 8 }) |b| {
                    try record(&seen, a, (stock.StockKey.Quant{ .kind = .dequantize, .mode = mode, .dtype = dc, .group = g, .qbits = b }).bits());
                    if (mode == 0) try record(&seen, a, (stock.StockKey.Quant{ .kind = .quantize, .dtype = dc, .group = g, .qbits = b }).bits());
                    for ([_]u1{ 0, 1 }) |f0| {
                        try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_gather_qmv, .mode = mode, .dtype = dc, .group = g, .qbits = b, .f0 = f0 }).bits());
                        try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_qmm_splitk, .mode = mode, .dtype = dc, .group = g, .qbits = b, .f0 = f0 }).bits());
                        for ([_]u1{ 0, 1 }) |f1| {
                            try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_qmv, .mode = mode, .dtype = dc, .group = g, .qbits = b, .f0 = f0, .f1 = f1 }).bits());
                            try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_qmm, .mode = mode, .dtype = dc, .group = g, .qbits = b, .f0 = f0, .f1 = f1 }).bits());
                            try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_qmm_nax, .mode = mode, .dtype = dc, .group = g, .qbits = b, .a = 32, .f0 = f0, .f1 = f1 }).bits());
                            try record(&seen, a, (stock.StockKey.Quant{ .kind = .q_qmm_nax, .mode = mode, .dtype = dc, .group = g, .qbits = b, .a = 64, .f0 = f0, .f1 = f1 }).bits());
                        }
                    }
                    try record(&seen, a, (stock.StockKey.QmvQuad{ .mode = mode, .dtype = dc, .group = g, .qbits = b, .k = 128, .batched = 0 }).bits());
                    try record(&seen, a, (stock.StockKey.QmvQuad{ .mode = mode, .dtype = dc, .group = g, .qbits = b, .k = 256, .batched = 1 }).bits());
                    try record(&seen, a, (stock.StockKey.GatherQmmRhs{ .mode = mode, .nax = 1, .dtype = dc, .group = g, .qbits = b, .bm = 32, .bn = 64, .bk = 64, .wm = 2, .wn = 2, .align_n = 1, .align_k = 1 }).bits());
                    try record(&seen, a, (stock.StockKey.GatherQmmRhs{ .mode = mode, .nax = 1, .dtype = dc, .group = g, .qbits = b, .bm = 64, .bn = 64, .bk = 64, .wm = 2, .wn = 2, .align_n = 0, .align_k = 1 }).bits());
                }
            }
        }
    }

    // Matmul SteelTile with bk=512 (verifies u10 bk field has no truncation vs bk=256).
    const k_bk256 = (stock.StockKey.SteelTile{ .kind = .mm_fused, .nax = 1, .a_t = 0, .b_t = 1, .dtype = stock.StockKey.dtypeCode(.bfloat16), .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4, .f0 = 0, .f1 = 1, .f2 = 1, .f3 = 1 }).bits();
    const k_bk512 = (stock.StockKey.SteelTile{ .kind = .mm_fused, .nax = 1, .a_t = 0, .b_t = 1, .dtype = stock.StockKey.dtypeCode(.bfloat16), .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4, .f0 = 0, .f1 = 1, .f2 = 1, .f3 = 1 }).bits();
    try record(&seen, a, k_bk256);
    try record(&seen, a, k_bk512);

    // OpsElem distinct tags & modes
    for (0..47) |tag_id| {
        for (0..11) |m| {
            try record(&seen, a, (stock.StockKey.OpsElem{
                .tag_id = @intCast(tag_id),
                .mode = @intCast(m),
                .n_in = 2,
                .in0 = stock.StockKey.dtypeCode(.bfloat16),
                .in1 = stock.StockKey.dtypeCode(.bfloat16),
                .in2 = 0,
                .out = stock.StockKey.dtypeCode(.bfloat16),
            }).bits());
        }
    }

    // Verify `fast_pipelines` hit + `stock.forget` invalidation on a synthetic sentinel key.
    const test_key = (stock.StockKey.Norm{ .kind = .rms_norm, .dtype = 15, .f0 = 1, .f1 = 1, .f2 = 1 }).bits();
    const fake_pipe: metal.Pipeline = .{ .raw = @ptrFromInt(0x1234), .max_threads = 256 };
    stock.putFast(test_key, fake_pipe);
    try testing.expectEqual(fake_pipe, stock.lookupFast(test_key).?);
    stock.forget("__nonexistent_forget_test_key__");
    try testing.expectEqual(@as(?metal.Pipeline, null), stock.lookupFast(test_key));
}

test "stock packed take and concat preserve bits across alignment changes after seal" {
    try @import("../mlx.zig").requireGpu();
    const idx = try core.fromHost(std.mem.sliceAsBytes(&[_]i32{ -1, 0 }), .int32, &.{2});
    defer core.release(idx);
    const previous_profile = core.kernel_prof_hook;
    core.kernel_prof_hook = true;
    defer core.kernel_prof_hook = previous_profile;
    try core.sync();
    defer core.resetKernelProfile();
    const was_sealed = core.sealed;
    defer core.sealed = was_sealed;
    inline for (.{ u16, u32 }, .{ Dtype.bfloat16, Dtype.float32 }) |T, dtype| {
        core.sealed = false;
        var data: [17]T = undefined;
        for (&data, 0..) |*v, i| v.* = std.math.maxInt(T) - @as(T, @intCast(i));
        const base = try core.fromHost(std.mem.sliceAsBytes(&data), dtype, &.{17});
        defer core.release(base);
        const empty = try ops.slice(idx, &.{0}, &.{0}, &.{1});
        defer core.release(empty);
        const zero = try ops.take(base, empty, 0);
        defer core.release(zero);
        const joined_zero = try ops.concatenate(&.{ zero, zero }, 0);
        defer core.release(joined_zero);
        try testing.expectEqual(0, joined_zero.size());
        const late = core.pipelines_late;
        core.sealed = true;
        for ([_]c_int{ 1, 0 }) |off| {
            const flat = try ops.slice(base, &.{off}, &.{off + 16}, &.{1});
            defer core.release(flat);
            const table = try ops.reshape(flat, &.{ 2, 2, 4 });
            defer core.release(table);
            core.resetKernelProfile();
            const picked = try ops.take(table, idx, 1);
            defer core.release(picked);
            const joined = try ops.concatenate(&.{ table, picked }, 2);
            defer core.release(joined);
            const got = try core.hostBytes(joined);
            const take_name = if (off == 0) "sushi_ops_take_w8" else if (T == u16) "sushi_ops_take_w2" else "sushi_ops_take_w4";
            const concat_name = if (off == 0 and T == u16) "sushi_ops_concat2_w8" else if (T == u16) "sushi_ops_concat2_w2" else "sushi_ops_concat2_w4";
            var saw_take = false;
            var saw_concat = false;
            for (core.kernelProfile()) |k| {
                saw_take = saw_take or std.mem.indexOf(u8, k.name, take_name) != null;
                saw_concat = saw_concat or std.mem.indexOf(u8, k.name, concat_name) != null;
            }
            try testing.expect(saw_take and saw_concat);
            for (0..4) |row| {
                const start: usize = @intCast(off);
                const a = start + row * 4;
                const b = start + (row ^ 1) * 4;
                const pos = row * 8 * @sizeOf(T);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(data[a..][0..4]), got[pos..][0 .. 4 * @sizeOf(T)]);
                try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(data[b..][0..4]), got[pos + 4 * @sizeOf(T) ..][0 .. 4 * @sizeOf(T)]);
            }
        }
        try testing.expectEqual(late, core.pipelines_late);
    }
}

test "stock metallib: group-2 SIMD pair GEMV g13 vs g17 _lr PSO headroom and GPU bit-exact parity" {
    try @import("../mlx.zig").requireGpu();
    const dev = try metal.device();
    const l = try stock.lib(dev);
    const names = try l.functionNames(testing.allocator);
    defer {
        for (names) |s| testing.allocator.free(s);
        testing.allocator.free(names);
    }
    var have: std.StringHashMapUnmanaged(void) = .empty;
    defer have.deinit(testing.allocator);
    for (names) |s| try have.put(testing.allocator, s, {});

    const catalog = @import("../metallib_catalog.zig");
    const kernel_mod = @import("kernel.zig");
    const os: device.Os = .{ .major = 26, .minor = 4 };
    const g13 = device.Profile.from("applegpu_g13s", os, false);
    const g17 = device.Profile.from("applegpu_g17s", os, false);

    const idim: c_int = 256;
    const odim: c_int = 32;
    const nsplit: c_int = 2;
    const it: usize = @intCast(@divExact(idim, 16));
    const ot: usize = @intCast(@divExact(odim, 16));

    var prng = std.Random.DefaultPrng.init(0x1338_62_AA);
    const rnd = prng.random();

    // Prepared inputs for max 3 slots (`[6, 256]` f16) with finite non-zero values.
    var prep_host: [6 * 256]u16 = undefined;
    for (&prep_host) |*h| {
        const v: f32 = (@as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -64, 64))) + 0.5) / 128.0;
        h.* = @bitCast(@as(f16, @floatCast(v)));
    }
    const prep1 = try core.fromHost(std.mem.sliceAsBytes(prep_host[0 .. 2 * 256]), .float16, &.{ 2, idim });
    defer core.release(prep1);
    const prep3 = try core.fromHost(std.mem.sliceAsBytes(&prep_host), .float16, &.{ 6, idim });
    defer core.release(prep3);

    // Slots: nslots=1 (`[0]` -> m=1) and nslots=3 (`[0, 0, 1]` -> expert 0 m=2, expert 1 m=1).
    const slots1 = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{0}), .uint32, &.{1});
    defer core.release(slots1);
    const slots3 = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 0, 0, 1 }), .uint32, &.{3});
    defer core.release(slots3);

    // Single-rate trellises `[2, IT=16, OT=2, 64]` u16 for pair_gemv_prepared_grouped_g2.
    var sr_tg_host: [2 * it * ot * 64]u16 = undefined;
    var sr_tu_host: [2 * it * ot * 64]u16 = undefined;
    for (&sr_tg_host) |*w| w.* = rnd.int(u16);
    for (&sr_tu_host) |*w| w.* = rnd.int(u16);
    const sr_tg = try core.fromHost(std.mem.sliceAsBytes(&sr_tg_host), .uint16, &.{ 2, @intCast(it), @intCast(ot), 64 });
    defer core.release(sr_tg);
    const sr_tu = try core.fromHost(std.mem.sliceAsBytes(&sr_tu_host), .uint16, &.{ 2, @intCast(it), @intCast(ot), 64 });
    defer core.release(sr_tu);

    // Mixed-rate ragged trellises: expert 0 `(40, 56)`, expert 1 `(64, 40)` (`40x56_64x40`, pair1 w16).
    const rg_tg_len = it * ot * (40 + 64);
    const rg_tu_len = it * ot * (56 + 40);
    var rg_tg_host: [rg_tg_len]u16 = undefined;
    var rg_tu_host: [rg_tu_len]u16 = undefined;
    for (&rg_tg_host) |*w| w.* = rnd.int(u16);
    for (&rg_tu_host) |*w| w.* = rnd.int(u16);
    const rg_tg = try core.fromHost(std.mem.sliceAsBytes(&rg_tg_host), .uint16, &.{@intCast(rg_tg_len)});
    defer core.release(rg_tg);
    const rg_tu = try core.fromHost(std.mem.sliceAsBytes(&rg_tu_host), .uint16, &.{@intCast(rg_tu_len)});
    defer core.release(rg_tu);

    const meta_words = [_]u32{
        40, 56, 40, 0, 0,                                    0,                                    0, 0,
        64, 40, 64, 1, @intCast(it * ot * 40 / 2), @intCast(it * ot * 56 / 2), 0, 0,
    };
    const meta_t = try core.fromHost(std.mem.sliceAsBytes(&meta_words), .uint32, &.{@intCast(meta_words.len)});
    defer core.release(meta_t);

    // Shared Part B buffers for fz_pair_g2 (`shared_rows`, S_ROWS=2, S_IDIM=256, S_ODIM=32, S_NHW=64).
    const s_xg = try core.fromHost(std.mem.sliceAsBytes(prep_host[0 .. 2 * 256]), .float16, &.{ 2, idim });
    defer core.release(s_xg);
    const s_xu = try core.fromHost(std.mem.sliceAsBytes(prep_host[2 * 256 .. 4 * 256]), .float16, &.{ 2, idim });
    defer core.release(s_xu);
    const s_tg = try core.fromHost(std.mem.sliceAsBytes(sr_tg_host[0 .. it * ot * 64]), .uint16, &.{ 1, @intCast(it), @intCast(ot), 64 });
    defer core.release(s_tg);
    const s_tu = try core.fromHost(std.mem.sliceAsBytes(sr_tu_host[0 .. it * ot * 64]), .uint16, &.{ 1, @intCast(it), @intCast(ot), 64 });
    defer core.release(s_tu);
    const s_slots = try core.fromHost(std.mem.sliceAsBytes(&[_]u32{ 0, 0 }), .uint32, &.{2});
    defer core.release(s_slots);

    const checkFiniteNonZeroF32 = struct {
        fn f(bytes: []const u8) !void {
            const vals = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(bytes)));
            var any_nz = false;
            for (vals) |v| {
                try testing.expect(std.math.isFinite(v));
                if (v != 0.0) any_nz = true;
            }
            try testing.expect(any_nz);
        }
    }.f;

    var pso_batch: PsoBatch = .{};
    defer pso_batch.deinit(testing.allocator);

    const sr_rt_in = [_]catalog.RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
    };
    const rg_rt_in = [_]catalog.RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
    };
    const fz_rt_in = [_]catalog.RuntimeInput{
        .{ .name = "prep", .dtype = .float16 },
        .{ .name = "tg", .dtype = .uint16 },
        .{ .name = "tu", .dtype = .uint16 },
        .{ .name = "slots", .dtype = .uint32 },
        .{ .name = "meta", .dtype = .uint32 },
        .{ .name = "s_xg", .dtype = .float16 },
        .{ .name = "s_xu", .dtype = .float16 },
        .{ .name = "s_tg", .dtype = .uint16 },
        .{ .name = "s_tu", .dtype = .uint16 },
        .{ .name = "s_slots", .dtype = .uint32 },
    };

    // 1. Single-rate `pair_gemv_prepared_grouped_g2` across OTPT={1,2} and m={1,2}.
    const sr_def = try kernel_mod.Def.create("sushi_exl3_pair_gemv_prepared_grouped_g2_pair1", &.{ "prep", "tg", "tu", "slots" }, &.{ "yg", "yu" }, "", "", true, false);
    for ([_]c_int{ 1, 2 }) |otpt| {
        const tiles_x = @divExact(@as(c_int, @intCast(ot)), otpt);
        for ([_]struct { nslots: c_int, prep: *Tensor, slots: *Tensor }{
            .{ .nslots = 1, .prep = prep1, .slots = slots1 },
            .{ .nslots = 3, .prep = prep3, .slots = slots3 },
        }) |mc| {
            const sr_targs = [_]catalog.RuntimeTarg{
                .{ .name = "NHW", .value = .{ .int = 64 } },
                .{ .name = "IDIM", .value = .{ .int = idim } },
                .{ .name = "ODIM", .value = .{ .int = odim } },
                .{ .name = "TOPK", .value = .{ .int = 1 } },
                .{ .name = "NSPLIT", .value = .{ .int = nsplit } },
                .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                .{ .name = "OTPT", .value = .{ .int = otpt } },
                .{ .name = "GROUP", .value = .{ .int = 2 } },
            };
            var cfg: kernel_mod.Config = .{ .grid = .{ tiles_x * 128, mc.nslots, nsplit }, .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
            try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
            for (sr_targs) |ta| try cfg.addTemplate(ta.name, .{ .int = ta.value.int });

            var outs_g13: [2]*Tensor = undefined;
            var outs_g17: [2]*Tensor = undefined;
            {
                const sc = device.withProfile(g13);
                defer sc.end();
                var res: catalog.Resolved = undefined;
                try testing.expect(catalog.resolve("sushi_exl3_pair_gemv_prepared_grouped_g2_pair1", &sr_rt_in, &.{ .float32, .float32 }, &sr_targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr") == null);
                if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                try kernel_mod.launch(sr_def, &.{ mc.prep, sr_tg, sr_tu, mc.slots }, &cfg, &outs_g13);
            }
            defer core.release(outs_g13[0]);
            defer core.release(outs_g13[1]);
            {
                const sc = device.withProfile(g17);
                defer sc.end();
                var res: catalog.Resolved = undefined;
                try testing.expect(catalog.resolve("sushi_exl3_pair_gemv_prepared_grouped_g2_pair1", &sr_rt_in, &.{ .float32, .float32 }, &sr_targs, &res));
                try testing.expect(have.contains(res.fnName()));
                try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr_") != null);
                if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                try kernel_mod.launch(sr_def, &.{ mc.prep, sr_tg, sr_tu, mc.slots }, &cfg, &outs_g17);
            }
            defer core.release(outs_g17[0]);
            defer core.release(outs_g17[1]);

            for (0..2) |oi| {
                const b13 = try core.hostRead(outs_g13[oi]);
                const b17 = try core.hostRead(outs_g17[oi]);
                try checkFiniteNonZeroF32(b13);
                try testing.expectEqualSlices(u8, b13, b17);
            }
        }
    }

    // 2. Mixed-rate standalone `rg_pair_prepared_g2` and fused `fz_pair_g2` across tile_major={false,true}, OTPT={1,2}, m={1,2}.
    for ([_]bool{ false, true }) |tile_major| {
        const tm_s = if (tile_major) "_tm" else "";
        var rg_nbuf: [128]u8 = undefined;
        const rg_name = try std.fmt.bufPrint(&rg_nbuf, "sushi_exl3_rg_pair_prepared_pair1_w16_g2_40x56_64x40{s}", .{tm_s});
        const rg_def = try kernel_mod.Def.create(rg_name, &.{ "prep", "tg", "tu", "slots", "meta" }, &.{ "yg", "yu" }, "", "", true, false);

        var fz_nbuf: [160]u8 = undefined;
        const fz_name = try std.fmt.bufPrint(&fz_nbuf, "sushi_exl3_fz_pair_pair1_w16_spair1_w16_n64_40x56_64x40_g2_shared_rows{s}", .{tm_s});
        const fz_def = try kernel_mod.Def.create(fz_name, &.{ "prep", "tg", "tu", "slots", "meta", "s_xg", "s_xu", "s_tg", "s_tu", "s_slots" }, &.{ "yg", "yu", "s_yg", "s_yu" }, "", "", true, false);

        for ([_]c_int{ 1, 2 }) |otpt| {
            const tiles_x = @divExact(@as(c_int, @intCast(ot)), otpt);
            for ([_]struct { nslots: c_int, prep: *Tensor, slots: *Tensor }{
                .{ .nslots = 1, .prep = prep1, .slots = slots1 },
                .{ .nslots = 3, .prep = prep3, .slots = slots3 },
            }) |mc| {
                // 2a. rg_pair_prepared_g2
                {
                    const rg_targs = [_]catalog.RuntimeTarg{
                        .{ .name = "OTPT", .value = .{ .int = otpt } },
                        .{ .name = "NSPLIT", .value = .{ .int = nsplit } },
                        .{ .name = "TOPK", .value = .{ .int = 1 } },
                        .{ .name = "IDIM", .value = .{ .int = idim } },
                        .{ .name = "ODIM", .value = .{ .int = odim } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "GROUP", .value = .{ .int = 2 } },
                    };
                    var cfg: kernel_mod.Config = .{ .grid = .{ tiles_x * 128, mc.nslots, nsplit * 2 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
                    try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
                    for (rg_targs) |ta| try cfg.addTemplate(ta.name, .{ .int = ta.value.int });

                    var outs_g13: [2]*Tensor = undefined;
                    var outs_g17: [2]*Tensor = undefined;
                    {
                        const sc = device.withProfile(g13);
                        defer sc.end();
                        var res: catalog.Resolved = undefined;
                        try testing.expect(catalog.resolve(rg_name, &rg_rt_in, &.{ .float32, .float32 }, &rg_targs, &res));
                        try testing.expect(have.contains(res.fnName()));
                        try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr") == null);
                        if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                        try kernel_mod.launch(rg_def, &.{ mc.prep, rg_tg, rg_tu, mc.slots, meta_t }, &cfg, &outs_g13);
                    }
                    defer core.release(outs_g13[0]);
                    defer core.release(outs_g13[1]);
                    {
                        const sc = device.withProfile(g17);
                        defer sc.end();
                        var res: catalog.Resolved = undefined;
                        try testing.expect(catalog.resolve(rg_name, &rg_rt_in, &.{ .float32, .float32 }, &rg_targs, &res));
                        try testing.expect(have.contains(res.fnName()));
                        try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr_") != null);
                        if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                        try kernel_mod.launch(rg_def, &.{ mc.prep, rg_tg, rg_tu, mc.slots, meta_t }, &cfg, &outs_g17);
                    }
                    defer core.release(outs_g17[0]);
                    defer core.release(outs_g17[1]);

                    for (0..2) |oi| {
                        const b13 = try core.hostRead(outs_g13[oi]);
                        const b17 = try core.hostRead(outs_g17[oi]);
                        try checkFiniteNonZeroF32(b13);
                        try testing.expectEqualSlices(u8, b13, b17);
                    }
                }

                // 2b. fz_pair_g2
                {
                    const fz_na = tiles_x * mc.nslots * nsplit * 2;
                    const fz_nb: c_int = 4;
                    const fz_targs = [_]catalog.RuntimeTarg{
                        .{ .name = "OTPT", .value = .{ .int = otpt } },
                        .{ .name = "NSPLIT", .value = .{ .int = nsplit } },
                        .{ .name = "TOPK", .value = .{ .int = 1 } },
                        .{ .name = "IDIM", .value = .{ .int = idim } },
                        .{ .name = "ODIM", .value = .{ .int = odim } },
                        .{ .name = "FUNNEL", .value = .{ .int = 1 } },
                        .{ .name = "GROUP", .value = .{ .int = 2 } },
                        .{ .name = "S_IDIM", .value = .{ .int = idim } },
                        .{ .name = "S_ODIM", .value = .{ .int = odim } },
                        .{ .name = "S_NHW", .value = .{ .int = 64 } },
                        .{ .name = "S_ROWS", .value = .{ .int = 2 } },
                        .{ .name = "S_SHARED_ROWS", .value = .{ .int = 2 } },
                        .{ .name = "FZ_AX", .value = .{ .int = tiles_x } },
                        .{ .name = "FZ_AY", .value = .{ .int = mc.nslots } },
                        .{ .name = "FZ_BX", .value = .{ .int = @intCast(ot) } },
                        .{ .name = "FZ_BY", .value = .{ .int = 1 } },
                        .{ .name = "FZ_NA", .value = .{ .int = fz_na } },
                        .{ .name = "FZ_NB", .value = .{ .int = fz_nb } },
                        .{ .name = "FZ_B_FIRST", .value = .{ .int = 0 } },
                    };
                    var cfg: kernel_mod.Config = .{ .grid = .{ (fz_na + fz_nb) * 128, 1, 1 }, .group = .{ 128, 1, 1 } };
                    try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
                    try cfg.addOutput(&.{ mc.nslots * nsplit, odim }, .float32);
                    try cfg.addOutput(&.{ 2, odim }, .float16);
                    try cfg.addOutput(&.{ 2, odim }, .float16);
                    for (fz_targs) |ta| try cfg.addTemplate(ta.name, .{ .int = ta.value.int });

                    var outs_g13: [4]*Tensor = undefined;
                    var outs_g17: [4]*Tensor = undefined;
                    {
                        const sc = device.withProfile(g13);
                        defer sc.end();
                        var res: catalog.Resolved = undefined;
                        try testing.expect(catalog.resolve(fz_name, &fz_rt_in, &.{ .float32, .float32, .float16, .float16 }, &fz_targs, &res));
                        try testing.expect(have.contains(res.fnName()));
                        try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr") == null);
                        if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                        try kernel_mod.launch(fz_def, &.{ mc.prep, rg_tg, rg_tu, mc.slots, meta_t, s_xg, s_xu, s_tg, s_tu, s_slots }, &cfg, &outs_g13);
                    }
                    defer for (outs_g13) |o| core.release(o);
                    {
                        const sc = device.withProfile(g17);
                        defer sc.end();
                        var res: catalog.Resolved = undefined;
                        try testing.expect(catalog.resolve(fz_name, &fz_rt_in, &.{ .float32, .float32, .float16, .float16 }, &fz_targs, &res));
                        try testing.expect(have.contains(res.fnName()));
                        try testing.expect(std.mem.indexOf(u8, res.fnName(), "_g2_lr_") != null);
                        if (mc.nslots == 3) try pso_batch.addResolved(testing.allocator, &res, 640);
                        try kernel_mod.launch(fz_def, &.{ mc.prep, rg_tg, rg_tu, mc.slots, meta_t, s_xg, s_xu, s_tg, s_tu, s_slots }, &cfg, &outs_g17);
                    }
                    defer for (outs_g17) |o| core.release(o);

                    for (0..4) |oi| {
                        const b13 = try core.hostRead(outs_g13[oi]);
                        const b17 = try core.hostRead(outs_g17[oi]);
                        if (oi < 2) try checkFiniteNonZeroF32(b13);
                        try testing.expectEqualSlices(u8, b13, b17);
                    }
                }
            }
        }
    }

    try pso_batch.verify(dev, l);
}
