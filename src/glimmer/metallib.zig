//! Precompiled `sushi.metallib` kernel catalog for Muse-Glimmer-1.5.
//! Same descriptors drive offline metallib generation and runtime resolution (zero runtime MSL).
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const msl = @import("glimmer_msl.zig");
const vision_msl = @import("glimmer_vision_msl.zig");
const dflash2_msl = @import("glimmer_dflash2_msl.zig");

const all_specs = msl.specs ++ vision_msl.metallib_specs_array ++ dflash2_msl.metallib_specs_array;
pub const specs: []const custom.KernelSpec = &all_specs;

test "glimmer metallib catalog resolves all 25 precompiled kernel specs (32 functions)" {
    try std.testing.expectEqual(@as(usize, 25), specs.len);
    const Checker = struct {
        alloc: std.mem.Allocator,
        seen: *std.StringHashMapUnmanaged(void),
        count: usize = 0,

        fn check(
            self: *@This(),
            ks: *const custom.KernelSpec,
            vals: []const custom.CtVal,
            in_dtypes: []const custom.Dtype,
            out_dtypes: []const custom.Dtype,
            fname: []const u8,
        ) !void {
            var ins: [custom.max_inputs]custom.RuntimeInput = undefined;
            for (ks.inputs, in_dtypes, 0..) |slot, dt, i| {
                ins[i] = .{ .name = slot.name, .dtype = dt, .scalar = slot.scalar };
            }
            var outs: [custom.max_outputs]custom.Dtype = undefined;
            for (ks.outputs, out_dtypes, 0..) |_, dt, i| {
                outs[i] = dt;
            }
            var targs: [32]custom.RuntimeTarg = undefined;
            var n_targs: usize = 0;
            var vi: usize = 0;
            for (ks.params) |p| {
                switch (p.kind) {
                    .ct_int, .ct_bool, .ct_dtype => {
                        targs[n_targs] = .{ .name = p.name, .value = vals[vi] };
                        n_targs += 1;
                        vi += 1;
                    },
                    .io_dtype => vi += 1,
                    .fc_int => {
                        const v: i32 = if (p.ints.len > 0)
                            p.ints[0]
                        else if (p.default_int) |d|
                            d
                        else if (std.mem.eql(u8, p.name, "HALF"))
                            0
                        else if (std.mem.eql(u8, p.name, "KSIZE"))
                            2
                        else if (std.mem.eql(u8, p.name, "GSIZE") or std.mem.eql(u8, p.name, "K") or std.mem.eql(u8, p.name, "N_CHUNKS"))
                            16
                        else if (std.mem.eql(u8, p.name, "D"))
                            128
                        else if (std.mem.eql(u8, p.name, "N_HEADS") or std.mem.eql(u8, p.name, "N_Q"))
                            32
                        else if (std.mem.eql(u8, p.name, "N_KV"))
                            8
                        else if (std.mem.eql(u8, p.name, "RING_CAP"))
                            2064
                        else if (std.mem.eql(u8, p.name, "WINDOW"))
                            2048
                        else if (std.mem.eql(u8, p.name, "M_POS"))
                            15
                        else if (std.mem.eql(u8, p.name, "RANK"))
                            256
                        else
                            1;
                        targs[n_targs] = .{ .name = p.name, .value = .{ .int = v } };
                        n_targs += 1;
                    },
                    .fc_bool => {
                        targs[n_targs] = .{ .name = p.name, .value = .{ .boolean = true } };
                        n_targs += 1;
                    },
                    else => {},
                }
            }
            var resolved: custom.Resolved = .{};
            try std.testing.expect(custom.resolveSpecs(
                specs,
                ks.name,
                ins[0..ks.inputs.len],
                outs[0..ks.outputs.len],
                targs[0..n_targs],
                &resolved,
            ));
            try std.testing.expectEqualStrings(fname, resolved.fnName());
            try std.testing.expect(!self.seen.contains(fname));
            const key = try self.alloc.dupe(u8, fname);
            errdefer self.alloc.free(key);
            try self.seen.putNoClobber(self.alloc, key, {});
            self.count += 1;
        }
    };
    const alloc = std.testing.allocator;
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| alloc.free(k.*);
        seen.deinit(alloc);
    }
    var total_fns: usize = 0;
    for (specs) |*ks| {
        var checker: Checker = .{ .alloc = alloc, .seen = &seen };
        try custom.visitSpec(ks, &checker, Checker.check);
        try std.testing.expect(checker.count > 0);
        total_fns += checker.count;
    }
    try std.testing.expectEqual(@as(usize, 32), total_fns);
}
