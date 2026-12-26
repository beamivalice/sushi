//! Pure zero-import kernel dispatch and metallib FC-filter contracts for DSv4.1.
//!
//! Shared between runtime launchers (`dsv41_kernels.zig`) and `sushi.metallib` codegen/resolution
//! (`metallib.zig`) so runtime guards and precompiled metallib filters cannot drift.
//! Deliberately imports ZERO runtime, tensor, or MLX modules (only `std`) so `metallib_resolve.o`
//! and `dsv41_forward.o` stay strictly decoupled.

const std = @import("std");

fn findIntTarg(comptime Targ: type, targs: []const Targ, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name)) {
            return switch (ta.value) {
                .int => |v| v,
                .boolean => |b| @intFromBool(b),
                .dtype => null,
            };
        }
    }
    return null;
}

/// Shared riding hyper-connection mix split contract (`HC`, `ITERS`).
pub const Ride = struct {
    pub const Params = struct {
        hc: usize,
        iters: usize,
    };

    pub fn fits(p: Params) bool {
        return p.hc >= 1 and p.hc <= 5 and p.iters >= 1;
    }

    pub fn fromTargs(comptime Targ: type, targs: []const Targ) ?Params {
        const hc = findIntTarg(Targ, targs, "HC") orelse return null;
        const iters = findIntTarg(Targ, targs, "ITERS") orelse return null;
        if (hc < 0 or iters < 0) return null;
        return .{ .hc = @intCast(hc), .iters = @intCast(iters) };
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(fromTargs(Elem, targs) orelse return false);
    }
};

/// Dispatch and metallib FC-filter contract for `dsv41_dequant_comp_fp4`.
pub const DequantCompFp4 = struct {
    pub const Params = struct {
        d: usize,
        group: usize,
        mode: c_int,
    };

    pub fn groupFits(d: usize, group: usize) bool {
        return (d == 256 or d == 512) and
            (group == 8 or group == 16 or (group >= 32 and group % 32 == 0)) and
            d % group == 0;
    }

    pub fn fits(d: usize, group: usize, mode: c_int) bool {
        return groupFits(d, group) and (mode == 1 or mode == 2);
    }

    pub fn fitsParams(p: Params) bool {
        return fits(p.d, p.group, p.mode);
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        const d = findIntTarg(Elem, targs, "D") orelse return false;
        const g = findIntTarg(Elem, targs, "G") orelse return false;
        const mode = findIntTarg(Elem, targs, "MODE") orelse return false;
        if (d <= 0 or g <= 0) return false;
        return fits(@intCast(d), @intCast(g), mode);
    }

    pub fn fcFilterFn(comptime Targ: type) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fcFilter(targs);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contract for SIMD fused prefill attention
/// (`dsv41_attn_fused`, `dsv41_attn_fused_fp4`, `dsv41_attn_fused_i8`).
pub const AttnFused = struct {
    pub const hb: usize = 16;
    pub const nsg: usize = 8;
    pub const kt: usize = 16;

    pub const Params = struct {
        /// Optional head count (known at runtime launch; omitted in metallib FC targs where `HB` is `ct_int`).
        h: ?usize = null,
        d: usize,
        epi: bool = false,
        rd: usize = 0,
        qat: bool = false,
        gin: usize = 0,
        /// Non-null for packed FP4 / sym_i8 compressed-KV variants (`G`).
        group: ?usize = null,
    };

    pub fn headDimFits(d: usize) bool {
        return d >= 64 and d <= 512 and d % (nsg * 8) == 0;
    }

    pub fn headsFit(h: usize, d: usize) bool {
        return h > 0 and h % hb == 0 and headDimFits(d);
    }

    pub fn groupFits(d: usize, group: usize) bool {
        return group >= 8 and group % 8 == 0 and d % group == 0;
    }

    pub fn fits(p: Params) bool {
        if (p.h) |h| {
            if (!headsFit(h, p.d)) return false;
        } else {
            if (!headDimFits(p.d)) return false;
        }
        if (p.rd > p.d or p.rd % 2 != 0) return false;
        if (p.epi) {
            if (p.gin < 1) return false;
            if (p.qat and p.d % 256 != 0) return false;
        }
        if (p.group) |g| {
            if (!groupFits(p.d, g)) return false;
        }
        return true;
    }

    pub fn fromTargs(comptime Targ: type, targs: []const Targ, comptime packed_group: bool) ?Params {
        const d = findIntTarg(Targ, targs, "D") orelse return null;
        const epi = findIntTarg(Targ, targs, "EPI") orelse return null;
        const qat_on = findIntTarg(Targ, targs, "QAT") orelse 0;
        const rd = findIntTarg(Targ, targs, "RD") orelse return null;
        const gin = findIntTarg(Targ, targs, "GIN") orelse return null;
        if (d <= 0 or rd < 0 or gin < 0) return null;
        const group: ?usize = if (packed_group) blk: {
            const g = findIntTarg(Targ, targs, "G") orelse return null;
            if (g <= 0) return null;
            break :blk @intCast(g);
        } else null;
        return .{
            .d = @intCast(d),
            .epi = epi != 0,
            .rd = @intCast(rd),
            .qat = qat_on != 0,
            .gin = @intCast(gin),
            .group = group,
        };
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(fromTargs(Elem, targs, false) orelse return false);
    }

    pub fn packedFcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(fromTargs(Elem, targs, true) orelse return false);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime packed_group: bool) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fits(fromTargs(Targ, targs, packed_group) orelse return false);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contract for NAX fused prefill attention
/// (`dsv41_attn_nax`, `dsv41_attn_nax_fp4`, `dsv41_attn_nax_kt32`, `dsv41_attn_nax_fp4_kt32`, `dsv41_attn_nax_i8_kt32`).
pub const AttnNax = struct {
    pub const hb: usize = AttnFused.hb;
    pub const nsg: usize = AttnFused.nsg;
    pub const kt: usize = AttnFused.kt;
    pub const kt32: usize = 32;
    pub const Params = AttnFused.Params;

    pub fn headDimFits(d: usize) bool {
        return d == 256 or d == 512;
    }

    pub fn headsFit(h: usize, d: usize) bool {
        return AttnFused.headsFit(h, d) and headDimFits(d);
    }

    /// Whether the epilogue store holds `og` output groups with 32-channel FP8 slices inside each simdgroup.
    pub fn epilogueFits(h: usize, d: usize, og: usize) bool {
        if (og == 0 or !headsFit(h, d)) return false;
        const hd = std.math.mul(usize, h, d) catch return false;
        return hd % og == 0 and (hd / og) % 32 == 0;
    }

    pub fn fits(p: Params) bool {
        if (!AttnFused.fits(p)) return false;
        if (!headDimFits(p.d)) return false;
        if (p.epi and p.gin % 4 != 0) return false;
        return true;
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(AttnFused.fromTargs(Elem, targs, false) orelse return false);
    }

    pub fn packedFcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(AttnFused.fromTargs(Elem, targs, true) orelse return false);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime packed_group: bool) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fits(AttnFused.fromTargs(Targ, targs, packed_group) orelse return false);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contract for 16-head MQA NAX/SMAT decode attention
/// (`dsv41_attn_dec_nax*`, `dsv41_attn_dec_smat*`, `dsv41_attn_dec_nax_i8*`, `dsv41_attn_dec_nax_mq*`).
pub const AttnDecNax = struct {
    pub const hb: usize = 16;
    pub const nsg: usize = 8;
    pub const kt: usize = 16;

    pub const MqParams = struct {
        nsg: usize,
        qb: usize,
    };

    pub const Params = struct {
        h: ?usize = null,
        d: usize,
        rd: usize = 0,
        og: usize = 0,
        group: ?usize = null,
        ride: ?Ride.Params = null,
        mq: ?MqParams = null,
    };

    pub const FilterOpts = struct {
        packed_group: bool = false,
        ride: bool = false,
        mq: bool = false,
    };

    pub fn headDimFits(d: usize) bool {
        return d == 256 or d == 512;
    }

    pub fn headsFit(h: usize, d: usize) bool {
        return h > 0 and h % hb == 0 and headDimFits(d);
    }

    pub fn groupFits(d: usize, group: usize) bool {
        return group >= 8 and group % 8 == 0 and d % group == 0;
    }

    pub fn fits(p: Params) bool {
        if (p.h) |h| {
            if (!headsFit(h, p.d)) return false;
        } else {
            if (!headDimFits(p.d)) return false;
        }
        if (p.rd > p.d or p.rd % 2 != 0) return false;
        if (p.group) |g| {
            if (!groupFits(p.d, g)) return false;
        }
        if (p.ride) |r| {
            if (!Ride.fits(r)) return false;
        }
        if (p.mq) |m| {
            if (m.qb != 2 or p.d != m.nsg * 32) return false;
        }
        return true;
    }

    pub fn fromTargs(comptime Targ: type, targs: []const Targ, comptime opts: FilterOpts) ?Params {
        const d = findIntTarg(Targ, targs, "D") orelse return null;
        const rd = findIntTarg(Targ, targs, "RD") orelse return null;
        const og = findIntTarg(Targ, targs, "OG") orelse return null;
        if (d <= 0 or rd < 0 or og < 0) return null;
        const group: ?usize = if (opts.packed_group) blk: {
            const g = findIntTarg(Targ, targs, "G") orelse return null;
            if (g <= 0) return null;
            break :blk @intCast(g);
        } else null;
        const ride: ?Ride.Params = if (opts.ride)
            (Ride.fromTargs(Targ, targs) orelse return null)
        else
            null;
        const mq: ?MqParams = if (opts.mq) blk: {
            const nsg_v = findIntTarg(Targ, targs, "NSG") orelse return null;
            const qb_v = findIntTarg(Targ, targs, "QB") orelse return null;
            if (nsg_v <= 0 or qb_v <= 0) return null;
            break :blk .{ .nsg = @intCast(nsg_v), .qb = @intCast(qb_v) };
        } else null;
        return .{
            .d = @intCast(d),
            .rd = @intCast(rd),
            .og = @intCast(og),
            .group = group,
            .ride = ride,
            .mq = mq,
        };
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(fromTargs(Elem, targs, .{}) orelse return false);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime opts: FilterOpts) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fits(fromTargs(Targ, targs, opts) orelse return false);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contract for split/SIMD-decode attention
/// (`dsv41_attn_decode*`, `dsv41_attn_split*`, `dsv41_attn_split_nax*`, `dsv41_attn_split_smat*`, `dsv41_attn_split_nax_i8*`).
pub const AttnSplit = struct {
    pub const Kind = enum { simd, nax };

    pub const Params = struct {
        kind: Kind = .simd,
        h: ?usize = null,
        d: usize,
        rd: ?usize = null,
        og: ?usize = null,
        group: ?usize = null,
        ride: ?Ride.Params = null,
    };

    pub const FilterOpts = struct {
        kind: Kind = .simd,
        decode_epi: bool = false,
        packed_group: bool = false,
        ride: bool = false,
    };

    pub fn simdHeadDimFits(d: usize) bool {
        return d >= 32 and d <= 512 and d % 32 == 0;
    }

    pub fn simdPackedGroupFits(d: usize, group: usize) bool {
        if (!simdHeadDimFits(d) or d < 64 or d % 64 != 0 or group < 2 or group % 2 != 0 or d % group != 0) return false;
        const v = d / 32;
        return group % v == 0 or v % group == 0;
    }

    pub fn naxHeadDimFits(d: usize) bool {
        return AttnDecNax.headDimFits(d);
    }

    pub fn naxPackedGroupFits(d: usize, group: usize) bool {
        return AttnDecNax.groupFits(d, group);
    }

    pub fn fits(p: Params) bool {
        switch (p.kind) {
            .simd => {
                if (!simdHeadDimFits(p.d)) return false;
                if (p.group) |g| {
                    if (!simdPackedGroupFits(p.d, g)) return false;
                }
            },
            .nax => {
                if (p.h) |h| {
                    if (!AttnDecNax.headsFit(h, p.d)) return false;
                } else {
                    if (!naxHeadDimFits(p.d)) return false;
                }
                if (p.group) |g| {
                    if (!naxPackedGroupFits(p.d, g)) return false;
                }
            },
        }
        if (p.rd) |rd| {
            if (rd > p.d or rd % 2 != 0) return false;
        }
        if (p.ride) |r| {
            if (!Ride.fits(r)) return false;
        }
        return true;
    }

    pub fn fromTargs(comptime Targ: type, targs: []const Targ, comptime opts: FilterOpts) ?Params {
        const d = findIntTarg(Targ, targs, "D") orelse return null;
        if (d <= 0) return null;
        const rd: ?usize = if (opts.decode_epi) blk: {
            const v = findIntTarg(Targ, targs, "RD") orelse return null;
            if (v < 0) return null;
            break :blk @intCast(v);
        } else null;
        const og: ?usize = if (opts.decode_epi) blk: {
            const v = findIntTarg(Targ, targs, "OG") orelse return null;
            if (v < 0) return null;
            break :blk @intCast(v);
        } else null;
        const group: ?usize = if (opts.packed_group) blk: {
            const g = findIntTarg(Targ, targs, "G") orelse return null;
            if (g <= 0) return null;
            break :blk @intCast(g);
        } else null;
        const ride: ?Ride.Params = if (opts.ride)
            (Ride.fromTargs(Targ, targs) orelse return null)
        else
            null;
        return .{
            .kind = opts.kind,
            .d = @intCast(d),
            .rd = rd,
            .og = og,
            .group = group,
            .ride = ride,
        };
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fits(fromTargs(Elem, targs, .{}) orelse return false);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime opts: FilterOpts) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fits(fromTargs(Targ, targs, opts) orelse return false);
            }
        }.filter;
    }
};
