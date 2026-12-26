//! Pure zero-import kernel dispatch and metallib FC-filter contracts for Hy4Flash.
//!
//! Shared between runtime launchers (`hy4_chain.zig`, `hy4_absorb.zig`, `hy4_hc.zig`) and
//! `sushi.metallib` codegen/resolution (`metallib.zig`) so runtime guards and precompiled
//! metallib filters cannot drift.
//! Deliberately imports ZERO runtime, tensor, or MLX modules (only `std`) so `metallib_resolve.o`
//! and `hy4flash_forward.o` stay strictly decoupled.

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

/// Dispatch and metallib FC-filter contracts for `hy4_chain.zig` kernels
/// (`sushi_hy4_steel_*`, `sushi_hy4_swiglu_finish_prepare_i8`, `sushi_hy4_gated*`).
pub const Chain = struct {
    pub const SteelPlan = struct {
        parts: i32,
        pk: i32,
    };

    pub const Params = struct {
        h: i32,
        n: i32,
        lat: i32,
        rope: i32,
    };

    pub const FcKind = enum {
        steel_direct_scores,
        steel_direct_values,
        steel_scores,
        steel_values,
        steel_scores_groups,
        steel_values_groups,
        swiglu_finish_prepare_i8,
        gated,
        gated_prepared_into,
    };

    pub fn ceilDiv(a: i32, b: i32) i32 {
        return @divTrunc(a + b - 1, b);
    }

    /// MLX's split-k steel matmul plan for `[m, k] x [k, n]` (`steel_matmul` in `matmul.cpp`).
    pub fn steelPlan(m: i32, n: i32, k: i32) ?SteelPlan {
        if (m < 32 or @rem(m, 32) != 0 or n < 32 or @rem(n, 8) != 0 or k <= 0 or @rem(k, 16) != 0) return null;
        const tm16 = ceilDiv(m, 16);
        const tn16 = ceilDiv(n, 16);
        const tk = @divTrunc(k, 16);
        if (tm16 * tn16 > 1024) return null;
        if (!(tk >= 8 and k >= @max(m, n))) return .{ .parts = 1, .pk = k };
        const per = @divTrunc(tk, ceilDiv(m, 32) * ceilDiv(n, 32));
        var parts: i32 = 2;
        while (parts < per and parts < 32) parts *= 2;
        if (@rem(tk, parts) != 0) return null;
        return .{ .parts = parts, .pk = @divTrunc(tk, parts) * 16 };
    }

    /// Whether `steelDirectScores` / `steelDirectValues` serve `(h, n, lat, rope)`.
    pub fn fits(p: Params) bool {
        if (p.h != 32 and p.h != 64) return false;
        if (p.rope <= 0 or p.rope > 64 or @rem(p.rope, 8) != 0) return false;
        if (p.lat <= 0 or @rem(p.lat, 64) != 0) return false;
        if (p.n < 32 or @rem(p.n, 16) != 0) return false;
        const rp = steelPlan(p.h, p.n, p.rope) orelse return false;
        if (rp.parts != 1) return false;
        return steelPlan(p.h, p.n, p.lat) != null and steelPlan(p.h, p.lat, p.n) != null;
    }

    /// Whether `steelScores` / `steelScoresGroups` serve `(h, n, lat, rope)`.
    pub fn steelScoresFits(h: i32, n: i32, lat: i32, rope: i32) bool {
        if (h != 32 and h != 64) return false;
        if (rope <= 0 or rope > 128 or @rem(rope, 8) != 0 or lat <= 0 or @rem(lat, 16) != 0) return false;
        const rp = steelPlan(h, n, rope) orelse return false;
        if (rp.parts != 1) return false;
        return steelPlan(h, n, lat) != null and @rem(n, 8) == 0;
    }

    /// Whether `steelValues` / `steelValuesGroups` serve `(h, n, lat)`.
    pub fn steelValuesFits(h: i32, n: i32, lat: i32) bool {
        if ((h != 32 and h != 64) or lat <= 0 or @rem(lat, 8) != 0) return false;
        return steelPlan(h, lat, n) != null and @rem(n, 16) == 0;
    }

    pub fn swigluFinishPrepareI8DimFits(dim: i32) bool {
        return dim > 0 and @rem(dim, 128) == 0;
    }

    pub fn gatedPreparedIntoFits(v: i32, hv: i32) bool {
        return v > 0 and hv > 0 and @rem(hv, 128) == 0 and @rem(hv, v) == 0;
    }

    pub fn gatedVFits(v: i32) bool {
        return v > 0;
    }

    fn steelHeadOk(h: i32) bool {
        return h == 32 or h == 64;
    }

    fn steelPartitionOk(parts: i32, pk: i32) bool {
        return parts >= 1 and parts <= 32 and pk >= 16 and @rem(pk, 16) == 0;
    }

    pub fn fcFilterFor(comptime Targ: type, comptime kind: FcKind, targs: []const Targ) bool {
        switch (kind) {
            .steel_direct_scores => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const n = findIntTarg(Targ, targs, "N") orelse return false;
                const r = findIntTarg(Targ, targs, "R") orelse return false;
                const mode = findIntTarg(Targ, targs, "MODE") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pk = findIntTarg(Targ, targs, "PK") orelse return false;
                return steelHeadOk(h) and n >= 32 and @rem(n, 16) == 0 and
                    r > 0 and r <= 64 and @rem(r, 8) == 0 and
                    mode >= 0 and mode <= 2 and steelPartitionOk(npart, pk);
            },
            .steel_direct_values => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const w = findIntTarg(Targ, targs, "W") orelse return false;
                const mode = findIntTarg(Targ, targs, "MODE") orelse return false;
                const ksg = findIntTarg(Targ, targs, "KSG") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pk = findIntTarg(Targ, targs, "PK") orelse return false;
                return steelHeadOk(h) and w > 0 and @rem(w, 64) == 0 and
                    mode >= 0 and mode <= 2 and (ksg == 0 or ksg == 1) and steelPartitionOk(npart, pk);
            },
            .steel_scores => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const r = findIntTarg(Targ, targs, "R") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pk = findIntTarg(Targ, targs, "PK") orelse return false;
                const qa = findIntTarg(Targ, targs, "QA") orelse return false;
                const pa = findIntTarg(Targ, targs, "PA") orelse return false;
                const ca = findIntTarg(Targ, targs, "CA") orelse return false;
                const ea = findIntTarg(Targ, targs, "EA") orelse return false;
                return steelHeadOk(h) and r > 0 and r <= 128 and @rem(r, 8) == 0 and
                    steelPartitionOk(npart, pk) and
                    (qa == 0 or qa == 1) and (pa == 0 or pa == 1) and (ca == 0 or ca == 1) and (ea == 0 or ea == 1);
            },
            .steel_values => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const w = findIntTarg(Targ, targs, "W") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pa = findIntTarg(Targ, targs, "PA") orelse return false;
                const ca = findIntTarg(Targ, targs, "CA") orelse return false;
                return steelHeadOk(h) and w >= 32 and @rem(w, 8) == 0 and
                    npart >= 1 and npart <= 32 and (pa == 0 or pa == 1) and (ca == 0 or ca == 1);
            },
            .steel_scores_groups => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const n = findIntTarg(Targ, targs, "N") orelse return false;
                const r = findIntTarg(Targ, targs, "R") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pk = findIntTarg(Targ, targs, "PK") orelse return false;
                return steelHeadOk(h) and n >= 32 and @rem(n, 8) == 0 and
                    r > 0 and r <= 128 and @rem(r, 8) == 0 and steelPartitionOk(npart, pk);
            },
            .steel_values_groups => {
                const h = findIntTarg(Targ, targs, "H") orelse return false;
                const w = findIntTarg(Targ, targs, "W") orelse return false;
                const n = findIntTarg(Targ, targs, "N") orelse return false;
                const npart = findIntTarg(Targ, targs, "NPART") orelse return false;
                const pk = findIntTarg(Targ, targs, "PK") orelse return false;
                return steelHeadOk(h) and w >= 32 and @rem(w, 8) == 0 and
                    n >= 16 and @rem(n, 16) == 0 and steelPartitionOk(npart, pk);
            },
            .swiglu_finish_prepare_i8 => {
                const dim = findIntTarg(Targ, targs, "DIM") orelse return false;
                return swigluFinishPrepareI8DimFits(dim);
            },
            .gated => {
                const v = findIntTarg(Targ, targs, "V") orelse return false;
                return gatedVFits(v);
            },
            .gated_prepared_into => {
                const v = findIntTarg(Targ, targs, "V") orelse return false;
                const hv = findIntTarg(Targ, targs, "HV") orelse return false;
                return gatedPreparedIntoFits(v, hv);
            },
        }
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fcFilterFor(Elem, .steel_direct_scores, targs);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime kind: FcKind) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fcFilterFor(Targ, kind, targs);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contracts for `hy4_absorb.zig` kernels
/// (`sushi_hy4_absorb_{q,v,v_gated}`, `sushi_hy4_absorb_*_{sg,nax}*`).
pub const Absorb = struct {
    pub const max_rows: i32 = 8;

    pub const Mode = enum { gemv, wide_sg, nax };

    pub const Params = struct {
        heads: ?i32 = null,
        nope: i32,
        v: ?i32 = null,
        latent: i32,
        rows: ?i32 = null,
        max_rows_cap: i32 = max_rows,
        mode: Mode = .gemv,
        prepared_into: bool = false,
    };

    pub const FcKind = enum {
        gemv_q,
        gemv_v,
        sg_q,
        sg_v,
        sg_gated,
        sg_prepared,
        nax_q,
        nax_v,
        nax_gated,
        nax_prepared,
    };

    /// The simdgroups a `gemv_t` threadgroup spans for `out` outputs (MLX's `bn`).
    pub fn gemvTSimdgroups(out: i32) i32 {
        return if (out >= 2048) 16 else if (out >= 512) 4 else 2;
    }

    pub fn gemvDimsFit(nope: i32, v: i32, latent: i32) bool {
        return nope > 0 and nope < 8192 and @rem(nope, 32) == 0 and
            latent > 64 and @rem(latent, 128) == 0 and @rem(latent, gemvTSimdgroups(latent) * 16) == 0 and
            v > 0 and v < 4096 and @rem(v, 16) == 0 and latent < 16 * v;
    }

    pub fn wideSgDimsFit(heads: ?i32, nope: i32, v: ?i32, latent: i32) bool {
        if (heads) |h| {
            if (h <= 0) return false;
        }
        if (nope <= 0 or @rem(nope, 16) != 0) return false;
        if (latent <= 0 or @rem(latent, 64) != 0) return false;
        if (v) |vd| {
            if (vd <= 0 or @rem(vd, 64) != 0) return false;
        }
        return true;
    }

    pub fn naxDimsFit(nope: i32, v: ?i32, latent: i32) bool {
        if (nope <= 0 or @rem(nope, 32) != 0) return false;
        if (latent <= 0 or @rem(latent, 128) != 0) return false;
        if (v) |vd| {
            if (vd <= 0 or @rem(vd, 128) != 0) return false;
        }
        return true;
    }

    pub fn fits(p: Params) bool {
        switch (p.mode) {
            .gemv => {
                if (p.rows) |r| {
                    if (r < 1 or r > p.max_rows_cap) return false;
                }
                if (p.heads) |h| {
                    if (h <= 0) return false;
                }
                const vd = p.v orelse return false;
                return gemvDimsFit(p.nope, vd, p.latent);
            },
            .wide_sg => {
                if (p.rows) |r| {
                    if (r <= max_rows) return false;
                }
                if (!wideSgDimsFit(p.heads, p.nope, p.v, p.latent)) return false;
                if (p.prepared_into) {
                    const vd = p.v orelse return false;
                    if (@rem(vd, 128) != 0) return false;
                }
                return true;
            },
            .nax => {
                if (p.heads) |h| {
                    if (h <= 0) return false;
                }
                if (!naxDimsFit(p.nope, p.v, p.latent)) return false;
                if (p.prepared_into) {
                    const vd = p.v orelse return false;
                    if (@rem(vd, 128) != 0) return false;
                }
                return true;
            },
        }
    }

    pub fn fcFilterFor(comptime Targ: type, comptime kind: FcKind, targs: []const Targ) bool {
        const kvb_rows = findIntTarg(Targ, targs, "ROWS") orelse return false;
        const nope = findIntTarg(Targ, targs, "NOPE") orelse return false;
        const lat = findIntTarg(Targ, targs, "LAT") orelse return false;
        switch (kind) {
            .gemv_q => {
                const heads = findIntTarg(Targ, targs, "HEADS") orelse return false;
                const nsg = findIntTarg(Targ, targs, "NSG") orelse return false;
                const r = findIntTarg(Targ, targs, "R") orelse return false;
                const rt = findIntTarg(Targ, targs, "RT") orelse return false;
                if (kvb_rows <= nope or r < 1 or rt < 1 or rt > max_rows) return false;
                if (nsg != gemvTSimdgroups(lat)) return false;
                return fits(.{ .heads = heads, .nope = nope, .v = kvb_rows - nope, .latent = lat, .mode = .gemv });
            },
            .gemv_v => {
                const heads = findIntTarg(Targ, targs, "HEADS") orelse return false;
                const vdim = findIntTarg(Targ, targs, "VDIM") orelse return false;
                const r = findIntTarg(Targ, targs, "R") orelse return false;
                const rt = findIntTarg(Targ, targs, "RT") orelse return false;
                if (kvb_rows != nope + vdim or r < 1 or rt < 1 or rt > max_rows) return false;
                return fits(.{ .heads = heads, .nope = nope, .v = vdim, .latent = lat, .mode = .gemv });
            },
            .sg_q => {
                if (kvb_rows <= nope) return false;
                return fits(.{ .nope = nope, .v = null, .latent = lat, .mode = .wide_sg });
            },
            .nax_q => {
                if (kvb_rows <= nope) return false;
                return fits(.{ .nope = nope, .v = null, .latent = lat, .mode = .nax });
            },
            .sg_v => {
                const vdim = findIntTarg(Targ, targs, "VDIM") orelse return false;
                if (kvb_rows != nope + vdim) return false;
                return fits(.{ .nope = nope, .v = vdim, .latent = lat, .mode = .wide_sg });
            },
            .nax_v => {
                const vdim = findIntTarg(Targ, targs, "VDIM") orelse return false;
                if (kvb_rows != nope + vdim) return false;
                return fits(.{ .nope = nope, .v = vdim, .latent = lat, .mode = .nax });
            },
            .sg_gated, .sg_prepared => {
                const heads = findIntTarg(Targ, targs, "HEADS") orelse return false;
                const vdim = findIntTarg(Targ, targs, "VDIM") orelse return false;
                if (kvb_rows != nope + vdim) return false;
                return fits(.{ .heads = heads, .nope = nope, .v = vdim, .latent = lat, .mode = .wide_sg, .prepared_into = kind == .sg_prepared });
            },
            .nax_gated, .nax_prepared => {
                const heads = findIntTarg(Targ, targs, "HEADS") orelse return false;
                const vdim = findIntTarg(Targ, targs, "VDIM") orelse return false;
                if (kvb_rows != nope + vdim) return false;
                return fits(.{ .heads = heads, .nope = nope, .v = vdim, .latent = lat, .mode = .nax, .prepared_into = kind == .nax_prepared });
            },
        }
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fcFilterFor(Elem, .gemv_q, targs);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime kind: FcKind) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fcFilterFor(Targ, kind, targs);
            }
        }.filter;
    }
};

/// Dispatch and metallib FC-filter contracts for `hy4_hc.zig` kernels
/// (all 14 `sushi_hy4_hc_*` narrow/wide forms + `hc_ident_mix_expand`).
pub const HcMixNorm = struct {
    pub const max_fused_d: i32 = 3072;

    pub const Form = enum {
        plain,
        expand,
        back,
        back_inner,
        expand_norm,
        expand_parts,
        expand_rows,
    };

    pub const Params = struct {
        tg: i32,
        hc: i32 = 4,
        mixn: i32 = 8,
        d: i32,
        form: Form = .plain,
        osplit: ?i32 = null,
        ctr: ?i32 = null,
    };

    pub const IdentityMixParams = struct {
        tg: i32,
        r: i32,
        m: i32,
        hc: i32,
    };

    pub fn formDimsFit(form: Form, d: i32, osplit: ?i32) bool {
        if (d < 1) return false;
        return switch (form) {
            .plain, .expand => true,
            .back, .expand_norm => d <= max_fused_d,
            .back_inner, .expand_rows => d <= max_fused_d and @rem(d, 128) == 0,
            .expand_parts => d <= max_fused_d and @rem(d, 128) == 0 and (osplit orelse 0) >= 1,
        };
    }

    pub fn fits(p: Params) bool {
        if (p.tg < 32 or p.tg > 1024 or @rem(p.tg, 32) != 0) return false;
        if (p.hc != 4 or p.mixn != 2 * p.hc) return false;
        if (p.ctr) |c| {
            if (c <= 0) return false;
        }
        return formDimsFit(p.form, p.d, p.osplit);
    }

    pub fn identityMixFits(p: IdentityMixParams) bool {
        return p.tg >= 32 and p.tg <= 1024 and @rem(p.tg, 32) == 0 and
            p.r >= 1 and p.r <= 4 and p.m >= 1 and p.m <= 12 and
            p.hc >= 1 and p.hc <= 8 and p.r * p.m <= p.tg;
    }

    pub fn fcFilterFor(comptime Targ: type, comptime form: Form, comptime wide: bool, targs: []const Targ) bool {
        const tg = findIntTarg(Targ, targs, "TG") orelse return false;
        const hc = findIntTarg(Targ, targs, "HC") orelse return false;
        const mixn = findIntTarg(Targ, targs, "MIXN") orelse return false;
        const d = findIntTarg(Targ, targs, "D") orelse return false;
        const osplit: ?i32 = if (form == .expand_parts) (findIntTarg(Targ, targs, "OSPLIT") orelse return false) else null;
        const ctr: ?i32 = if (wide) (findIntTarg(Targ, targs, "CTR") orelse return false) else null;
        return fits(.{
            .tg = tg,
            .hc = hc,
            .mixn = mixn,
            .d = d,
            .form = form,
            .osplit = osplit,
            .ctr = ctr,
        });
    }

    pub fn fcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        return fcFilterFor(Elem, .plain, false, targs);
    }

    pub fn fcFilterFn(comptime Targ: type, comptime form: Form, comptime wide: bool) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return fcFilterFor(Targ, form, wide, targs);
            }
        }.filter;
    }

    pub fn identityMixFcFilter(targs: anytype) bool {
        const Elem = std.meta.Elem(@TypeOf(targs));
        const tg = findIntTarg(Elem, targs, "TG") orelse return false;
        const r = findIntTarg(Elem, targs, "R") orelse return false;
        const m = findIntTarg(Elem, targs, "M") orelse return false;
        const hc = findIntTarg(Elem, targs, "HC") orelse return false;
        return identityMixFits(.{ .tg = tg, .r = r, .m = m, .hc = hc });
    }

    pub fn identityMixFcFilterFn(comptime Targ: type) *const fn ([]const Targ) bool {
        return &struct {
            fn filter(targs: []const Targ) bool {
                return identityMixFcFilter(targs);
            }
        }.filter;
    }
};
