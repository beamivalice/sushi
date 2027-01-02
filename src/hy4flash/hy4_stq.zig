//! Hy4.1-Flash's STQ trunk linears and routed MoE banks (docs/pack-format.md#hy4-stq):
//! thin arch wrapper over shared 2.0 `sushi_trellis.stq_bank` keeping Hy4-specific config error names,
//! joined-row width (`hy4_forward.joinedRowsMax`), pre-SiLU routed clamp, and pair-major tensor names.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const trellis = @import("sushi_trellis");
const stq_bank = trellis.stq_bank;
const trunk_stq = @import("../trunk_stq.zig");
const Arr = api.Arr;

pub const Quant = stq_bank.Quant;
pub const Bank = stq_bank.Bank;
pub const Lin = stq_bank.Lin;
pub const EmbedGather = stq_bank.EmbedGather;
pub const decoded_max_weights = stq_bank.decoded_max_weights;

pub const bankInt8Serves = stq_bank.bankInt8Serves;
pub fn makeIdentityBf16(gpa: std.mem.Allocator, s: api.Stream, in: usize) !Arr {
    const scope = api.enter(s);
    defer scope.end();
    const eye = try gpa.alloc(f32, in * in);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..in) |i| eye[i * in + i] = 1;
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const x = try o.own(try api.newData(eye.ptr, &.{ @intCast(in), @intCast(in) }, .float32));
    const out = try o.result(try o.cast(x, .bfloat16));
    errdefer api.free(out);
    try api.eval(out);
    return out;
}
pub const decodeDenseWithEye = stq_bank.decodeDenseWithEye;
pub const decodeDense = stq_bank.decodeDense;

/// `applyFinished` launches made since the process began.
pub var finished_launches: u64 = 0;

fn mapQuantErr(e: anyerror) anyerror {
    return switch (e) {
        error.NonStqCodebook => {
            std.log.err("hy_v4_flash: a quant block names a non-STQ codebook", .{});
            return error.UnsupportedHy4Config;
        },
        error.NonStqConfigObject => error.UnsupportedHy4Config,
        else => e,
    };
}

/// The blocks at `config.json`'s top level. A block naming a codebook without a table (EXL3's) is refused by name.
pub fn parseQuant(root: std.json.ObjectMap) !Quant {
    return stq_bank.parseQuant(root) catch |e| return mapQuantErr(e);
}

/// `parseQuant` over a config.json's text.
pub fn parseQuantText(gpa: std.mem.Allocator, text: []const u8) !Quant {
    return stq_bank.parseQuantText(gpa, text) catch |e| return mapQuantErr(e);
}

/// `parseQuant` over the `config.json` in `dir`.
pub fn readQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Quant {
    return stq_bank.readQuant(io, gpa, dir) catch |e| return mapQuantErr(e);
}

fn joinedRowsMax() c_int {
    return @import("hy4_forward.zig").joinedRowsMax();
}

/// Whether a wide chunk's rows through the bank can take `applyInner`.
pub fn wideInnerApplies(x: Arr, b: Bank) bool {
    return stq_bank.wideInnerApplies(x, b, joinedRowsMax());
}

pub fn applyPreparedInner(o: *Ops, prepared: Arr, b: Bank) !Arr {
    return o.own(try stq_bank.applyPreparedInner(o.s, prepared, b));
}

pub fn applyInner(o: *Ops, x: Arr, b: Bank) !Arr {
    return o.own(try stq_bank.applyInner(o.s, x, b));
}

pub fn applyPreparedStored(o: *Ops, prepared: Arr, b: Bank) !Arr {
    return o.own(try stq_bank.applyPreparedStored(o.s, prepared, b));
}

pub fn applyPreparedInnerI8(o: *Ops, prepared: trellis.kernels.PreparedI8, b: Bank) !Arr {
    return o.own(try stq_bank.applyPreparedInnerI8(o.s, prepared, b));
}

pub fn applyInnerI8(o: *Ops, x: Arr, b: Bank) !Arr {
    return o.own(try stq_bank.applyInnerI8(o.s, x, b));
}

pub fn applyPreparedStoredI8(o: *Ops, prepared: trellis.kernels.PreparedI8, b: Bank) !Arr {
    return o.own(try stq_bank.applyPreparedStoredI8(o.s, prepared, b));
}

/// `x · Wᵀ` through the bank as f32.
pub fn apply(o: *Ops, x: Arr, b: Bank) !Arr {
    return applyWith(o, x, b, false);
}

/// `apply` with explicit `lm_head_nax` opt-in for `9..16`-row non-bit-exact `lm_head` paths; `17..32`-row joined
/// projections route through precompiled `projectRowsI8` (`Mode.i8_row32`).
pub fn applyWith(o: *Ops, x: Arr, b: Bank, lm_head_nax: bool) !Arr {
    return o.own(try stq_bank.apply(o.s, x, b, .{
        .joined_rows_max = joinedRowsMax(),
        .lm_head_nax = lm_head_nax,
        .i8_row32 = true,
        .row32_f32_out = false,
        .wide_decoded_skip_i8 = true,
    }));
}

/// `apply` before its widening: the kernel's BF16 rows.
pub fn applyStored(o: *Ops, x: Arr, b: Bank) !Arr {
    return o.own(try stq_bank.applyStored(o.s, x, b, .{
        .joined_rows_max = joinedRowsMax(),
        .i8_row32 = true,
        .wide_decoded_skip_i8 = true,
    }));
}

/// `RMSNorm_w(apply(x, b))` with the bank's finish and the norm in one dispatch, `x` [T, in]; null where unavailable.
pub fn applyNormed(o: *Ops, x: Arr, b: Bank, w: Arr, eps: f32) !?Arr {
    return if (try stq_bank.applyNormed(o.s, x, b, w, eps)) |y| try o.own(y) else null;
}

/// `apply(x, b)` of `x` [T, in] f32 left as its launch's k-split partials (`o` owns them).
pub fn applyParts(o: *Ops, x: Arr, b: Bank) !?trunk_stq.Parts {
    var p = (try stq_bank.applyParts(o.s, x, b)) orelse return null;
    p.part = try o.own(p.part);
    return p;
}

/// `apply(x, b)` of `x` [T, in] f32 in one launch that finishes its own partials on a stream with a counter page.
pub fn applyFinished(o: *Ops, x: Arr, b: Bank) !?Arr {
    const y = (try stq_bank.applyFinished(o.s, x, b)) orelse return null;
    finished_launches += 1;
    return try o.own(y);
}

/// `silu(apply(x, gate)) · apply(x, up)` of `x` [T, in] f32 in one launch; null where unavailable.
pub fn applySwiglu(o: *Ops, x: Arr, gate: Bank, up: Bank) !?Arr {
    const y = (try stq_bank.applySwiglu(o.s, x, gate, up)) orelse return null;
    return try o.own(y);
}

/// `<base>` as a trellis bank when the pack stores `<base>.trellis` (its views go to `owned`), else null.
pub fn load(w: *const model_weights.Weights, base: []const u8, dec: ?trellis.format.Decode, owned: *std.ArrayList(Arr), gpa: std.mem.Allocator, s: api.Stream) !?Bank {
    const t = (try trunk_stq.load(w, base, dec, owned, gpa, s)) orelse return null;
    return .{ .w = t.w, .suh = t.s, .svh = t.b, .dec = dec.? };
}

/// `<base>` sliced along `axis` to `[lo..hi)` (128-element Hadamard grain bounds) for TP sharding.
pub fn loadSliced(
    w: *const model_weights.Weights,
    base: []const u8,
    dec: ?trellis.format.Decode,
    axis: trunk_stq.SliceAxis,
    lo: usize,
    hi: usize,
    owned: *std.ArrayList(Arr),
    gpa: std.mem.Allocator,
    s: api.Stream,
) !?Bank {
    const t = (try trunk_stq.loadSliced(w, base, dec, axis, lo, hi, owned, gpa, s)) orelse return null;
    return .{ .w = t.w, .suh = t.s, .svh = t.b, .dec = dec.? };
}

/// The routed experts of MoE layer `l` as the pack stores them (`model.layers.{l}.mlp.switch_mlp.{gate,up,down}_proj.gN`,
/// the trellis `trellis_pm`, pair-major), rate groups in order (up to 4-group PAIR1), as one tile-major ragged bank, or
/// null for a layer without them (a BF16 pack).
pub fn loadExperts(w: *model_weights.Weights, l: usize, s: api.Stream, gpa: std.mem.Allocator) !?trellis.Ragged {
    return loadExpertsRange(w, l, s, gpa, null);
}

/// Validates that loaded routed expert groups provide the exact expected expert count.
pub fn validateExpertCount(l: usize, rb_experts: u32, expected_experts: u32) !void {
    if (rb_experts != expected_experts) {
        std.log.err("hy_v4_flash: layer {d}'s expert groups carry {d} experts, expected {d}", .{ l, rb_experts, expected_experts });
        return error.Hy4ExpertLayout;
    }
}

/// Scans `g0..g{max_groups-1}` in order, skipping absent groups so sparse rate groups (e.g. `g0` + `g2`) are kept.
pub fn collectExpertGroups(
    w: *const model_weights.Weights,
    l: usize,
    banks: *[trellis.group_layout.max_groups]trellis.Bank,
    group_ids: *[trellis.group_layout.max_groups]usize,
) !usize {
    var n: usize = 0;
    for (0..trellis.group_layout.max_groups) |g| {
        var projs: [3]trellis.Proj = undefined;
        var found: usize = 0;
        for ([_][]const u8{ "gate", "up", "down" }, &projs) |proj, *p| {
            var parts: [3]Arr = undefined;
            for ([_][]const u8{ "trellis_pm", "suh", "svh" }, &parts) |leaf, *d| {
                var buf: [128]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ l, proj, g, leaf });
                if (w.get(name)) |a| {
                    d.* = a;
                    found += 1;
                }
            }
            p.* = .{ .trellis = parts[0], .suh = parts[1], .svh = parts[2] };
        }
        if (found == 0) continue;
        if (found != 9) {
            std.log.err("hy_v4_flash: layer {d}'s expert group g{d} lacks a bank or a scale", .{ l, g });
            return error.Hy4ExpertLayout;
        }
        banks[n] = .{ .gate = projs[0], .up = projs[1], .down = projs[2] };
        group_ids[n] = g;
        n += 1;
    }
    return n;
}

/// `loadExperts` restricted to global expert-ID range `range` (`[lo, hi)`) for TP expert-ID sharding.
/// When `range != null`, unsharded source group tensors are dropped from `w` as each group is copied.
pub fn loadExpertsRange(
    w: *model_weights.Weights,
    l: usize,
    s: api.Stream,
    gpa: std.mem.Allocator,
    range: ?@import("../owned_weights.zig").ExpertRange,
) !?trellis.Ragged {
    const owned_w = @import("../owned_weights.zig");
    var banks: [trellis.group_layout.max_groups]trellis.Bank = undefined;
    var group_ids: [trellis.group_layout.max_groups]usize = undefined;
    const n = try collectExpertGroups(w, l, &banks, &group_ids);
    if (n == 0) return null;
    if (range) |r| {
        const DropCtx = struct { w: *model_weights.Weights, l: usize, group_ids: []const usize };
        var dctx: DropCtx = .{ .w = w, .l = l, .group_ids = group_ids[0..n] };
        const release: owned_w.Release = .{
            .ctx = @ptrCast(&dctx),
            .run = struct {
                fn run(raw: ?*anyopaque, idx: usize) void {
                    const c: *DropCtx = @ptrCast(@alignCast(raw.?));
                    const g = c.group_ids[idx];
                    for ([_][]const u8{ "gate", "up", "down" }) |proj| for ([_][]const u8{ "trellis_pm", "suh", "svh" }) |leaf| {
                        var buf: [128]u8 = undefined;
                        const name = std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ c.l, proj, g, leaf }) catch continue;
                        c.w.drop(name);
                    };
                }
            }.run,
        };
        return try owned_w.raggedOwnedRange(s, banks[0..n], .pair_major, release, r);
    }
    var rb = try owned_w.raggedOwned(s, banks[0..n], .pair_major, null);
    errdefer rb.deinit();
    if (rb.view_count != n) return rb;
    for (0..n) |idx| {
        const g = group_ids[idx];
        for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
            var buf: [128]u8 = undefined;
            const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ l, proj, g, leaf });
            const entry = w.map.getPtr(name) orelse continue;
            const p = switch (pi) {
                0 => rb.views[idx].gate,
                1 => rb.views[idx].up,
                else => rb.views[idx].down,
            };
            const view = try api.retain(switch (li) {
                0 => p.trellis,
                1 => p.suh,
                else => p.svh,
            });
            api.free(entry.*);
            entry.* = view;
        };
    }
    _ = gpa;
    return rb;
}

/// The routed experts over `lat` [T, L] through the pre-SiLU clamped trellis chain (`gate ≤ limit`, `|up| ≤ limit`).
pub fn routed(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, weights: Arr) !Arr {
    return routedAs(s, dec, limit, rb, lat, picks, weights, .float32);
}

/// `routed` with its output in `out_dt`.
pub fn routedAs(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, weights: Arr, out_dt: api.Dtype) !Arr {
    return routedAsWith(s, dec, limit, rb, lat, picks, weights, out_dt, true);
}

/// `routedAs` with explicit `routed_nax` opt-in for `9..16`-row non-bit-exact sorted BF16 NAX MoE paths.
pub fn routedAsWith(s: api.Stream, dec: trellis.format.Decode, limit: f32, rb: *const trellis.Ragged, lat: Arr, picks: Arr, weights: Arr, out_dt: api.Dtype, routed_nax: bool) !Arr {
    // The SIMD finish accumulates in f32. Round once at its store when lat_up consumes BF16,
    // avoiding a full f32 output and a separate cast. Single-row finish returns a vector.
    const shape = api.getShape(picks);
    if (out_dt == .bfloat16 and shape[0] >= 2 and shape[0] <= trellis.kernels.DECODE_ROWS_MAX) {
        const flat = [_]c_int{shape[0] * shape[1]};
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const slots = try o.reshape(try o.cast(picks, .uint32), &flat);
        const scores = try o.reshape(try o.cast(weights, .float32), &flat);
        const x = try o.cast(lat, .bfloat16);
        try dec.requireTable();
        trellis.kernels.setDecodeParams(dec);
        return trellis.rate_groups.moeDecodeClampedWith(s, x, rb, slots, scores, shape[1], out_dt, null, null, @intFromFloat(limit), .{
            .routed_nax_off = !routed_nax,
        });
    }
    return stq_bank.routedClamped(s, dec, .pre_silu, @intFromFloat(limit), rb, lat, picks, weights, out_dt, routed_nax);
}
