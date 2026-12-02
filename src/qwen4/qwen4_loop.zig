//! Looped Qwen3.8-Flash-Next (`qwen4_exp`, recurrent depth): the pre-folded MLX sidecar's tensors and the math an
//! extra core pass applies. The pack's base weights stay frozen; this module only computes the gated-workspace entry,
//! the grouped cross-pass mixer, the per-pass/coda LoRA deltas, and the optional LoopCD contrast before Coda L32.
//!
//! The reference is `mlx_sidecar.py` (`MlxLoopedQwen4Adapter`) in `sliderforthewin/Looped-Qwen3.8-Flash-Next`; the
//! pre-folded tensors carry `gs_tanh`, `gm`, `one_plus_dkappa` and `(A^T, B_eff^T)` so no gate algebra runs here.

const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model_weights = @import("../model_weights.zig");

/// One layer visit: the physical layer and the core pass it runs (0 = base, `p >= 1` = an extra pass).
pub const Visit = struct { layer: u32, pass: u32 };

/// The order a looped pack runs: prelude once, the core `num_passes` times, coda once. A plain pack is one visit per
/// layer at pass 0, so callers keep one code path.
pub const Plan = struct {
    items: [256]Visit = undefined,
    len: usize = 0,

    pub fn build(adapter: ?*const Adapter, layer_cap: usize) Plan {
        var p: Plan = .{};
        const lp = adapter orelse {
            for (0..layer_cap) |i| {
                p.items[p.len] = .{ .layer = @intCast(i), .pass = 0 };
                p.len += 1;
            }
            return p;
        };
        const pre_end = @min(@as(usize, lp.core_start), layer_cap);
        for (0..pre_end) |i| {
            p.items[p.len] = .{ .layer = @intCast(i), .pass = 0 };
            p.len += 1;
        }
        var pass: u32 = 0;
        while (pass < lp.num_passes) : (pass += 1) {
            var l: usize = lp.core_start;
            while (l < lp.core_end and l < layer_cap) : (l += 1) {
                p.items[p.len] = .{ .layer = @intCast(l), .pass = pass };
                p.len += 1;
            }
        }
        var c: usize = @min(@as(usize, lp.core_end), layer_cap);
        while (c < layer_cap) : (c += 1) {
            p.items[p.len] = .{ .layer = @intCast(c), .pass = 0 };
            p.len += 1;
        }
        return p;
    }
};

pub const MixerSource = enum { core_exit, taps };
pub const SHatMode = enum { mul_ref_rms, rms_match };
pub const RmsMode = enum { global, stream };

pub const Adapter = struct {
    a: std.mem.Allocator,
    weights: model_weights.Weights,
    num_passes: u32,
    core_start: u32,
    core_end: u32,
    hc: u32,
    hidden: u32,
    mixer_layers: []u32,
    mixer_source: MixerSource = .core_exit,
    coda_lora_layers: u32 = 8,
    s_hat_mode: SHatMode = .mul_ref_rms,
    loop_cd_omega: f32 = 0,
    loop_cd_rms_mode: RmsMode = .global,
    eps: f32 = 1e-6,

    pub fn deinit(self: *Adapter) void {
        self.weights.deinit();
        self.a.free(self.mixer_layers);
        self.a.destroy(self);
    }

    /// The pack's sidecar (`<dir>/mlx/default_t2` or `<dir>`), or null when the pack is not looped.
    pub fn load(io: std.Io, a: std.mem.Allocator, model_dir: []const u8) !?*Adapter {
        var buf: [1024]u8 = undefined;
        const subdirs = [_][]const u8{ "mlx/default_t2", "" };
        for (subdirs) |sub| {
            const dir = if (sub.len == 0)
                model_dir
            else
                std.fmt.bufPrint(&buf, "{s}/{s}", .{ std.mem.trimEnd(u8, model_dir, "/"), sub }) catch continue;
            var jb: [1200]u8 = undefined;
            const json_path = std.fmt.bufPrint(&jb, "{s}/loop_adapter_mlx.json", .{dir}) catch continue;
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, json_path, a, .limited(1 << 20)) catch continue;
            defer a.free(bytes);
            var vb: [1200]u8 = undefined;
            const st_path = std.fmt.bufPrint(&vb, "{s}/loop_adapter_mlx.safetensors", .{dir}) catch continue;
            return try fromFiles(a, bytes, st_path);
        }
        return null;
    }

    fn fromFiles(a: std.mem.Allocator, json: []const u8, st_path: []const u8) !*Adapter {
        const doc = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.InvalidLoopMeta;
        const o = doc.value.object;
        const num_passes = try intField(o, "num_passes", 0);
        if (num_passes < 2) return error.InvalidLoopMeta;
        const core_start = try intField(o, "core_start", 16);
        const core_end = try intField(o, "core_end", 32);
        const hc = try intField(o, "hc_count", 4);
        const hidden = try intField(o, "hidden_size", 2560);
        if (core_end <= core_start or hc == 0 or hidden == 0) return error.InvalidLoopMeta;

        var mixer: std.ArrayList(u32) = .empty;
        errdefer mixer.deinit(a);
        if (o.get("mixer_layers")) |m| switch (m) {
            .array => |arr| for (arr.items) |v| {
                if (v != .integer or v.integer < 0) return error.InvalidLoopMeta;
                try mixer.append(a, @intCast(v.integer));
            },
            else => return error.InvalidLoopMeta,
        };

        const self = try a.create(Adapter);
        errdefer a.destroy(self);
        self.* = .{
            .a = a,
            .weights = try model_weights.loadWeightsSingleFile(a, st_path),
            .num_passes = num_passes,
            .core_start = core_start,
            .core_end = core_end,
            .hc = hc,
            .hidden = hidden,
            .mixer_layers = try mixer.toOwnedSlice(a),
            .coda_lora_layers = try intField(o, "coda_lora_layers", 8),
            .mixer_source = if (o.get("mixer_source")) |v| switch (v) {
                .string => |s| if (std.mem.eql(u8, s, "taps")) .taps else .core_exit,
                else => .core_exit,
            } else .core_exit,
            .s_hat_mode = if (o.get("s_hat_mode")) |v| switch (v) {
                .string => |s| if (std.mem.eql(u8, s, "rms_match")) .rms_match else .mul_ref_rms,
                else => .mul_ref_rms,
            } else .mul_ref_rms,
            .loop_cd_omega = if (o.get("loop_cd_omega")) |v| switch (v) {
                .float => |f| @floatCast(f),
                .integer => |i| @floatFromInt(i),
                else => 0,
            } else 0,
            .loop_cd_rms_mode = if (o.get("loop_cd_rms_mode")) |v| switch (v) {
                .string => |s| if (std.mem.eql(u8, s, "stream")) .stream else .global,
                else => .global,
            } else .global,
        };
        return self;
    }

    fn intField(o: std.json.ObjectMap, name: []const u8, default: u32) !u32 {
        const v = o.get(name) orelse return default;
        return switch (v) {
            .integer => |i| std.math.cast(u32, i) orelse error.InvalidLoopMeta,
            else => error.InvalidLoopMeta,
        };
    }

    fn get(self: *const Adapter, name: []const u8) !mlx.mlx_array {
        return self.weights.get(name) orelse {
            log.err("[loop] the sidecar has no {s}\n", .{name});
            return error.MissingLoopTensor;
        };
    }

    fn toF32(arr: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, arr, .float32, s));
        return out;
    }

    /// `x * (1 + w) / rms(x)`, the zero-centered norm both the entry and the mixer use.
    fn rmsNormOnePlus(self: *const Adapter, x: mlx.mlx_array, w: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, x, x, s));
        var ms = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ms);
        try mlx.check(mlx.mlx_mean_axis(&ms, sq, -1, true, s));
        const eps_a = try scalarF32(self.eps);
        defer _ = mlx.mlx_array_free(eps_a);
        var eps = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(eps);
        try mlx.check(mlx.mlx_add(&eps, ms, eps_a, s));
        var inv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv);
        try mlx.check(mlx.mlx_rsqrt(&inv, eps, s));
        var y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y);
        try mlx.check(mlx.mlx_multiply(&y, x, inv, s));
        const one_a = try scalarF32(1.0);
        defer _ = mlx.mlx_array_free(one_a);
        var one_plus = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(one_plus);
        try mlx.check(mlx.mlx_add(&one_plus, w, one_a, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, y, one_plus, s));
        return out;
    }

    fn rmsMatch(src: mlx.mlx_array, ref: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        const sr = try rmsScalar(src, s);
        defer _ = mlx.mlx_array_free(sr);
        const rr = try rmsScalar(ref, s);
        defer _ = mlx.mlx_array_free(rr);
        var ratio = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ratio);
        try mlx.check(mlx.mlx_divide(&ratio, rr, sr, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, src, ratio, s));
        return out;
    }

    fn rmsScalar(x: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
        var sq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sq);
        try mlx.check(mlx.mlx_multiply(&sq, x, x, s));
        var ms = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ms);
        try mlx.check(mlx.mlx_mean_axis(&ms, sq, -1, true, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_sqrt(&out, ms, s));
        return out;
    }

    /// The extra pass's workspace entry: `af + gs*(s_hat - af) + gm*delta`, where `af` is the anchor after the
    /// prelude and `s_prev` the last core pass's exit. Shapes are `[B, S, hc*hidden]`; a new array comes back.
    pub fn applyWorkspaceEntry(self: *const Adapter, s: mlx.mlx_stream, pass: u32, anchor: mlx.mlx_array, s_prev: mlx.mlx_array) !mlx.mlx_array {
        const shape = mlx.getShape(anchor);
        if (shape.len != 3 or @as(u32, @intCast(shape[2])) != self.hc * self.hidden) return error.BadLoopShape;
        const b: c_int = shape[0];
        const n: c_int = shape[1];
        const hc: c_int = @intCast(self.hc);
        const hid: c_int = @intCast(self.hidden);
        const x4 = [_]c_int{ b, n, hc, hid };
        const flat = [_]c_int{ b, n, hc * hid };

        const af = try toF32(anchor, s);
        defer _ = mlx.mlx_array_free(af);
        const sf = try toF32(s_prev, s);
        defer _ = mlx.mlx_array_free(sf);
        var af4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(af4);
        try mlx.check(mlx.mlx_reshape(&af4, af, &x4, 4, s));
        var sf4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sf4);
        try mlx.check(mlx.mlx_reshape(&sf4, sf, &x4, 4, s));

        const ns = try self.rmsNormOnePlus(sf4, try self.get("workspace_entry.norm_s.weight"), s);
        defer _ = mlx.mlx_array_free(ns);
        const na = try self.rmsNormOnePlus(af4, try self.get("workspace_entry.norm_a.weight"), s);
        defer _ = mlx.mlx_array_free(na);

        var s_hat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_hat);
        if (self.s_hat_mode == .mul_ref_rms) {
            const ref_rms = try rmsScalar(af4, s);
            defer _ = mlx.mlx_array_free(ref_rms);
            try mlx.check(mlx.mlx_multiply(&s_hat, ns, ref_rms, s));
        } else {
            s_hat = try rmsMatch(ns, af4, s);
        }

        var ns_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ns_flat);
        try mlx.check(mlx.mlx_reshape(&ns_flat, ns, &flat, 3, s));
        var na_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(na_flat);
        try mlx.check(mlx.mlx_reshape(&na_flat, na, &flat, 3, s));
        const cat_vec = try vec2(ns_flat, na_flat);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        var cat_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat_in);
        try mlx.check(mlx.mlx_concatenate_axis(&cat_in, cat_vec, 2, s));

        const a_t = try self.get("workspace_entry.entry_a_t");
        var cat_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cat_cast);
        try mlx.check(mlx.mlx_astype(&cat_cast, cat_in, mlx.mlx_array_dtype(a_t), s));
        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        try mlx.check(mlx.mlx_matmul(&h1, cat_cast, a_t, s));
        var delta_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta_flat);
        try mlx.check(mlx.mlx_matmul(&delta_flat, h1, try self.get("workspace_entry.entry_b_t"), s));
        const delta_f = try toF32(delta_flat, s);
        defer _ = mlx.mlx_array_free(delta_f);
        var delta4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta4);
        try mlx.check(mlx.mlx_reshape(&delta4, delta_f, &x4, 4, s));

        var name_buf: [96]u8 = undefined;
        const gs = try toF32(try self.get(try std.fmt.bufPrint(&name_buf, "pass.{d}.workspace_entry.gs_tanh", .{pass})), s);
        defer _ = mlx.mlx_array_free(gs);
        var gm_name: [96]u8 = undefined;
        const gm = try toF32(try self.get(try std.fmt.bufPrint(&gm_name, "pass.{d}.workspace_entry.gm", .{pass})), s);
        defer _ = mlx.mlx_array_free(gm);

        // out4 = af + gs*(s_hat - af) + gm*delta
        var d1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d1);
        try mlx.check(mlx.mlx_subtract(&d1, s_hat, af4, s));
        var t1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t1);
        try mlx.check(mlx.mlx_multiply(&t1, gs, d1, s));
        var base = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(base);
        try mlx.check(mlx.mlx_add(&base, af4, t1, s));
        var t2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t2);
        try mlx.check(mlx.mlx_multiply(&t2, gm, delta4, s));
        var out4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out4);
        try mlx.check(mlx.mlx_add(&out4, base, t2, s));
        var out_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_flat);
        try mlx.check(mlx.mlx_reshape(&out_flat, out4, &flat, 3, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, out_flat, mlx.mlx_array_dtype(anchor), s));
        return out;
    }

    /// The grouped cross-pass mixer before core layer `layer` on an extra pass:
    /// `one_plus_dkappa * h + gamma * ((norm(m) @ A) @ B)`. `h` and `m` are `[B, S, hc*hidden]`.
    pub fn applyMixer(self: *const Adapter, s: mlx.mlx_stream, pass: u32, layer: u32, h_cur: mlx.mlx_array, m_source: mlx.mlx_array) !mlx.mlx_array {
        if (!self.mixes_layer(layer)) return h_cur;
        const shape = mlx.getShape(h_cur);
        if (shape.len != 3 or @as(u32, @intCast(shape[2])) != self.hc * self.hidden) return error.BadLoopShape;
        const b: c_int = shape[0];
        const n: c_int = shape[1];
        const hc: c_int = @intCast(self.hc);
        const hid: c_int = @intCast(self.hidden);
        const x4 = [_]c_int{ b, n, hc, hid };
        const flat = [_]c_int{ b, n, hc * hid };

        const hf = try toF32(h_cur, s);
        defer _ = mlx.mlx_array_free(hf);
        var h4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h4);
        try mlx.check(mlx.mlx_reshape(&h4, hf, &x4, 4, s));
        const mf = try toF32(m_source, s);
        defer _ = mlx.mlx_array_free(mf);
        var m4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(m4);
        try mlx.check(mlx.mlx_reshape(&m4, mf, &x4, 4, s));

        var name_buf: [128]u8 = undefined;
        const norm_w = try self.get(try std.fmt.bufPrint(&name_buf, "mixer.{d}.norm.weight", .{layer}));
        const u = try self.rmsNormOnePlus(m4, norm_w, s);
        defer _ = mlx.mlx_array_free(u);
        var u_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_flat);
        try mlx.check(mlx.mlx_reshape(&u_flat, u, &flat, 3, s));

        var aname: [128]u8 = undefined;
        const a_t = try self.get(try std.fmt.bufPrint(&aname, "mixer.{d}.mix_a_t", .{layer}));
        var bname: [128]u8 = undefined;
        const b_t = try self.get(try std.fmt.bufPrint(&bname, "mixer.{d}.mix_b_t", .{layer}));
        var u_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(u_cast);
        try mlx.check(mlx.mlx_astype(&u_cast, u_flat, mlx.mlx_array_dtype(a_t), s));
        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        try mlx.check(mlx.mlx_matmul(&h1, u_cast, a_t, s));
        var delta_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta_flat);
        try mlx.check(mlx.mlx_matmul(&delta_flat, h1, b_t, s));
        const delta_f = try toF32(delta_flat, s);
        defer _ = mlx.mlx_array_free(delta_f);
        var delta4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(delta4);
        try mlx.check(mlx.mlx_reshape(&delta4, delta_f, &x4, 4, s));

        var dname: [128]u8 = undefined;
        const dk = try toF32(try self.get(try std.fmt.bufPrint(&dname, "pass.{d}.mixer.{d}.one_plus_dkappa", .{ pass, layer })), s);
        defer _ = mlx.mlx_array_free(dk);
        var gname: [128]u8 = undefined;
        const gamma = try toF32(try self.get(try std.fmt.bufPrint(&gname, "pass.{d}.mixer.{d}.gamma", .{ pass, layer })), s);
        defer _ = mlx.mlx_array_free(gamma);

        var a = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a);
        try mlx.check(mlx.mlx_multiply(&a, dk, h4, s));
        var bb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bb);
        try mlx.check(mlx.mlx_multiply(&bb, gamma, delta4, s));
        var out4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out4);
        try mlx.check(mlx.mlx_add(&out4, a, bb, s));
        var out_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(out_flat);
        try mlx.check(mlx.mlx_reshape(&out_flat, out4, &flat, 3, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, out_flat, mlx.mlx_array_dtype(h_cur), s));
        return out;
    }

    pub fn mixes_layer(self: *const Adapter, layer: u32) bool {
        for (self.mixer_layers) |l| if (l == layer) return true;
        return false;
    }

    /// `(x @ A^T) @ B_eff^T` for `key` (`pass.{p}.layers.{l}.{proj}` or `coda.layers.{l}.{proj}`), or null when the
    /// sidecar carries no LoRA there.
    pub fn loraDelta(self: *const Adapter, s: mlx.mlx_stream, key: []const u8, x: mlx.mlx_array) !?mlx.mlx_array {
        var ab: [256]u8 = undefined;
        var bb: [256]u8 = undefined;
        const ka = std.fmt.bufPrint(&ab, "{s}.a_t", .{key}) catch return error.NameTooLong;
        const kb = std.fmt.bufPrint(&bb, "{s}.b_eff_t", .{key}) catch return error.NameTooLong;
        const a_t = self.weights.get(ka) orelse return null;
        const b_t = self.weights.get(kb) orelse return null;
        var x_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_cast);
        try mlx.check(mlx.mlx_astype(&x_cast, x, mlx.mlx_array_dtype(a_t), s));
        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        try mlx.check(mlx.mlx_matmul(&h1, x_cast, a_t, s));
        var d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(d);
        try mlx.check(mlx.mlx_matmul(&d, h1, b_t, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, d, mlx.mlx_array_dtype(x), s));
        return out;
    }

    /// LoopCD-Hidden right before Coda: `rmsMatch(m + omega*(m - m_ref), m)`; `m` unchanged at omega 0.
    pub fn applyLoopCd(self: *const Adapter, s: mlx.mlx_stream, s_final: mlx.mlx_array, s_ref: mlx.mlx_array) !mlx.mlx_array {
        if (self.loop_cd_omega == 0 or self.num_passes < 2) return s_final;
        const mf = try toF32(s_final, s);
        defer _ = mlx.mlx_array_free(mf);
        const rf = try toF32(s_ref, s);
        defer _ = mlx.mlx_array_free(rf);
        var diff = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(diff);
        try mlx.check(mlx.mlx_subtract(&diff, mf, rf, s));
        const omega = try scalarF32(self.loop_cd_omega);
        defer _ = mlx.mlx_array_free(omega);
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, diff, omega, s));
        var ext = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ext);
        try mlx.check(mlx.mlx_add(&ext, mf, scaled, s));
        const matched = try rmsMatch(ext, mf, s);
        defer _ = mlx.mlx_array_free(matched);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, matched, mlx.mlx_array_dtype(s_final), s));
        return out;
    }
};

fn scalarF32(v: f32) !mlx.mlx_array {
    return mlx.newFloat(v);
}

fn vec2(a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_vector_array {
    const v = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(v);
    if (mlx.mlx_vector_array_append_value(v, a) != 0) return error.MlxAppend;
    if (mlx.mlx_vector_array_append_value(v, b) != 0) return error.MlxAppend;
    return v;
}

// ── tests: the sidecar math against an f64 reference ──

const testing = std.testing;

fn putF32(w: *model_weights.Weights, a: std.mem.Allocator, name: []const u8, shape: []const c_int, vals: []const f32) !void {
    const arr = mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32);
    try w.map.put(try a.dupe(u8, name), arr);
}

fn readF32(a: std.mem.Allocator, arr: mlx.mlx_array, n: usize) ![]f32 {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const src = mlx.mlx_array_data_float32(f) orelse return error.Unreadable;
    const out = try a.alloc(f32, n);
    @memcpy(out, src[0..n]);
    return out;
}

/// `y = x*(1+w)/rms(x)`, x [S, hc, H], w [hc, H], rms over the last axis.
fn refNormOnePlus(x: []const f64, w: []const f64, S: usize, hc: usize, H: usize, eps: f64, out: []f64) void {
    for (0..S) |s| for (0..hc) |c| {
        var ms: f64 = 0;
        for (0..H) |h| ms += x[(s * hc + c) * H + h] * x[(s * hc + c) * H + h];
        ms /= @floatFromInt(H);
        const inv = 1.0 / @sqrt(ms + eps);
        for (0..H) |h| {
            const i = (s * hc + c) * H + h;
            out[i] = x[i] * inv * (1.0 + w[c * H + h]);
        }
    };
}

/// `sqrt(mean(x^2) + eps)` over the hidden axis, one per (sequence, stream).
fn refRmsPerStream(x: []const f64, S: usize, hc: usize, H: usize, eps: f64, out: []f64) void {
    for (0..S) |s| for (0..hc) |c| {
        var ms: f64 = 0;
        for (0..H) |h| {
            const v = x[(s * hc + c) * H + h];
            ms += v * v;
        }
        out[s * hc + c] = @sqrt(ms / @as(f64, @floatFromInt(H)) + eps);
    };
}

fn refMatmul(a: []const f64, b: []const f64, rows: usize, k: usize, cols: usize, out: []f64) void {
    for (0..rows) |r| for (0..cols) |c| {
        var acc: f64 = 0;
        for (0..k) |j| acc += a[r * k + j] * b[j * cols + c];
        out[r * cols + c] = acc;
    };
}

test "qwen4 loop: the workspace entry is the reference's f64 twin" {
    try mlx.requireGpu();
    const a = testing.allocator;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const S: usize = 2;
    const hc: usize = 2;
    const H: usize = 2;
    const flat = hc * H;
    const rank: usize = 2;
    const cat = 2 * flat;

    var w = model_weights.Weights.init(a);
    const norm_s = [_]f32{ 0.5, -0.25, 0.125, 0.75 };
    const norm_a = [_]f32{ -0.5, 0.25, 0.375, -0.125 };
    const entry_a = [_]f32{ 0.1, 0.2, 0.3, -0.1, 0.4, 0.05, -0.2, 0.15, 0.25, -0.35, 0.45, 0.05, 0.3, -0.25, 0.1, 0.2 };
    const entry_b = [_]f32{ 0.2, -0.1, 0.3, 0.05, -0.4, 0.25, 0.15, -0.2 };
    const gs = [_]f32{ 0.6, -0.3, 0.45, 0.2 };
    const gm = [_]f32{ -0.7, 0.35, 0.15, -0.5 };
    try putF32(&w, a, "workspace_entry.norm_s.weight", &.{ hc, H }, &norm_s);
    try putF32(&w, a, "workspace_entry.norm_a.weight", &.{ hc, H }, &norm_a);
    try putF32(&w, a, "workspace_entry.entry_a_t", &.{ cat, rank }, &entry_a);
    try putF32(&w, a, "workspace_entry.entry_b_t", &.{ rank, flat }, &entry_b);
    try putF32(&w, a, "pass.1.workspace_entry.gs_tanh", &.{ hc, H }, &gs);
    try putF32(&w, a, "pass.1.workspace_entry.gm", &.{ hc, H }, &gm);
    const mixer_layers = try a.alloc(u32, 0);
    var ad = Adapter{ .a = a, .weights = w, .num_passes = 2, .core_start = 16, .core_end = 32, .hc = hc, .hidden = H, .mixer_layers = mixer_layers, .eps = 1e-6 };
    defer {
        a.free(ad.mixer_layers);
        ad.weights.deinit();
    }

    const anchor_v = [_]f32{ 0.11, 0.22, -0.33, 0.44, 0.55, -0.66, 0.77, 0.88 };
    const prev_v = [_]f32{ -0.2, 0.4, 0.6, -0.8, 0.1, 0.3, -0.5, 0.7 };
    const anchor = mlx.mlx_array_new_data(&anchor_v, &[_]c_int{ 1, @intCast(S), @intCast(flat) }, 3, .float32);
    defer _ = mlx.mlx_array_free(anchor);
    const prev = mlx.mlx_array_new_data(&prev_v, &[_]c_int{ 1, @intCast(S), @intCast(flat) }, 3, .float32);
    defer _ = mlx.mlx_array_free(prev);

    const got_arr = try ad.applyWorkspaceEntry(s, 1, anchor, prev);
    defer _ = mlx.mlx_array_free(got_arr);
    const got = try readF32(a, got_arr, S * flat);
    defer a.free(got);

    var af: [8]f64 = undefined;
    var sf: [8]f64 = undefined;
    for (0..8) |i| {
        af[i] = anchor_v[i];
        sf[i] = prev_v[i];
    }
    var ns: [8]f64 = undefined;
    refNormOnePlus(&sf, &[_]f64{ 0.5, -0.25, 0.125, 0.75 }, S, hc, H, 1e-6, &ns);
    var na: [8]f64 = undefined;
    refNormOnePlus(&af, &[_]f64{ -0.5, 0.25, 0.375, -0.125 }, S, hc, H, 1e-6, &na);
    var ref_rms: [4]f64 = undefined;
    refRmsPerStream(&af, S, hc, H, 1e-6, &ref_rms);
    var s_hat: [8]f64 = undefined;
    for (0..S) |si| for (0..hc) |ci| for (0..H) |h| {
        const i = (si * hc + ci) * H + h;
        s_hat[i] = ns[i] * ref_rms[si * hc + ci];
    };
    var cat_in: [2 * 8]f64 = undefined;
    for (0..S) |si| for (0..flat) |j| {
        cat_in[si * cat + j] = ns[si * flat + j];
        cat_in[si * cat + flat + j] = na[si * flat + j];
    };
    var a64: [16]f64 = undefined;
    var b64: [8]f64 = undefined;
    for (0..16) |i| a64[i] = entry_a[i];
    for (0..8) |i| b64[i] = entry_b[i];
    var h1: [S * rank]f64 = undefined;
    refMatmul(&cat_in, &a64, S, cat, rank, &h1);
    var delta: [S * flat]f64 = undefined;
    refMatmul(&h1, &b64, S, rank, flat, &delta);
    var worst: f32 = 0;
    var worst_at: usize = 0;
    var worst_want: f32 = 0;
    for (0..S) |si| for (0..flat) |j| {
        const c = j / H;
        const h = j % H;
        const want: f32 = @floatCast(af[si * flat + j] + @as(f64, gs[c * H + h]) * (s_hat[si * flat + j] - af[si * flat + j]) + @as(f64, gm[c * H + h]) * delta[si * flat + j]);
        const d = @abs(got[si * flat + j] - want);
        if (d > worst) {
            worst = d;
            worst_at = si * flat + j;
            worst_want = want;
        }
    };
    if (worst > 2e-5) {
        std.debug.print("[loop entry] worst {e} at {d}: got {e} want {e}\n", .{ worst, worst_at, got[worst_at], worst_want });
        return error.TestExpectedEqual;
    }
}

// ── validation against the sidecar's reference math at the real dimensions ──

const HostTensor = struct { dims: [4]c_int = @splat(0), ndim: usize = 0, vals: []f32 = &.{} };

fn hostTensor(a: std.mem.Allocator, ad: *const Adapter, name: []const u8, s: mlx.mlx_stream) !HostTensor {
    const arr = ad.weights.get(name) orelse {
        std.debug.print("missing {s}\n", .{name});
        return error.MissingLoopTensor;
    };
    const sh = mlx.getShape(arr);
    var t: HostTensor = .{};
    t.ndim = sh.len;
    for (sh, 0..) |d, i| t.dims[i] = d;
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const src = mlx.mlx_array_data_float32(f) orelse return error.Unreadable;
    t.vals = try a.alloc(f32, n);
    @memcpy(t.vals, src[0..n]);
    return t;
}

fn relRms(got: []const f32, want: []const f64) f64 {
    var ss: f64 = 0;
    var rr: f64 = 0;
    for (got, want) |g, w| {
        const d = @as(f64, g) - w;
        ss += d * d;
        rr += w * w;
    }
    return @sqrt(ss / @max(rr, 1e-30));
}

/// `norm1p(x)`, x [S, hc, H] f64, w [hc, H] f32 (zero-centered), rms over the last axis; no eps (the implementation's).
fn refNorm1p(x: []const f64, w: []const f32, S: usize, hc: usize, H: usize, out: []f64) void {
    for (0..S) |si| for (0..hc) |c| {
        var ms: f64 = 0;
        for (0..H) |h| {
            const v = x[(si * hc + c) * H + h];
            ms += v * v;
        }
        ms /= @as(f64, @floatFromInt(H));
        const inv = 1.0 / @sqrt(ms);
        for (0..H) |h| {
            const i = (si * hc + c) * H + h;
            out[i] = x[i] * inv * (1.0 + @as(f64, w[c * H + h]));
        }
    };
}

fn refMm(a: []const f64, b: []const f32, rows: usize, k: usize, cols: usize, out: []f64) void {
    for (0..rows) |r| for (0..cols) |c| {
        var acc: f64 = 0;
        for (0..k) |j| acc += a[r * k + j] * @as(f64, b[j * cols + c]);
        out[r * cols + c] = acc;
    };
}

test "qwen4 loop: real sidecar's entry, mixer and LoRA match the f64 reference" {
    const dir = std.mem.span(std.c.getenv("SUSHI_LOOP_MODEL") orelse return error.SkipZigTest);
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const ad = (try Adapter.load(io, a, dir)) orelse return error.SkipZigTest;
    defer ad.deinit();
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // The bills size the per-slot state and KV cache for both passes.
    {
        var cfg = try @import("../model_parse.zig").parseConfig(io, a, dir);
        defer cfg.deinit(a);
        cfg.loop_core_start = ad.core_start;
        cfg.loop_core_end = ad.core_end;
        cfg.loop_extra_layers = (ad.num_passes - 1) * (ad.core_end - ad.core_start);
        try testing.expectEqual(@as(u32, 16), cfg.loop_extra_layers);
        try testing.expectEqual(@as(u32, 4), cfg.loopAttnCacheLayers());
        try testing.expectEqual(@as(u64, 16), cfg.attnCacheLayersBilled());
        const per_kv: u64 = @as(u64, cfg.num_key_value_heads) * (2 * @as(u64, cfg.head_dim)) * 2;
        try testing.expectEqual(16 * per_kv, cfg.kvBytesPerToken());
        const state: u64 = @as(u64, cfg.linear_num_value_heads) * cfg.linear_value_head_dim * cfg.linear_key_head_dim *
            @as(u64, if (cfg.gdn_state_f32) 4 else 2);
        const conv_dim: u64 = 2 * @as(u64, cfg.linear_num_key_heads) * cfg.linear_key_head_dim +
            @as(u64, cfg.linear_num_value_heads) * cfg.linear_value_head_dim;
        const per_cp: u64 = state + (@as(u64, cfg.linear_conv_kernel_dim) -| 1) * conv_dim * 2;
        try testing.expectEqual(48 * per_cp, cfg.ssmCheckpointBytes());
    }

    const S: usize = 1;
    const hc: usize = ad.hc;
    const H: usize = ad.hidden;
    const flat = hc * H;
    const cat = 2 * flat;

    const ns_w = try hostTensor(a, ad, "workspace_entry.norm_s.weight", s);
    defer a.free(ns_w.vals);
    const na_w = try hostTensor(a, ad, "workspace_entry.norm_a.weight", s);
    defer a.free(na_w.vals);
    const ea = try hostTensor(a, ad, "workspace_entry.entry_a_t", s);
    defer a.free(ea.vals);
    const eb = try hostTensor(a, ad, "workspace_entry.entry_b_t", s);
    defer a.free(eb.vals);
    const gs = try hostTensor(a, ad, "pass.1.workspace_entry.gs_tanh", s);
    defer a.free(gs.vals);
    const gm = try hostTensor(a, ad, "pass.1.workspace_entry.gm", s);
    defer a.free(gm.vals);

    // Deterministic pseudo-random activations, the reference's own distribution.
    var prng = std.Random.DefaultPrng.init(0x10c0);
    const rnd = prng.random();
    const af_v = try a.alloc(f32, S * flat);
    defer a.free(af_v);
    const sf_v = try a.alloc(f32, S * flat);
    defer a.free(sf_v);
    for (af_v) |*v| v.* = rnd.floatNorm(f32);
    for (sf_v) |*v| v.* = rnd.floatNorm(f32);
    const af_in = try mlx.newData(af_v.ptr, &[_]c_int{ @intCast(S), @intCast(flat) }, .float32);
    defer _ = mlx.mlx_array_free(af_in);
    var anchor = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(anchor);
    try mlx.check(mlx.mlx_reshape(&anchor, af_in, &[_]c_int{ 1, @intCast(S), @intCast(flat) }, 3, s));
    const sf_in = try mlx.newData(sf_v.ptr, &[_]c_int{ @intCast(S), @intCast(flat) }, .float32);
    defer _ = mlx.mlx_array_free(sf_in);
    var prev = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev);
    try mlx.check(mlx.mlx_reshape(&prev, sf_in, &[_]c_int{ 1, @intCast(S), @intCast(flat) }, 3, s));

    const got_arr = try ad.applyWorkspaceEntry(s, 1, anchor, prev);
    defer _ = mlx.mlx_array_free(got_arr);
    const got = try readF32(a, got_arr, S * flat);
    defer a.free(got);

    const af = try a.alloc(f64, S * flat);
    defer a.free(af);
    const sf = try a.alloc(f64, S * flat);
    defer a.free(sf);
    for (af_v, 0..) |v, i| af[i] = v;
    for (sf_v, 0..) |v, i| sf[i] = v;
    const ns = try a.alloc(f64, S * flat);
    defer a.free(ns);
    const na = try a.alloc(f64, S * flat);
    defer a.free(na);
    refNorm1p(sf, ns_w.vals, S, hc, H, ns);
    refNorm1p(af, na_w.vals, S, hc, H, na);
    const s_hat = try a.alloc(f64, S * flat);
    defer a.free(s_hat);
    for (0..S) |si| for (0..hc) |c| {
        var ms: f64 = 0;
        for (0..H) |h| {
            const v = af[(si * hc + c) * H + h];
            ms += v * v;
        }
        const rms = @sqrt(ms / @as(f64, @floatFromInt(H)));
        for (0..H) |h| s_hat[(si * hc + c) * H + h] = ns[(si * hc + c) * H + h] * rms;
    };
    const cat_in = try a.alloc(f64, S * cat);
    defer a.free(cat_in);
    for (0..S) |si| for (0..flat) |j| {
        cat_in[si * cat + j] = ns[si * flat + j];
        cat_in[si * cat + flat + j] = na[si * flat + j];
    };
    const h1 = try a.alloc(f64, S * @as(usize, @intCast(ea.dims[1])));
    defer a.free(h1);
    const rank: usize = @intCast(ea.dims[1]);
    refMm(cat_in, ea.vals, S, cat, rank, h1);
    const delta = try a.alloc(f64, S * flat);
    defer a.free(delta);
    refMm(h1, eb.vals, S, rank, flat, delta);
    const want = try a.alloc(f64, S * flat);
    defer a.free(want);
    for (0..S) |si| for (0..flat) |j| {
        const c = j / H;
        const h = j % H;
        want[si * flat + j] = af[si * flat + j] +
            @as(f64, gs.vals[c * H + h]) * (s_hat[si * flat + j] - af[si * flat + j]) +
            @as(f64, gm.vals[c * H + h]) * delta[si * flat + j];
    };
    const e1 = relRms(got, want);
    if (e1 > 5e-3) {
        std.debug.print("[loop ref] workspace entry rel-rms {e}\n", .{e1});
        return error.TestExpectedEqual;
    }

    // Mixer at the first mixer layer.
    const lid = ad.mixer_layers[0];
    var name_buf: [128]u8 = undefined;
    const mnorm = try hostTensor(a, ad, try std.fmt.bufPrint(&name_buf, "mixer.{d}.norm.weight", .{lid}), s);
    defer a.free(mnorm.vals);
    var an: [128]u8 = undefined;
    const ma = try hostTensor(a, ad, try std.fmt.bufPrint(&an, "mixer.{d}.mix_a_t", .{lid}), s);
    defer a.free(ma.vals);
    var bn: [128]u8 = undefined;
    const mb = try hostTensor(a, ad, try std.fmt.bufPrint(&bn, "mixer.{d}.mix_b_t", .{lid}), s);
    defer a.free(mb.vals);
    var dn: [128]u8 = undefined;
    const dk = try hostTensor(a, ad, try std.fmt.bufPrint(&dn, "pass.1.mixer.{d}.one_plus_dkappa", .{lid}), s);
    defer a.free(dk.vals);
    var gn: [128]u8 = undefined;
    const ga = try hostTensor(a, ad, try std.fmt.bufPrint(&gn, "pass.1.mixer.{d}.gamma", .{lid}), s);
    defer a.free(ga.vals);

    const mx_arr = try ad.applyMixer(s, 1, lid, anchor, prev);
    defer _ = mlx.mlx_array_free(mx_arr);
    const mx = try readF32(a, mx_arr, S * flat);
    defer a.free(mx);

    const u = try a.alloc(f64, S * flat);
    defer a.free(u);
    refNorm1p(sf, mnorm.vals, S, hc, H, u);
    const mh = try a.alloc(f64, S * rank);
    defer a.free(mh);
    refMm(u, ma.vals, S, flat, rank, mh);
    const md = try a.alloc(f64, S * flat);
    defer a.free(md);
    refMm(mh, mb.vals, S, rank, flat, md);
    const mwant = try a.alloc(f64, S * flat);
    defer a.free(mwant);
    for (0..S) |si| for (0..flat) |j| {
        const c = j / H;
        const h = j % H;
        mwant[si * flat + j] = @as(f64, dk.vals[c * H + h]) * af[si * flat + j] +
            @as(f64, ga.vals[c * H + h]) * md[si * flat + j];
    };
    const e2 = relRms(mx, mwant);
    if (e2 > 5e-3) {
        std.debug.print("[loop ref] mixer rel-rms {e}\n", .{e2});
        return error.TestExpectedEqual;
    }

    // One LoRA site at the same layer: pass.1.layers.<lid>.linear_attn.in_proj_qkv.
    var kn: [160]u8 = undefined;
    const key = try std.fmt.bufPrint(&kn, "pass.1.layers.{d}.linear_attn.in_proj_qkv", .{lid});
    const x_v = try a.alloc(f32, H);
    defer a.free(x_v);
    for (x_v) |*v| v.* = rnd.floatNorm(f32);
    const x_in = try mlx.newData(x_v.ptr, &[_]c_int{ @intCast(H) }, .float32);
    defer _ = mlx.mlx_array_free(x_in);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_reshape(&x, x_in, &[_]c_int{ 1, 1, @intCast(H) }, 3, s));
    const ld = (try ad.loraDelta(s, key, x)) orelse return error.MissingLoopTensor;
    defer _ = mlx.mlx_array_free(ld);
    const lshape = mlx.getShape(ld);
    const lcols: usize = @intCast(lshape[2]);
    const lg = try readF32(a, ld, lcols);
    defer a.free(lg);
    var ka: [200]u8 = undefined;
    const la_t = try hostTensor(a, ad, try std.fmt.bufPrint(&ka, "{s}.a_t", .{key}), s);
    defer a.free(la_t.vals);
    var kb: [200]u8 = undefined;
    const lb_t = try hostTensor(a, ad, try std.fmt.bufPrint(&kb, "{s}.b_eff_t", .{key}), s);
    defer a.free(lb_t.vals);
    const x64 = try a.alloc(f64, H);
    defer a.free(x64);
    for (x_v, 0..) |v, i| x64[i] = v;
    const lrank: usize = @intCast(la_t.dims[1]);
    const lh = try a.alloc(f64, lrank);
    defer a.free(lh);
    refMm(x64, la_t.vals, 1, H, lrank, lh);
    const lwant = try a.alloc(f64, lcols);
    defer a.free(lwant);
    refMm(lh, lb_t.vals, 1, lrank, lcols, lwant);
    const e3 = relRms(lg, lwant);
    if (e3 > 5e-3) {
        std.debug.print("[loop ref] lora rel-rms {e}\n", .{e3});
        return error.TestExpectedEqual;
    }
}
