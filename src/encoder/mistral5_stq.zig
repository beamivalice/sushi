//! STQ routed experts for `bento pack-mistral5 --experts stq`. Each trunk layer's experts are re-rounded from their
//! exact MXFP4 values to PAIR1/SPEC1 at one rate against identity Hessians and written pair-major as two banks:
//! `w1` (`[latent -> hidden]`) as `layers.S.mlp.switch_mlp.gate_proj.g0.{trellis_pm,suh,svh}` and `w2` as `down_proj`.
//! The expert has no up projection. `S` is the raw sublayer of the layer's mixer.
const std = @import("std");
const format = @import("sushi_exl3").format;
const m5 = @import("mlx_host").mistral5_pack;
const source = @import("source.zig");
const convert = @import("convert.zig");
const drv = @import("stq_driver.zig");
const encode = @import("encode.zig");

pub const Options = struct {
    rate: format.Rate,
    dec: format.Decode = drv.default_expert_dec,
    /// Experts searched together per bank.
    batch: usize = 16,
    pin_pass: u32 = encode.default_pin_pass,
    version: []const u8,
    sink: ?drv.Sink = null,
};

const Moe = struct { num_experts: usize, expert_latent_dim: usize, expert_hidden_dim: usize };

pub const Experts = struct {
    a: std.mem.Allocator,
    io: std.Io,
    src: source.SafetensorsSource,
    geom: convert.Geometry,
    opts: Options,
    expert_quant: []u8,
    pin_buf: [16]u8 = undefined,
    layers: usize = 0,

    /// Opens the raw checkpoint in `model` and checks its experts lie on the STQ grid.
    pub fn init(a: std.mem.Allocator, io: std.Io, model: std.Io.Dir, opts: Options) !*Experts {
        if (!encode.searchable(opts.dec, opts.rate)) return error.RateUnsupported;
        const params = try model.readFileAlloc(io, "params.json", a, .limited(16 << 20));
        defer a.free(params);
        const parsed = try std.json.parseFromSlice(struct { moe: Moe }, a, params, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const m = parsed.value.moe;
        if (m.num_experts == 0 or m.expert_latent_dim % 128 != 0 or m.expert_hidden_dim % 128 != 0 or m.expert_latent_dim == 0 or m.expert_hidden_dim == 0)
            return error.Mistral5ExpertsOffGrid;
        const self = try a.create(Experts);
        errdefer a.destroy(self);
        self.* = .{
            .a = a,
            .io = io,
            .src = try source.SafetensorsSource.open(a, io, model),
            .geom = .{ .experts = m.num_experts, .hidden = m.expert_latent_dim, .inter = m.expert_hidden_dim },
            .opts = opts,
            .expert_quant = undefined,
        };
        errdefer self.src.deinit();
        self.expert_quant = try quantJson(a, opts);
        return self;
    }

    pub fn deinit(self: *Experts) void {
        self.src.deinit();
        self.a.free(self.expert_quant);
        self.a.destroy(self);
    }

    pub fn writer(self: *Experts) m5.ExpertWriter {
        return .{ .ctx = self, .write = write, .expert_quant = self.expert_quant };
    }

    fn write(ctx: *anyopaque, dir: std.Io.Dir, sublayer: u32, file: []const u8) anyerror!void {
        const self: *Experts = @ptrCast(@alignCast(ctx));
        const started = std.Io.Timestamp.now(self.io, .awake);
        var nest_buf: [32]u8 = undefined;
        const provenance = [_][2][]const u8{
            .{ "encoder", self.opts.version },
            .{ "quantizer", "ldlq" },
            .{ "synthetic", "false" },
            .{ "hessian", "identity" },
            .{ "pin_pass", try std.fmt.bufPrint(&self.pin_buf, "{d}", .{self.opts.pin_pass}) },
        };
        _ = try convert.convertQwenLayer(self.a, self.io, dir, &self.src, sublayer, false, self.geom, .{
            .rate = self.opts.rate,
            .dec = self.opts.dec,
            .batch = self.opts.batch,
            .pin_pass = self.opts.pin_pass,
            .provenance = &provenance,
            .arch = .mistral5,
            .naming = .{ .nest = try std.fmt.bufPrint(&nest_buf, "layers.{d}", .{sublayer}), .file = file, .pair_major = true, .projs = .w12 },
            .double_buffer = true,
        }, null);
        self.layers += 1;
        drv.say(self.opts.sink, "layers.{d}: routed experts in {d:.1} s", .{ sublayer, drv.secondsBetween(started, std.Io.Timestamp.now(self.io, .awake)) });
    }
};

/// The pack's `expert_quant`: the pair-major STQ block plus its encoder and Hessian.
fn quantJson(a: std.mem.Allocator, opts: Options) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    var root = std.json.ObjectMap.empty;
    var k_buf: [16]u8 = undefined;
    const extra = [_][2][]const u8{ .{ "encoder", opts.version }, .{ "hessian", "identity" } };
    try drv.putQuantObject(ar, &root, "expert_quant", opts.dec, opts.rate.kText(&k_buf), true, &extra);
    return std.json.Stringify.valueAlloc(a, root.get("expert_quant").?, .{});
}

const t = std.testing;
const st = @import("safetensors.zig");
const pack = @import("pack.zig");
const metal_ctx = @import("metal_ctx.zig");
const layout = @import("sushi_exl3").group_layout;

test "mistral5 stq: a layer's w1 and w2 round to two pair-major banks that decode near their MXFP4 source" {
    try metal_ctx.requireGpu();
    const io = t.io;
    const a = t.allocator;
    const experts = 3;
    const lat = 128;
    const hid = 256;
    var src_dir = t.tmpDir(.{});
    defer src_dir.cleanup();
    try src_dir.dir.writeFile(io, .{ .sub_path = "params.json", .data = "{\"moe\":{\"num_experts\":3,\"expert_latent_dim\":128,\"expert_hidden_dim\":256}}" });
    var prng = std.Random.DefaultPrng.init(0x6d35_5354);
    var b = pack.ShardBuilder.init(a);
    defer b.deinit();
    var index = std.ArrayList(u8).empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"weight_map\":{");
    for (0..experts) |e| for ([_][2]usize{ .{ hid, lat }, .{ lat, hid } }, 1..) |rc, w| {
        var name: [64]u8 = undefined;
        var sname: [64]u8 = undefined;
        const wn = try std.fmt.bufPrint(&name, "layers.4.experts.{d}.w{d}.weight", .{ e, w });
        const sn = try std.fmt.bufPrint(&sname, "layers.4.experts.{d}.w{d}.weight_scale", .{ e, w });
        const codes = try a.alloc(u8, rc[0] * rc[1] / 2);
        defer a.free(codes);
        prng.random().bytes(codes);
        const scales = try a.alloc(u8, rc[0] * rc[1] / 32);
        defer a.free(scales);
        for (scales) |*s| s.* = 118 + prng.random().uintLessThan(u8, 6);
        try b.add(wn, "U8", &.{ rc[0], rc[1] / 2 }, codes);
        try b.add(sn, "U8", &.{ rc[0], rc[1] / 32 }, scales);
        try index.print(a, "{s}\"{s}\":\"consolidated-00001.safetensors\",\"{s}\":\"consolidated-00001.safetensors\"", .{ if (e == 0 and w == 1) "" else ",", wn, sn });
    };
    try index.appendSlice(a, "}}");
    try b.flush(io, src_dir.dir, "consolidated-00001.safetensors", &.{});
    try src_dir.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = index.items });

    const rate = format.Rate{ .n = 64 };
    const ex = try Experts.init(a, io, src_dir.dir, .{ .rate = rate, .version = "test" });
    defer ex.deinit();
    var out_dir = t.tmpDir(.{});
    defer out_dir.cleanup();
    const hook = ex.writer();
    try hook.write(hook.ctx, out_dir.dir, 4, "model.safetensors");
    const quant = try std.json.parseFromSlice(std.json.Value, a, hook.expert_quant, .{});
    defer quant.deinit();
    try t.expectEqualStrings("pair_major", quant.value.object.get("tile_order").?.string);
    try t.expectEqualStrings("identity", quant.value.object.get("hessian").?.string);

    const raw = try out_dir.dir.readFileAlloc(io, "model.safetensors", a, .limited(1 << 26));
    defer a.free(raw);
    const aligned = try a.alignedAlloc(u8, .of(u16), raw.len);
    defer a.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(a, aligned);
    defer file.deinit(a);
    try t.expect(file.tensors.get("layers.4.mlp.switch_mlp.up_proj.g0.trellis_pm") == null);
    const weight = try a.alloc(f32, lat * hid);
    defer a.free(weight);
    const decoded = try a.alloc(u16, lat * hid);
    defer a.free(decoded);
    const tiles = (lat / 16) * (hid / 16) * rate.n;
    const unpermuted = try a.alloc(u16, tiles);
    defer a.free(unpermuted);
    for ([_]source.ProjRole{ .gate, .down }) |role| {
        const in: usize = if (role == .gate) lat else hid;
        const out: usize = if (role == .gate) hid else lat;
        var key: [96]u8 = undefined;
        const pm = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "layers.4.mlp.switch_mlp.{s}.g0.trellis_pm", .{role.suffix()})).?);
        const suh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "layers.4.mlp.switch_mlp.{s}.g0.suh", .{role.suffix()})).?);
        const svh = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&key, "layers.4.mlp.switch_mlp.{s}.g0.svh", .{role.suffix()})).?);
        try t.expectEqual(experts * tiles, pm.len);
        for (0..experts) |e| {
            layout.tileMajorInverse(u16, unpermuted, pm[e * tiles ..][0..tiles], in / 16, out / 16, rate.n);
            try ex.src.readExpertPublic(a, .mistral5, 4, false, role, e, in, out, weight);
            try format.reconstructPublic(a, unpermuted, suh[e * in ..][0..in], svh[e * out ..][0..out], in, out, rate, drv.default_expert_dec, decoded);
            var num: f64 = 0;
            var den: f64 = 0;
            for (weight, decoded) |w, bits| {
                const d = @as(f64, format.f16BitsToF32(bits)) - w;
                num += d * d;
                den += @as(f64, w) * w;
            }
            // K4 against the identity: a few percent of the weight's energy.
            try t.expect(den > 0 and @sqrt(num / den) < 0.15);
        }
    }
    try t.expectError(error.MissingTensor, ex.src.readExpertPublic(a, .mistral5, 4, false, .up, 0, lat, hid, weight));
}
