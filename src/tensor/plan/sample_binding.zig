//! Comptime sample-arena binding generator for Cooler architectures (`Bind(Spec)`).
//!
//! Eliminates the mechanical per-model forwarding glue around `sample_arena` (`begin`, `end`, `fail`,
//! `token`, `forced`, `mixes`, `makeInputs`, `draw`, `makeTokens`, `sampleRowsMax`, `initCached`,
//! `record`, grouped verdict probing, and joined sample probing) while keeping each architecture's
//! logit/head/drafter descriptors as a small typed struct.
const std = @import("std");
const mlx = @import("../../tensor.zig");
const exl3 = @import("sushi_trellis");
const sample_arena = @import("sample_arena.zig");
const sampler = @import("../../sampler.zig");

const Mix = sampler.Mix;
const Arr = mlx.mlx_array;

pub const GroupedVerdictSpec = struct {
    draft: usize,
    verify_cap: usize,
    logits_rows: c_int,
};

pub const FlatDrawn = union(enum) {
    step: Arr,
    sync: sampler.SampleResult,

    pub fn deinit(d: FlatDrawn) void {
        switch (d) {
            .step => |a| _ = mlx.mlx_array_free(a),
            .sync => {},
        }
    }
};

pub fn Bind(comptime Spec: type) type {
    const Model = Spec.Model;
    const Plans = Spec.Plans;
    const has_rounds = @hasDecl(Spec, "Rounds");
    const has_held_err = @hasDecl(Spec, "token_held_err");
    const has_grouped = has_rounds and @hasDecl(Spec, "groupedVerdictSpec");
    const has_joined = @hasDecl(Spec, "joined_samples") and Spec.joined_samples;

    return struct {
        pub const token_slots = sample_arena.token_slots;
        pub const max_verdict_rows: usize = Spec.max_verdict_rows;
        pub const max_group_verdict_rows: usize = if (@hasDecl(Spec, "max_group_verdict_rows"))
            Spec.max_group_verdict_rows
        else
            @intCast(exl3.project_rows.NAX_ROWS_MAX);
        pub const State = sample_arena.State;
        pub const Masks = sample_arena.Masks;
        pub const Probe = sample_arena.Probe;
        pub const Inputs = sample_arena.Inputs(max_verdict_rows);
        pub const Drawn = if (has_rounds) sample_arena.DrawnWith(Spec.Rounds.Verdict) else FlatDrawn;

        fn getPlans(m: *Model) ?*Plans {
            return if (comptime @hasDecl(Spec, "plansOf")) Spec.plansOf(m) else m.plans;
        }

        fn getStream(m: *const Model) mlx.mlx_stream {
            return if (comptime @hasDecl(Spec, "streamOf")) Spec.streamOf(m) else m.s;
        }

        fn getLogits(m: *const Model, p: ?*const Plans) Arr {
            return if (comptime @hasDecl(Spec, "logitsOf")) Spec.logitsOf(m, p) else m.logits_fixed[0].?;
        }

        fn ensureLogits(m: *Model, p: *Plans) !void {
            if (comptime @hasDecl(Spec, "ensureLogits")) {
                try Spec.ensureLogits(m, p);
            } else if (m.logits_fixed[0] == null) {
                try m.makeLogitsBlocks();
            }
        }

        pub fn begin(m: *Model, mix: Mix) !bool {
            const p = getPlans(m) orelse return false;
            return sample_arena.begin(&p.sample, &p.host, getStream(m), mix);
        }

        pub fn end(m: *Model) !void {
            try sample_arena.end(&getPlans(m).?.sample);
        }

        pub fn fail(m: *Model) void {
            sample_arena.fail(&getPlans(m).?.sample);
        }

        pub fn token(m: *Model, lazy: Arr) !Arr {
            const p = getPlans(m).?;
            if (comptime has_held_err) {
                return sample_arena.token(&p.sample, getStream(m), lazy) catch |e| switch (e) {
                    error.SampleTokenBlocksHeld => return Spec.token_held_err,
                    else => return e,
                };
            }
            return sample_arena.token(&p.sample, getStream(m), lazy);
        }

        pub fn forced(m: *Model, id: u32) !?Arr {
            const p = getPlans(m) orelse return null;
            if (comptime has_held_err) {
                return sample_arena.forced(&p.sample, getStream(m), id) catch |e| switch (e) {
                    error.SampleTokenBlocksHeld => return Spec.token_held_err,
                    else => return e,
                };
            }
            return sample_arena.forced(&p.sample, getStream(m), id);
        }

        pub fn mixes(gpa: std.mem.Allocator, st: *const State) ![]Mix {
            var solo = st.*;
            if (comptime max_verdict_rows > 0) {
                solo.rows_max = @min(st.rows_max, @as(u8, @intCast(max_verdict_rows)));
            }
            return sample_arena.mixes(gpa, &solo);
        }

        pub fn makeInputs(m: *Model, st: *const State, gpa: std.mem.Allocator, probe: Probe) !Inputs {
            return sample_arena.makeInputs(
                max_verdict_rows,
                Spec.token_cfg.flat_logits,
                getLogits(m, getPlans(m)),
                Spec.vocabOf(m),
                getStream(m),
                st,
                gpa,
                probe,
            );
        }

        pub fn draw(m: *Model, st: *State, in: *const Inputs, mix: Mix) !Drawn {
            if (comptime has_rounds) {
                return sample_arena.drawWith(
                    max_verdict_rows,
                    Spec.Rounds,
                    Spec.probe_mix_err,
                    getStream(m),
                    st,
                    in,
                    mix,
                );
            } else {
                const s = getStream(m);
                const vocab_u32 = Spec.vocabOf(m);
                switch (mix.entry) {
                    .step, .verdict => {
                        var sl_logits = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(sl_logits);
                        var target_logits = in.logits;
                        if (mix.rows > 1) {
                            const vocab: c_int = @intCast(vocab_u32);
                            try mlx.check(mlx.mlx_slice(
                                &sl_logits,
                                in.logits,
                                &[_]c_int{ 0, mix.rows - 1, 0 },
                                3,
                                &[_]c_int{ 1, mix.rows, vocab },
                                3,
                                &[_]c_int{ 1, 1, 1 },
                                3,
                                s,
                            ));
                            target_logits = sl_logits;
                        }
                        const step: sampler.Step = .{
                            .logits = target_logits,
                            .sampling = in.sampling,
                            .generated = in.generated,
                            .grammar = if (in.masks) |b| b[0..@as(usize, vocab_u32)] else null,
                        };
                        const kept = sample_arena.kept(st, s, try sampler.sampleStep(std.heap.page_allocator, step, s));
                        if (comptime has_held_err) {
                            return .{ .step = kept catch |e| switch (e) {
                                error.SampleTokenBlocksHeld => return Spec.token_held_err,
                                else => return e,
                            } };
                        }
                        return .{ .step = try kept };
                    },
                    .sync => return .{ .sync = try sampler.sampleToken(in.logits, in.sampling, in.generated, s) },
                }
            }
        }

        pub fn makeTokens(m: *Model, st: *State) !void {
            try sample_arena.makeTokens(st, getStream(m));
        }

        pub fn sampleRowsMax(m: *const Model, p: *const Plans) u8 {
            return Spec.rowsMax(m, p);
        }

        pub fn initCached(m: *Model, p: *Plans, masks: Masks) !void {
            try ensureLogits(m, p);
            const rows_max = Spec.rowsMax(m, p);
            try sample_arena.initState(Spec.token_cfg, &p.sample, Spec.vocabOf(m), getStream(m), masks, rows_max);
            p.sample.solo_rows_max = if (comptime max_verdict_rows > 0) @min(rows_max, @as(u8, @intCast(max_verdict_rows))) else rows_max;
        }

        pub fn record(m: *Model, p: *Plans, masks: Masks) !void {
            try ensureLogits(m, p);
            const logits = getLogits(m, p);
            const vocab = Spec.vocabOf(m);
            const s = getStream(m);
            const rows_max = Spec.rowsMax(m, p);
            try sample_arena.recordEnvelopes(
                max_verdict_rows,
                Spec.token_cfg,
                &p.sample,
                &p.narrow,
                p.alignment,
                p.guard,
                logits,
                vocab,
                s,
                p.gpa,
                masks,
                rows_max,
                m,
                draw,
            );
            errdefer p.sample.deinit();
            if (comptime has_grouped) {
                if (Spec.groupedVerdictSpec(m, p)) |g| {
                    const caps = sample_arena.groupedVerdictCaps(g.draft, g.verify_cap, p.joined, g.logits_rows, max_group_verdict_rows);
                    try sample_arena.recordGroupedVerdicts(
                        max_group_verdict_rows,
                        Spec.token_cfg,
                        Spec.Rounds,
                        logits,
                        vocab,
                        s,
                        p.gpa,
                        &p.narrow,
                        p.alignment,
                        p.guard,
                        caps.cap,
                        caps.v_max,
                        masks,
                    );
                }
            }
            if (comptime has_joined) {
                try sample_arena.recordJoinedSamples(
                    Spec.token_cfg.log_tag,
                    logits,
                    vocab,
                    s,
                    p.gpa,
                    &p.narrow,
                    p.alignment,
                    p.guard,
                    p.joined,
                    m.logits_rows,
                    p.sample.rows_max,
                    max_verdict_rows,
                    masks,
                );
            }
        }
    };
}
