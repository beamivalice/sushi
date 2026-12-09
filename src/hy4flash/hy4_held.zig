//! Profile-keyed shared held load for `test-hy4`, backed by `arch/held_fixture.zig`.
const std = @import("std");
const model_mod = @import("../model.zig");
const sampler = @import("../sampler.zig");
const kv_quant = @import("../kv_quant.zig");
const held_fixture = @import("../arch/held_fixture.zig");
const contract = @import("../cooler_contract_test.zig");
const hy4_contract = @import("hy4_contract.zig");
const hy4_load = @import("hy4_load.zig");
const VisionEncoder = @import("../vision.zig").VisionEncoder;

const io = std.Io.Threaded.global_single_threaded.io();

pub const Profile = enum {
    stq_openLight,
    stq_resident,
    stq_drafting_suppress,
    bf16_openLight,
    bf16_vision,
};

/// Experts resident in the stream so concurrent decode rows join into `batchedForward`, DFly2 kept when shipped.
pub const ResidentHy4 = held_fixture.Resident(hy4_contract);

/// Experts resident without the expert stream, DFly2 kept where the pack ships it.
pub const Drafting = struct {
    pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
        config.expert_streaming = false;
        config.expert_source_dir = try a.dupe(u8, dir);
        config.stream_mtp_head = hy4_load.shipsHead(io, a, dir);
    }
};

pub fn envOf(profile: Profile) [:0]const u8 {
    return switch (profile) {
        .stq_openLight, .stq_resident, .stq_drafting_suppress => "HY4_STQ_TINY",
        .bf16_openLight, .bf16_vision => "HY4_BF16_TINY",
    };
}

const HeldProfile = Profile;
const envForProfile = envOf;

const Hooks = struct {
    pub const Profile = HeldProfile;
    pub const envOf = envForProfile;

    pub fn loadProfile(smp: std.mem.Allocator, ld: *contract.Load, profile: HeldProfile, dir: []const u8) !?VisionEncoder {
        return switch (profile) {
            .stq_openLight, .bf16_openLight => held_fixture.loadOpenLight(ld, hy4_contract, dir),
            .stq_resident => held_fixture.loadServed(ld, ResidentHy4, dir),
            .stq_drafting_suppress => blk: {
                try ld.prepareOn(smp, Drafting, dir, true);
                ld.config.test_skip_warm = true;
                try ld.load(dir);
                errdefer ld.discard();
                const vocab: usize = ld.xfm.config.vocab_size;
                ld.xfm.suppress_mask = try sampler.buildSuppressMask(&.{ 5, 9 }, 0, vocab, ld.xfm.outStream());
                try ld.serve();
                break :blk null;
            },
            .bf16_vision => held_fixture.loadVision(ld, hy4_contract, dir),
        };
    }

    pub fn captureFlags(ld: *const contract.Load) held_fixture.SavedFlags {
        const m = ld.xfm.arch_state.hy4flash.model.?;
        return .{ .keep_hidden = m.keep_hidden, .serves_requests = m.serves_requests };
    }

    pub fn resetModel(ld: *contract.Load, flags: held_fixture.SavedFlags, kv_cfg: kv_quant.KVQuantConfig) void {
        if (ld.xfm.arch_state.hy4flash.model) |m| {
            m.bound = null;
            m.own_lent = false;
            m.keep_hidden = flags.keep_hidden;
            m.serves_requests = flags.serves_requests;
            m.own.kv = kv_cfg;
        }
    }
};

const Fixture = held_fixture.HeldFixture(Hooks);

pub const Held = Fixture.Held;
pub const currentProfile = Fixture.currentProfile;
pub const acquire = Fixture.acquire;
pub const releaseHeld = Fixture.releaseHeld;
