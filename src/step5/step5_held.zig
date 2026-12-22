//! Profile-keyed shared held load for `test-step5`, backed by `arch/held_fixture.zig`.
const std = @import("std");
const kv_quant = @import("../kv_quant.zig");
const held_fixture = @import("../arch/held_fixture.zig");
const contract = @import("../cooler_contract_test.zig");
const step5_contract = @import("step5_contract.zig");
const step5_state = @import("step5_state.zig");
const VisionEncoder = @import("../media_types.zig").VisionEncoder;

pub const Profile = enum {
    bf16_openLight,
    bf16_resident,
    bf16_mtp_resident,
    bf16_vision,
};

pub const ResidentStep5 = held_fixture.Resident(step5_contract);

pub fn envOf(profile: Profile) [:0]const u8 {
    return switch (profile) {
        .bf16_openLight, .bf16_resident, .bf16_vision => "STEP5_BF16_TINY",
        .bf16_mtp_resident => "STEP5_BF16_TINY_MTP",
    };
}

const HeldProfile = Profile;
const envForProfile = envOf;

const Hooks = struct {
    pub const Profile = HeldProfile;
    pub const envOf = envForProfile;

    pub fn loadProfile(_: std.mem.Allocator, ld: *contract.Load, profile: HeldProfile, dir: []const u8) !?VisionEncoder {
        return switch (profile) {
            .bf16_openLight => held_fixture.loadOpenLight(ld, step5_contract, dir),
            .bf16_resident, .bf16_mtp_resident => held_fixture.loadServed(ld, ResidentStep5, dir),
            .bf16_vision => held_fixture.loadVision(ld, step5_contract, dir),
        };
    }

    pub fn captureFlags(ld: *const contract.Load) held_fixture.SavedFlags {
        const m = step5_state.ofConst(ld.xfm).model.?;
        return .{ .keep_hidden = m.keep_hidden, .serves_requests = m.serves_requests };
    }

    pub fn resetModel(ld: *contract.Load, flags: held_fixture.SavedFlags, kv_cfg: kv_quant.KVQuantConfig) void {
        if (step5_state.ofConst(ld.xfm).model) |m| {
            m.bound = null;
            m.keep_hidden = flags.keep_hidden;
            m.serves_requests = flags.serves_requests;
            m.dropHidden();
            if (m.own.mtp_state.committed_pos > 0) m.own.mtp_state.empty();
            m.own.kv = kv_cfg;
        }
    }
};

const Fixture = held_fixture.HeldFixture(Hooks);

pub const Held = Fixture.Held;
pub const acquire = Fixture.acquire;
pub const releaseHeld = Fixture.releaseHeld;
