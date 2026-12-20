//! Shared profile-keyed held-load fixture for static-bill Cooler test suites.
//! Keeps one ledger load alive across tests sharing `(fixture, profile)` and wires `test_rest.held`
//! so every test starts with clean KV/SSM/request state and process teardown unloads cleanly.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model_mod = @import("../model.zig");
const bills_policy = @import("../billing/policy.zig");
const arch_handle = @import("handle.zig");
const arch_sched = @import("sched.zig");
const contract = @import("../cooler_contract_test.zig");
const VisionEncoder = @import("../media_types.zig").VisionEncoder;

const smp = std.heap.smp_allocator;

/// Wraps a contract's `prepare` to keep all experts resident in the stream.
pub fn Resident(comptime BaseContract: type) type {
    return struct {
        pub fn prepare(a: std.mem.Allocator, config: *model_mod.ModelConfig, dir: []const u8) !void {
            try BaseContract.prepare(a, config, dir);
            config.expert_resident = true;
            config.expert_cache_bytes = std.math.maxInt(u64) / 2;
        }
    };
}

pub fn loadOpenLight(ld: *contract.Load, comptime Contract: type, dir: []const u8) !?VisionEncoder {
    try ld.prepareOn(smp, Contract, dir, true);
    ld.config.test_skip_warm = true;
    try ld.loadServed(dir);
    return null;
}

pub fn loadServed(ld: *contract.Load, comptime Contract: type, dir: []const u8) !?VisionEncoder {
    try ld.prepareOn(smp, Contract, dir, true);
    try ld.loadServed(dir);
    return null;
}

pub fn loadVision(ld: *contract.Load, comptime Contract: type, dir: []const u8) !?VisionEncoder {
    try ld.prepareOn(smp, Contract, dir, true);
    ld.vision = true;
    try ld.load(dir);
    var tower = VisionEncoder.init(smp, ld.config, &ld.weights) catch |e| {
        ld.discard();
        return e;
    };
    ld.serve() catch |e| {
        tower.deinit();
        ld.discard();
        return e;
    };
    return tower;
}

pub const SavedFlags = struct {
    keep_hidden: bool,
    serves_requests: bool,
};

pub fn HeldFixture(comptime Hooks: type) type {
    const Profile = Hooks.Profile;

    return struct {
        pub const Held = struct {
            profile: Profile,
            dir: []u8,
            ld: *contract.Load,
            tower: ?VisionEncoder = null,
            config_hash: u64,
            sheet: contract.Sheet,
            keep_hidden: bool,
            serves_requests: bool,
        };

        var held_state: ?Held = null;

        pub fn currentProfile() ?Profile {
            return if (held_state) |*h| h.profile else null;
        }

        /// Returns the active held load for `profile`, releasing any prior held load of a different profile first.
        pub fn acquire(profile: Profile) !*Held {
            const dir = std.mem.span(std.c.getenv(Hooks.envOf(profile)) orelse return error.SkipZigTest);
            if (held_state) |*h| {
                if (h.profile == profile and std.mem.eql(u8, h.dir, dir)) return h;
            }
            releaseHeld();
            mlx.engine.close();
            mlx.engine.trim();

            const ld = try smp.create(contract.Load);
            errdefer smp.destroy(ld);
            var tower = try Hooks.loadProfile(smp, ld, profile, dir);
            errdefer {
                if (tower) |*t| t.deinit();
                _ = ld.close();
            }

            const name = try smp.dupe(u8, dir);
            errdefer smp.free(name);
            const flags = Hooks.captureFlags(ld);
            held_state = .{
                .profile = profile,
                .dir = name,
                .ld = ld,
                .tower = tower,
                .config_hash = configHash(&ld.config),
                .sheet = undefined,
                .keep_hidden = flags.keep_hidden,
                .serves_requests = flags.serves_requests,
            };

            const rest = @import("../test_rest.zig");
            rest.held = .{
                .holds = rest.held.holds + 1,
                .warm_skipped = rest.held.warm_skipped + @intFromBool(ld.xfm.warm_skipped),
                .rest = heldRest,
                .close = heldClose,
            };
            var none = std.Io.Writer.fixed(&.{});
            _ = heldRest(&none);
            held_state.?.sheet = contract.Sheet.now();
            return &held_state.?;
        }

        /// Unloads any currently held load so a test that must open, mutate, or fail its own fresh load starts clean.
        pub fn releaseHeld() void {
            const rest = @import("../test_rest.zig");
            if (held_state) |*h| {
                if (h.tower) |*t| t.deinit();
                _ = h.ld.close();
                smp.destroy(h.ld);
                smp.free(h.dir);
                held_state = null;
                rest.held = .{};
            } else if (rest.held.holds > 0) {
                if (rest.held.close) |close_fn| {
                    var none = std.Io.Writer.fixed(&.{});
                    _ = close_fn(&none);
                } else {
                    rest.held = .{};
                }
            }
        }

        fn configHash(config: *const model_mod.ModelConfig) u64 {
            return std.hash.Wyhash.hash(0, std.mem.asBytes(config));
        }

        fn heldRest(w: *std.Io.Writer) bool {
            const h = &(held_state orelse return false);
            var left = false;
            const open = mlx.engine.openDispatches();
            if (open != 0) {
                w.print(" {d} dispatches open beside the held loads;", .{open}) catch {};
                left = true;
            }
            if (configHash(&h.ld.config) != h.config_hash) {
                w.print(" the held load of {s} with its config changed;", .{std.fs.path.basename(h.dir)}) catch {};
                left = true;
            }
            const kv_cfg = bills_policy.kvCacheForLaunch(&h.ld.config, null).config;
            Hooks.resetModel(h.ld, .{ .keep_hidden = h.keep_hidden, .serves_requests = h.serves_requests }, kv_cfg);
            const turn = arch_handle.turnFor(h.ld.h, &h.ld.config);
            defer turn.end();
            h.ld.xfm.resetCache() catch {
                w.writeAll(" a held load's cache not reset;") catch {};
                left = true;
            };
            h.ld.xfm.cache.reinit(h.ld.config.num_hidden_layers, kv_cfg) catch {
                w.writeAll(" a held load's cache not made again;") catch {};
                left = true;
            };
            arch_sched.endRequest(&h.ld.config);
            const now = contract.Sheet.now();
            if (now.mapped != h.sheet.mapped or now.regions != h.sheet.regions) {
                w.print(" beside the held loads: {d} B mapped ({d} held), {d} owned regions ({d});", .{ now.mapped, h.sheet.mapped, now.regions, h.sheet.regions }) catch {};
                return true;
            }
            return left;
        }

        fn heldClose(w: *std.Io.Writer) bool {
            releaseHeld();
            const now = contract.Sheet.now();
            if (now.in_use == 0 and now.regions == 0 and now.open == 0) return false;
            w.print(" {d} B in use, {d} owned regions, {d} dispatches open after the held loads' unload;", .{ now.in_use, now.regions, now.open }) catch {};
            return true;
        }
    };
}
