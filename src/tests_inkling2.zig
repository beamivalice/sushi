// Test root for the `inkling2` domain (`test-inkling2`), host tier only until the arch joins `arch/registry.zig`.
// Run with: zig test src/tests_inkling2.zig -lc
pub const log = @import("log.zig");
pub const inkling2_config = @import("inkling2/inkling2_config.zig");

test {
    _ = inkling2_config;
}
