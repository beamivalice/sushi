// Test root for the `inkling2` domain (`test-inkling2`), host tier only until the arch joins `arch/registry.zig`.
// Run with: zig test src/tests_inkling2.zig -lc
pub const log = @import("log.zig");

test {
    inline for (@import("inkling2/arch_tests.zig").host_tests) |file| _ = file;
}
