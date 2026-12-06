// Test root for the `inkling2` host tier (`zig build test-host -Dtest-step=test-host-inkling2`), until the arch joins
// `arch/registry.zig` and its `arch_tests.zig` `host_tests` ride `test-host-bills`. build.zig reads the imports below
// as text, one a line; keep them in step with `inkling2/arch_tests.zig`.
pub const log = @import("log.zig");

test {
    _ = @import("inkling2/inkling2_config.zig");
    _ = @import("inkling2/inkling2_census.zig");
    _ = @import("inkling2/inkling2_chat.zig");
}
