//! Suite registry for `litegpu-test`: `shared` + per-`arch` suites.
//! Adding a new architecture suite (`glm5`, `mimo2`, `step5`, `hy4flash`, ...) requires
//! only adding `suite_<arch>.zig` and appending one entry below.
const h = @import("harness.zig");
const suite_shared = @import("suite_shared.zig");
const suite_dsv41 = @import("suite_dsv41.zig");
const suite_qwen4 = @import("suite_qwen4.zig");

pub const suites = [_]h.SuiteSpec{
    suite_shared.suite,
    suite_dsv41.suite,
    suite_qwen4.suite,
};
