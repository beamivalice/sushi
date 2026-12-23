//! Minimal Bento facade for `test-deepseek-generate` (`dsv41_loop_wire_test.zig`),
//! exposing only the DSV41 fold/pack helpers without compiling the other arch encoders,
//! `bento/tune/*`, or `bento/cli.zig`.
pub const pack = @import("core/pack.zig");
pub const dsv41_loop_fold = @import("arch/dsv41_loop_fold.zig");
pub const dsv41_dspark_fold = @import("arch/dsv41_dspark_fold.zig");
