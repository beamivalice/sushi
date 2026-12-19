//! Thin re-export of `src/kernels/fast6_g1_tables.zig`.
const impl = @import("kernels/fast6_g1_tables.zig");
pub const EBCH128_Q_U16 = impl.EBCH128_Q_U16;
pub const BOOK_G1C_SIGNED_I8 = impl.BOOK_G1C_SIGNED_I8;
pub const wordsForK = impl.wordsForK;
pub const kFromWords = impl.kFromWords;
pub const ebch128Sub16Mask = impl.ebch128Sub16Mask;
pub const decodeBlock128 = impl.decodeBlock128;
pub const MSL_HEADER = impl.MSL_HEADER;
pub const MSL_GEMV_HEADER = impl.MSL_GEMV_HEADER;
pub const MSL_SG8X8_HEADER = impl.MSL_SG8X8_HEADER;
