//! Transitional re-export shim for `src/expert_bias/bias_auto.zig` (Wave B1).
const impl = @import("../expert_bias/bias_auto.zig");

pub const RouterScoreKind = impl.RouterScoreKind;
pub const CacheBiasScale = impl.CacheBiasScale;
pub const samples_per_layer = impl.samples_per_layer;
pub const min_ratio_mult = impl.min_ratio_mult;
pub const max_ratio_mult = impl.max_ratio_mult;
pub const max_stored_ratio = impl.max_stored_ratio;
pub const min_mean_ratio = impl.min_mean_ratio;
pub const max_mean_ratio = impl.max_mean_ratio;
pub const sample_stride = impl.sample_stride;
pub const stallLimit = impl.stallLimit;
pub const cache_format_version = impl.cache_format_version;
pub const key = impl.key;
pub const keyV4 = impl.keyV4;
pub const Calibrator = impl.Calibrator;
pub const scaleProfile = impl.scaleProfile;
pub const scaleProfileInto = impl.scaleProfileInto;
pub const saveProfile = impl.saveProfile;
pub const saveProfileTo = impl.saveProfileTo;
pub const saveProfileV4 = impl.saveProfileV4;
pub const saveProfileToV4 = impl.saveProfileToV4;
pub const loadProfile = impl.loadProfile;
pub const loadProfileFrom = impl.loadProfileFrom;
pub const loadProfileV4 = impl.loadProfileV4;
pub const loadProfileFromV4 = impl.loadProfileFromV4;
pub const Adaptive = impl.Adaptive;
