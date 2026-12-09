//! Compatibility re-export of the flat CAS blob store (`src/prefix/store.zig`)
//! for callers outside the prefix-store migration (e.g. `disk_placement.zig`).

const store = @import("prefix/store.zig");

pub const Vfs = store.Store;
pub const Store = store.Store;
pub const Dir = store.Dir;
pub const Options = store.Options;
pub const Stat = store.Stat;
pub const DirEntry = store.DirEntry;
pub const Segment = store.Segment;
pub const Payload = store.Payload;
pub const OwnedPayload = store.OwnedPayload;
pub const HoldMode = store.HoldMode;
pub const Ticket = store.Ticket;
pub const Landed = store.Landed;
pub const Kind = store.Kind;
pub const KindStats = store.KindStats;
pub const Recovery = store.Recovery;
pub const Gate = store.Gate;
pub const UNTAGGED = store.UNTAGGED;
pub const BYTE_BLOCK = store.BYTE_BLOCK;
pub const state_record_bytes = store.state_record_bytes;
pub const max_open_packs = store.max_open_packs;
pub const byteSegments = store.byteSegments;
