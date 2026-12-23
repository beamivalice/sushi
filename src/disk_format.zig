//! The SSD record's wire format, apart from the files it lives in: the safetensors header a tensor
//! file starts with, and the `meta.json` manifest an entry directory is described by. A cache
//! written by an older binary restores through this code, so a byte here changes only with a
//! manifest version (`docs/engine-prefix-cache.md`, "SSD record format"). Host tier: no MLX array.

const std = @import("std");
const kv_quant = @import("kv_quant_config.zig");
const expectError = @import("test_expect.zig").expectError;

/// One persisted ring restore point: the ringed layers' rows `[pos - rows, pos)`.
pub const RingFile = struct { pos: u32, rows: u32, bytes: u64 };

/// v4 spec-snapshot metadata for the MTP committed-history cache.
/// The tensors live in the entry's ONE `spec.safetensors` file, keyed `m{layer}.*`.
pub const SpecMeta = struct {
    /// Absolute trunk position the snapshot's index 0 represents.
    base: u64,
    /// Positions persisted (the snapshot's logical length).
    step: u32,
    /// Layer count of the source cache — a restore target with a different
    /// count declines (KVCache.restore asserts equal lengths).
    layers: u32,
    quant: kv_quant.KVQuantConfig,
    /// v5, in-checkpoint MTP head only: the head's QSA aux half in the same sidecar. Null = a
    /// head-only miss at restore; the trunk entry is unaffected.
    head: ?SpecHeadMeta = null,
};

/// v12: one whole segment of a growing sidecar's rows, as written: its size and a Wyhash of its file image,
/// which lets a later commit holding the same bytes keep or link the file instead of writing it again.
pub const SideSeg = struct { bytes: u64, hash: u64 };

/// Marks a head sidecar records. The length is part of the record, so the format owns it and the arch that
/// keeps the marks (`QSA_HEAD_MARKS_MAX`) takes it from here.
pub const HEAD_MARKS_MAX: usize = 32;

/// v5 head half of a `SpecMeta`: the scalars the head's position bookkeeping needs.
pub const SpecHeadMeta = struct {
    /// Absolute position of the head's key row 0 (the head's `pos_base`).
    pos_base: i32,
    ratio: i32,
    pooled: bool,
    rows: i32 = 0,
    /// v8: head rows the sidecar carries a QSA leftover for, ascending — the trunk's
    /// checkpoint positions. Tensor `<prefix>h.lv<i>` holds the i-th. Inline: an IndexEntry
    /// is scanned and copied by value.
    marks: [HEAD_MARKS_MAX]i32 = @splat(0),
    mark_count: u8 = 0,
};

pub const IndexEntry = struct {
    /// Directory id — the `e<id>` component.
    id: u64,
    /// Full committed token sequence (prompt ++ generated). Owned.
    tokens: []u32,
    /// Cached non-zero Wyhash of `tokens` (`hashTokens(tokens)`); 0 = uninitialized / synthetic literal.
    tokens_hash: u64 = 0,
    /// KV positions actually persisted (== snapshot `step` at commit; may be
    /// tokens.len - 1 when the final sampled token was never forwarded).
    kv_len: u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    /// Total on-disk bytes (chunks + tokens.bin + meta).
    bytes: u64,
    /// Per-chunk file sizes recorded at commit (meta.json "chunk_bytes").
    /// The scan validates actual file sizes against these and clamps kv_len
    /// to the last contiguous valid chunk — a kill -9 mid-flush truncates a
    /// chunk, and restoring it would poison the cache. Owned.
    chunk_bytes: []u64,
    /// Backing allocation capacity when `chunk_bytes` was shrunk in place without reallocating; 0 means `chunk_bytes.len`.
    chunk_bytes_cap: usize = 0,
    /// The first `inherited_chunks` chunk files are hard links into a donor entry's chunks;
    /// this entry never billed them. meta.json v6 `inherited_chunks`; 0 on older manifests.
    inherited_chunks: u32 = 0,
    /// Phase 3: persisted SSM checkpoint positions (sorted ascending; empty
    /// for pure-attention entries) and per-file byte sizes (parallel array —
    /// the same kill -9 salvage role as `chunk_bytes`: the scan drops
    /// individual positions whose file size mismatches). Owned.
    ssm_positions: []u32,
    ssm_positions_cap: usize = 0,
    ssm_bytes: []u64,
    ssm_bytes_cap: usize = 0,
    /// v4: spec-snapshot sidecar (`spec.safetensors`) byte size; 0 = none.
    /// The same kill -9 salvage as chunks — a size mismatch at scan drops the
    /// SPEC only (a restore then starts blind), never the entry.
    spec_bytes: u64 = 0,
    /// v4: MTP committed history persisted in the spec sidecar. DRAFT-side
    /// state — a missing or dropped snap costs acceptance on the first reused
    /// turn, never a token.
    spec_mtp: ?SpecMeta = null,
    /// v12: the MTP history's whole segments `p<j>.safetensors`, in order, ahead of the rows the sidecar keeps; the
    /// first `spec_segs_inherited` are hard links into a donor entry's, which this entry never billed. Owned.
    spec_segs: []SideSeg = &.{},
    spec_segs_inherited: u32 = 0,
    /// A background write for this entry failed: never matched, never a donor, never reported
    /// complete; the next commit reclaims its directory. Not persisted (`scan` re-validates).
    poisoned: bool = false,
    qsa_history_bytes: u64 = 0,
    qsa_history_rows: u32 = 0,
    inherited_qsa: bool = false,
    /// Whether `qsa.safetensors` carries a pooled QSA indexer bank (`l{i}.pooled`). False on
    /// entries with no `qsa.safetensors` or non-QSA looped entries carrying extra-pass K/V only.
    qsa_has_pooled: bool = false,
    /// v12: the QSA history's whole segments `q<j>.safetensors` ahead of the rows `qsa.safetensors` keeps, as
    /// `spec_segs`. Owned.
    qsa_segs: []SideSeg = &.{},
    qsa_segs_inherited: u32 = 0,
    /// v11: bytes of each row segment `g<n>.safetensors`, in order, and the tokens a segment spans. Empty for
    /// an entry whose restore points hold their own rows.
    grown: []u64 = &.{},
    grown_cap: usize = 0,
    grown_span: u32 = 0,
    /// The first `inherited_grown` of them are hard links into a donor entry's: this entry never billed them.
    inherited_grown: u32 = 0,
    /// v9: the ringed layers' restore points (`r{pos}.safetensors`), ascending; empty for an
    /// entry whose layers all hold the prefix. A ringed entry restores only at one of them. Owned.
    rings: []RingFile = &.{},
    rings_cap: usize = 0,
    /// v10: the media chain this record's rows were computed under (`prefix_cache.MediaSpan`), as
    /// its last block's key, and the first media placeholder in `tokens`. 0 / null = no media row,
    /// which is what every pre-v10 record is. A lookup hands the tier per-entry limits
    /// (`MediaLimits`) computed from these by the one owner of the rule,
    /// `prefix_cache.crossKeyBoundary`; a commit applies that rule with no chain (`commitShares`).
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    /// v13: bytes of this entry's SSD page-offload sidecar (`<root>/kvp/e<id>.kvp` + `.kvi`), the KV pages the
    /// offload engine spilled and that a restore reads in place; 0 = none. NOT part of `bytes` / `total_bytes`: the
    /// tier bills them apart (`kvp_live_bytes`) and the scan drops the sidecar when its files do not match.
    kvp_bytes: u64 = 0,
    /// v13: the sealed entry whose pages this sidecar's first pages are, read through; 0 = a stand-alone sidecar.
    /// An entry other sidecars chain on is never evicted before them.
    kvp_base: u64 = 0,
    /// In-process LRU stamp; seeded from meta.json mtime order at scan.
    last_used: u64,
    /// Read-only hit bumped `last_used` in memory without rewriting `meta.json`; flushed as a VFS `.touch` on shutdown.
    meta_dirty: bool = false,

    /// Cached hash of `self.tokens` (O(1) when populated by load/persist/cut; falls back to `hashTokens` for synthetic literals).
    pub fn tokensHash(self: *const IndexEntry) u64 {
        return if (self.tokens_hash != 0) self.tokens_hash else hashTokens(self.tokens);
    }
};

/// Non-zero Wyhash of a token sequence (OR'd with 1 so 0 remains the uninitialized sentinel on `IndexEntry.tokens_hash`).
pub fn hashTokens(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens)) | 1;
}

/// Returns the full backing allocation for an owned slice whose logical length may have been shrunk in place
/// after a failed shrink `realloc`. `cap == 0` means `slice.len` is the exact backing capacity.
pub fn fullSlice(comptime T: type, slice: []T, cap: usize) []T {
    std.debug.assert(cap == 0 or cap >= slice.len);
    const full_len = if (cap == 0) slice.len else cap;
    return slice.ptr[0..full_len];
}

/// Frees an owned slice (using its full backing allocation) and resets both fields.
pub fn freeOwned(comptime T: type, allocator: std.mem.Allocator, slice: *[]T, cap: *usize) void {
    const full = fullSlice(T, slice.*, cap.*);
    if (full.len > 0) allocator.free(full);
    slice.* = &.{};
    cap.* = 0;
}

/// Replaces an owned slice with a newly allocated slice (whose capacity equals `new_slice.len`), freeing the old one.
pub fn replaceOwned(comptime T: type, allocator: std.mem.Allocator, slice: *[]T, cap: *usize, new_slice: []T) void {
    freeOwned(T, allocator, slice, cap);
    slice.* = new_slice;
    cap.* = 0;
}

/// Shrinks an owned slice to `new_len` (`<= slice.len`). Frees directly when `new_len == 0`; otherwise attempts
/// `realloc` on the full allocation and falls back to shrinking logical length while remembering the full capacity
/// in `cap.*` so `freeOwned` always returns the exact original allocation size to the allocator.
pub fn shrinkOwned(comptime T: type, allocator: std.mem.Allocator, slice: *[]T, cap: *usize, new_len: usize) void {
    std.debug.assert(new_len <= slice.len);
    if (new_len == 0) {
        freeOwned(T, allocator, slice, cap);
        return;
    }
    if (new_len == slice.len) return;
    const full = fullSlice(T, slice.*, cap.*);
    if (allocator.realloc(full, new_len)) |shrunk| {
        slice.* = shrunk;
        cap.* = 0;
    } else |_| {
        slice.* = full[0..new_len];
        cap.* = full.len;
    }
}

/// The newest manifest version this reader restores; an older one just carries none of the newer state.
pub const META_VERSION_MAX: u64 = 13;

/// The lowest manifest version that describes this entry. The version is a compatibility
/// claim: an older reader accepts only 2..4, so stamping v6 unconditionally made a binary
/// downgrade discard the whole tier. v6 = inherited chunks, v5 = the MTP head's QSA half.
pub fn metaVersionFor(e: IndexEntry) u8 {
    // v13: an older reader would restore the entry without the sidecar's pages and bill none of its bytes.
    if (e.kvp_bytes > 0) return 13;
    // v12: an older reader would take the sidecar's tail rows for the whole history.
    if (e.spec_segs.len > 0 or e.qsa_segs.len > 0) return 12;
    // v11: an older reader would look for rows in the point files, which keep only the ones past the segments.
    if (e.grown.len > 0) return 11;
    // v10: an older reader knows no media identity, so it would hand a text prompt rows that
    // only this record's pixels explain. Dropping the record is the only safe read.
    if (e.vision_key != 0) return 10;
    // v9: an older reader would restore the chunks alone, leaving the ringed layers empty.
    if (e.rings.len > 0) return 9;
    if (e.qsa_history_rows > 0 or e.qsa_history_bytes > 0) return 8;
    if (e.spec_mtp) |m| if (m.head) |h| if (h.mark_count > 0) return 8;
    if (e.inherited_chunks > 0) return 6;
    if (e.spec_mtp) |m| if (m.head != null) return 5;
    return 4;
}

/// The meta.json body; one renderer for the synchronous and the staged path.
pub fn renderMeta(a: std.mem.Allocator, out: *std.ArrayList(u8), e: IndexEntry, chunk_tokens: u32) !void {
    try out.print(
        a,
        "{{\"v\":{d},\"kv_len\":{d},\"tokens\":{d},\"has_tools\":{},\"scheme\":\"{s}\",\"bits\":{d},\"group_size\":{d},\"chunk_tokens\":{d},\"inherited_chunks\":{d},\"bytes\":{d},\"chunk_bytes\":[",
        .{
            metaVersionFor(e),
            e.kv_len,
            e.tokens.len,
            e.has_tools,
            @tagName(e.quant.scheme),
            e.quant.bits,
            e.quant.group_size,
            chunk_tokens,
            e.inherited_chunks,
            e.bytes,
        },
    );
    for (e.chunk_bytes, 0..) |cb, i| {
        if (i > 0) try out.appendSlice(a, ",");
        try out.print(a, "{d}", .{cb});
    }
    // v3: SSM checkpoints as [{pos,bytes},...] (sorted ascending).
    try out.appendSlice(a, "],\"ssm\":[");
    for (e.ssm_positions, e.ssm_bytes, 0..) |pos, sz, i| {
        if (i > 0) try out.appendSlice(a, ",");
        try out.print(a, "{{\"pos\":{d},\"bytes\":{d}}}", .{ pos, sz });
    }
    try out.appendSlice(a, "]");
    if (e.grown.len > 0) {
        try out.print(a, ",\"grown\":{{\"span\":{d},\"inherited\":{d},\"bytes\":[", .{ e.grown_span, e.inherited_grown });
        for (e.grown, 0..) |gb, i| {
            if (i > 0) try out.appendSlice(a, ",");
            try out.print(a, "{d}", .{gb});
        }
        try out.appendSlice(a, "]}");
    }
    if (e.rings.len > 0) {
        try out.appendSlice(a, ",\"ring\":[");
        for (e.rings, 0..) |r, i| {
            if (i > 0) try out.appendSlice(a, ",");
            try out.print(a, "{{\"pos\":{d},\"rows\":{d},\"bytes\":{d}}}", .{ r.pos, r.rows, r.bytes });
        }
        try out.appendSlice(a, "]");
    }
    // v10: the media chain the rows were computed under. `start` is absent when the record
    // holds no media row, which is every record an older binary wrote.
    if (e.vision_key != 0) {
        try out.print(a, ",\"media\":{{\"key\":\"{x}\"", .{e.vision_key});
        if (e.media_start) |ms| try out.print(a, ",\"start\":{d}", .{ms});
        try out.appendSlice(a, "}");
    }
    if (e.qsa_history_rows > 0 or e.qsa_history_bytes > 0) {
        try out.print(a, ",\"qsa_history\":{{\"bytes\":{d},\"rows\":{d},\"inherited\":{}", .{
            e.qsa_history_bytes,
            e.qsa_history_rows,
            e.inherited_qsa,
        });
        if (!e.qsa_has_pooled) try out.appendSlice(a, ",\"pooled\":false");
        if (e.qsa_segs.len > 0) try writeSegsJson(a, out, e.qsa_segs, e.qsa_segs_inherited);
        try out.appendSlice(a, "}");
    }
    // v4: spec snapshots (MTP history); a size mismatch drops only the spec.
    if ((e.spec_bytes > 0 and e.spec_mtp != null) or e.spec_segs.len > 0) {
        try out.print(a, ",\"spec\":{{\"bytes\":{d}", .{e.spec_bytes});
        if (e.spec_segs.len > 0) try writeSegsJson(a, out, e.spec_segs, e.spec_segs_inherited);
        if (e.spec_mtp) |sm| try writeSpecMetaJson(a, out, "mtp", sm);
        try out.appendSlice(a, "}");
    }
    // v13: the page-offload sidecar's size and the entry it chains on.
    if (e.kvp_bytes > 0) try out.print(a, ",\"kvp\":{{\"bytes\":{d},\"base\":{d}}}", .{ e.kvp_bytes, e.kvp_base });
    try out.appendSlice(a, "}");
}

/// `"segs":{"inherited":n,"files":[[bytes,"hash"],...]}`; the hash is hex, past JSON's i64.
fn writeSegsJson(a: std.mem.Allocator, out: *std.ArrayList(u8), segs: []const SideSeg, inherited: u32) !void {
    try out.print(a, ",\"segs\":{{\"inherited\":{d},\"files\":[", .{inherited});
    for (segs, 0..) |sg, i| {
        if (i > 0) try out.appendSlice(a, ",");
        try out.print(a, "[{d},\"{x}\"]", .{ sg.bytes, sg.hash });
    }
    try out.appendSlice(a, "]}");
}

/// One `[bytes, "hash"]` item of a `segs` list; null for a malformed one, which ends the list's read there.
pub fn segItem(v: std.json.Value) ?SideSeg {
    if (v != .array or v.array.items.len != 2) return null;
    const bytes = valueU64(v.array.items[0]) orelse return null;
    const hv = v.array.items[1];
    if (hv != .string) return null;
    return .{ .bytes = bytes, .hash = std.fmt.parseInt(u64, hv.string, 16) catch return null };
}

/// A `segs` section: the files as listed and how many lead as hard links.
pub const SegsMeta = struct { files: []const std.json.Value, inherited: u32 };

fn parseSegs(obj: std.json.ObjectMap) ?SegsMeta {
    const v = obj.get("segs") orelse return null;
    if (v != .object) return null;
    const files = v.object.get("files") orelse return null;
    if (files != .array) return null;
    return .{ .files = files.array.items, .inherited = jsonInt(u32, v.object, "inherited") orelse return null };
}

pub fn writeSpecMetaJson(a: std.mem.Allocator, w: *std.ArrayList(u8), name: []const u8, sm: SpecMeta) !void {
    try w.print(a, ",\"{s}\":{{\"base\":{d},\"step\":{d},\"layers\":{d},\"scheme\":\"{s}\",\"bits\":{d},\"group_size\":{d}", .{
        name, sm.base, sm.step, sm.layers, @tagName(sm.quant.scheme), sm.quant.bits, sm.quant.group_size,
    });
    if (sm.head) |h| {
        try w.print(a, ",\"head\":{{\"pos_base\":{d},\"ratio\":{d},\"pooled\":{s},\"rows\":{d}", .{
            h.pos_base, h.ratio, if (h.pooled) "true" else "false", h.rows,
        });
        if (h.mark_count > 0) {
            try w.appendSlice(a, ",\"marks\":[");
            for (h.marks[0..h.mark_count], 0..) |pos, i| {
                if (i > 0) try w.appendSlice(a, ",");
                try w.print(a, "{d}", .{pos});
            }
            try w.appendSlice(a, "]");
        }
        try w.appendSlice(a, "}");
    }
    try w.appendSlice(a, "}");
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    return valueU64(v);
}

/// A manifest integer that is not negative.
pub fn valueU64(v: std.json.Value) ?u64 {
    if (v != .integer) return null;
    if (v.integer < 0) return null;
    return @intCast(v.integer);
}

/// A manifest scalar narrowed to the field that will hold it. meta.json is on disk and
/// hand-editable, so a value that does not fit drops its record rather than being cast.
fn jsonInt(comptime T: type, obj: std.json.ObjectMap, key: []const u8) ?T {
    const v = obj.get(key) orelse return null;
    if (v != .integer) return null;
    return std.math.cast(T, v.integer);
}

/// The KV quant config a manifest describes, or null when it is not one this build can hold.
fn manifestQuant(obj: std.json.ObjectMap) ?kv_quant.KVQuantConfig {
    const scheme_v = obj.get("scheme") orelse return null;
    if (scheme_v != .string) return null;
    const scheme = std.meta.stringToEnum(kv_quant.Scheme, scheme_v.string) orelse return null;
    // A dense entry may still name a width: a latent-row layout keys its kv8 and kv6 rows so.
    if (scheme == .off) return .{ .scheme = .off, .bits = jsonInt(u8, obj, "bits") orelse 0, .group_size = jsonInt(u32, obj, "group_size") orelse 0 };
    if (scheme == .sym_i8) {
        const bits = jsonInt(u8, obj, "bits") orelse return null;
        const gs = jsonInt(u32, obj, "group_size") orelse return null;
        if (bits != 8 or gs != kv_quant.KVQuantConfig.sym_i8_group_size) return null;
        return kv_quant.KVQuantConfig.symI8();
    }
    if (scheme != .affine) return null;
    const bits = jsonInt(u8, obj, "bits") orelse return null;
    if (!kv_quant.KVQuantConfig.supportedBits(bits)) return null;
    const gs = jsonInt(u32, obj, "group_size") orelse return null;
    if (gs == 0) return null;
    var q = kv_quant.KVQuantConfig.affine(bits);
    q.group_size = gs;
    return q;
}

pub fn parseSpecMeta(obj: std.json.ObjectMap, key: []const u8) ?SpecMeta {
    const v = obj.get(key) orelse return null;
    if (v != .object) return null;
    const o = v.object;
    const base = jsonU64(o, "base") orelse return null;
    const step = jsonInt(u32, o, "step") orelse return null;
    const layers = jsonInt(u32, o, "layers") orelse return null;
    if (step == 0 or step > std.math.maxInt(c_int) or layers == 0) return null;
    const quant = manifestQuant(o) orelse return null;
    // v5 head half; absent on every earlier manifest.
    var head: ?SpecHeadMeta = null;
    if (o.get("head")) |hv| head_blk: {
        if (hv != .object) break :head_blk;
        const ho = hv.object;
        const pb = jsonInt(i32, ho, "pos_base") orelse break :head_blk;
        const ratio = jsonInt(i32, ho, "ratio") orelse break :head_blk;
        if (ratio == 0) break :head_blk;
        const pooled_v = ho.get("pooled") orelse break :head_blk;
        if (pooled_v != .bool) break :head_blk;
        const rows = jsonInt(i32, ho, "rows") orelse 0;
        var hm: SpecHeadMeta = .{ .pos_base = pb, .ratio = ratio, .pooled = pooled_v.bool, .rows = rows };
        // v8 leftovers; absent on every earlier manifest.
        if (ho.get("marks")) |mv| {
            if (mv == .array) {
                for (mv.array.items) |iv| {
                    if (iv != .integer or hm.mark_count == HEAD_MARKS_MAX) break;
                    hm.marks[hm.mark_count] = std.math.cast(i32, iv.integer) orelse break;
                    hm.mark_count += 1;
                }
            }
        }
        head = hm;
    }
    return .{ .base = base, .step = step, .layers = layers, .quant = quant, .head = head };
}

/// The row segments a v11 manifest lists. `inherited` is null when the field is missing or does not fit, which
/// ends the read of the section there: the segments are listed but none is validated.
pub const GrownMeta = struct { span: u32, bytes: []const std.json.Value, inherited: ?u32 };

pub const QsaHistoryMeta = struct { bytes: u64, rows: u32, inherited: bool, pooled: bool = true, segs: ?SegsMeta = null };

/// The spec sidecar's recorded size and MTP snapshot metadata; `mtp` may be null.
pub const SpecSidecar = struct { bytes: u64, mtp: ?SpecMeta, segs: ?SegsMeta = null };

pub const MediaMeta = struct { key: u64, start: u32 };

/// The v13 page-offload sidecar a manifest records.
pub const KvpMeta = struct { bytes: u64, base: u64 };

/// What a manifest says, before any file is checked against it. The lists borrow the parsed JSON.
pub const Manifest = struct {
    version: u64,
    inherited_chunks: u64,
    kv_len: u64,
    tokens: u64,
    chunk_tokens: u64,
    has_tools: bool,
    chunk_bytes: []const std.json.Value,
    quant: kv_quant.KVQuantConfig,
    grown: ?GrownMeta,
    ssm: []const std.json.Value,
    ring: []const std.json.Value,
    qsa_history: ?QsaHistoryMeta,
    spec: ?SpecSidecar,
    media: ?MediaMeta,
    kvp: ?KvpMeta = null,
};

/// Null when the manifest is not one this build can restore: an unknown version, a missing or ill-typed
/// required field, or a media identity that names no boundary.
pub fn parseManifest(obj: std.json.ObjectMap) ?Manifest {
    const version = jsonU64(obj, "v") orelse return null;
    if (version < 2 or version > META_VERSION_MAX) return null;
    const kv_len = jsonU64(obj, "kv_len") orelse return null;
    const n_tokens = jsonU64(obj, "tokens") orelse return null;
    const chunk_tokens = jsonU64(obj, "chunk_tokens") orelse return null;
    const has_tools_v = obj.get("has_tools") orelse return null;
    if (has_tools_v != .bool) return null;
    const chunk_bytes_v = obj.get("chunk_bytes") orelse return null;
    if (chunk_bytes_v != .array) return null;
    const quant = manifestQuant(obj) orelse return null;

    var grown: ?GrownMeta = null;
    if (obj.get("grown")) |gv| grown_blk: {
        if (gv != .object) break :grown_blk;
        const span = jsonInt(u32, gv.object, "span") orelse break :grown_blk;
        const list_v = gv.object.get("bytes") orelse break :grown_blk;
        if (list_v != .array or span == 0) break :grown_blk;
        grown = .{ .span = span, .bytes = list_v.array.items, .inherited = jsonInt(u32, gv.object, "inherited") };
    }

    var ssm: []const std.json.Value = &.{};
    if (obj.get("ssm")) |v| if (v == .array) {
        ssm = v.array.items;
    };
    var ring: []const std.json.Value = &.{};
    if (obj.get("ring")) |v| if (v == .array) {
        ring = v.array.items;
    };

    var qsa_history: ?QsaHistoryMeta = null;
    if (obj.get("qsa_history")) |qh_v| qh_blk: {
        if (qh_v != .object) break :qh_blk;
        const qo = qh_v.object;
        const bytes = jsonU64(qo, "bytes") orelse break :qh_blk;
        const rows = jsonInt(u32, qo, "rows") orelse break :qh_blk;
        const inh_v = qo.get("inherited");
        const pooled_v = qo.get("pooled");
        const pooled = if (pooled_v) |pv| (if (pv == .bool) pv.bool else true) else true;
        qsa_history = .{ .bytes = bytes, .rows = rows, .inherited = inh_v != null and inh_v.? == .bool and inh_v.?.bool, .pooled = pooled, .segs = parseSegs(qo) };
    }

    var spec: ?SpecSidecar = null;
    if (obj.get("spec")) |spec_v| spec_blk: {
        if (spec_v != .object) break :spec_blk;
        const so = spec_v.object;
        const bytes = jsonU64(so, "bytes") orelse break :spec_blk;
        spec = .{ .bytes = bytes, .mtp = parseSpecMeta(so, "mtp"), .segs = parseSegs(so) };
    }

    // v13: a sidecar section without its size is as good as none.
    var kvp: ?KvpMeta = null;
    if (obj.get("kvp")) |kv| kvp_blk: {
        if (kv != .object) break :kvp_blk;
        const bytes = jsonU64(kv.object, "bytes") orelse break :kvp_blk;
        kvp = .{ .bytes = bytes, .base = jsonU64(kv.object, "base") orelse 0 };
    }

    // A record claiming media must say where it starts: a key without a boundary would be matched by
    // nothing (`crossKeyBoundary` needs one of the two), so the pair is read together or neither is.
    var media: ?MediaMeta = null;
    if (obj.get("media")) |mv| {
        if (mv != .object) return null;
        // Hex, not a number: a Wyhash key runs past JSON's i64 and `std.json` hands those
        // back as `.number_string`, which would have dropped half of all media records.
        const key_v = mv.object.get("key") orelse return null;
        if (key_v != .string) return null;
        const key = std.fmt.parseInt(u64, key_v.string, 16) catch return null;
        const start = jsonInt(u32, mv.object, "start") orelse return null;
        if (key == 0 or start >= n_tokens) return null;
        media = .{ .key = key, .start = start };
    }

    return .{
        .version = version,
        .inherited_chunks = jsonU64(obj, "inherited_chunks") orelse 0,
        .kv_len = kv_len,
        .tokens = n_tokens,
        .chunk_tokens = chunk_tokens,
        .has_tools = has_tools_v.bool,
        .chunk_bytes = chunk_bytes_v.array.items,
        .quant = quant,
        .grown = grown,
        .ssm = ssm,
        .ring = ring,
        .qsa_history = qsa_history,
        .spec = spec,
        .media = media,
        .kvp = kvp,
    };
}

/// One `{pos, bytes}` item of the manifest's `ssm` list; null for a malformed item, which the scan skips.
pub fn ssmItem(v: std.json.Value) ?struct { pos: u64, bytes: u64 } {
    if (v != .object) return null;
    const pos = jsonU64(v.object, "pos") orelse return null;
    const bytes = jsonU64(v.object, "bytes") orelse return null;
    return .{ .pos = pos, .bytes = bytes };
}

/// One item of the manifest's `ring` list; null for a malformed item, which the scan skips.
pub fn ringItem(v: std.json.Value) ?RingFile {
    if (v != .object) return null;
    const pos = jsonInt(u32, v.object, "pos") orelse return null;
    const rows = jsonInt(u32, v.object, "rows") orelse return null;
    const bytes = jsonU64(v.object, "bytes") orelse return null;
    return .{ .pos = pos, .rows = rows, .bytes = bytes };
}

pub const SsmItem = struct { pos: u64, bytes: u64 };
pub const OwnedSegsMeta = struct { files: []const ?SideSeg, inherited: u32 };
pub const OwnedGrownMeta = struct { span: u32, bytes: []const ?u64, inherited: ?u32 };
pub const OwnedQsaHistoryMeta = struct { bytes: u64, rows: u32, inherited: bool, pooled: bool = true, segs: ?OwnedSegsMeta = null };
pub const OwnedSpecSidecar = struct { bytes: u64, mtp: ?SpecMeta, segs: ?OwnedSegsMeta = null };

/// Result of single-pass streaming `parseManifestSlice`: owns all slices in its internal arena (zero `std.json.Value` DOM).
pub const OwnedManifest = struct {
    arena: std.heap.ArenaAllocator,
    version: u64,
    inherited_chunks: u64,
    kv_len: u64,
    tokens: u64,
    chunk_tokens: u64,
    has_tools: bool,
    chunk_bytes: []const ?u64,
    quant: kv_quant.KVQuantConfig,
    grown: ?OwnedGrownMeta,
    ssm: []const SsmItem,
    ring: []const RingFile,
    qsa_history: ?OwnedQsaHistoryMeta,
    spec: ?OwnedSpecSidecar,
    media: ?MediaMeta,
    kvp: ?KvpMeta = null,

    pub fn deinit(self: *OwnedManifest) void {
        self.arena.deinit();
    }
};

const ScanErr = error{ InvalidJson, OutOfMemory };

fn scanNext(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!std.json.Token {
    return scanner.nextAlloc(a, .alloc_if_needed) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJson,
    };
}

const SeenKeys = struct {
    bits: u32 = 0,
    extra: std.StringHashMapUnmanaged(void) = .empty,

    fn markKnown(self: *SeenKeys, comptime idx: u5) ScanErr!void {
        const mask = @as(u32, 1) << idx;
        if (self.bits & mask != 0) return error.InvalidJson;
        self.bits |= mask;
    }

    fn markExtra(self: *SeenKeys, a: std.mem.Allocator, key: []const u8) ScanErr!void {
        const gop = try self.extra.getOrPut(a, key);
        if (gop.found_existing) return error.InvalidJson;
    }
};

const MAX_SKIP_DEPTH: usize = 64;

fn scanSkip(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!void {
    const tok = try scanNext(scanner, a);
    return scanSkipFromToken(scanner, a, tok);
}

fn scanSkipFromToken(scanner: *std.json.Scanner, a: std.mem.Allocator, first_tok: std.json.Token) ScanErr!void {
    const Frame = union(enum) {
        object: std.StringHashMapUnmanaged(void),
        array: void,
    };
    var stack: [MAX_SKIP_DEPTH]Frame = undefined;
    var depth: usize = 0;
    defer while (depth > 0) {
        depth -= 1;
        switch (stack[depth]) {
            .object => |*seen| seen.deinit(a),
            .array => {},
        }
    };
    var tok = first_tok;
    while (true) {
        switch (tok) {
            .object_begin => {
                if (depth >= MAX_SKIP_DEPTH) return error.InvalidJson;
                stack[depth] = .{ .object = .empty };
                depth += 1;
            },
            .array_begin => {
                if (depth >= MAX_SKIP_DEPTH) return error.InvalidJson;
                stack[depth] = .array;
                depth += 1;
            },
            .allocated_string, .allocated_number => |s| a.free(s),
            .string, .number, .true, .false, .null => {},
            else => return error.InvalidJson,
        }
        while (depth > 0) {
            switch (stack[depth - 1]) {
                .object => |*seen| {
                    const ktok = try scanNext(scanner, a);
                    if (ktok == .object_end) {
                        seen.deinit(a);
                        depth -= 1;
                        continue;
                    }
                    const key = tokenString(ktok) orelse return error.InvalidJson;
                    const gop = try seen.getOrPut(a, key);
                    if (gop.found_existing) return error.InvalidJson;
                    tok = try scanNext(scanner, a);
                    break;
                },
                .array => {
                    const etok = try scanNext(scanner, a);
                    if (etok == .array_end) {
                        depth -= 1;
                        continue;
                    }
                    tok = etok;
                    break;
                },
            }
        } else return;
    }
}

fn tokenString(tok: std.json.Token) ?[]const u8 {
    return switch (tok) {
        .string => |s| s,
        .allocated_string => |s| s,
        else => null,
    };
}

fn tokenNumber(tok: std.json.Token) ?[]const u8 {
    return switch (tok) {
        .number => |s| s,
        .allocated_number => |s| s,
        else => null,
    };
}

fn tokenU64(tok: std.json.Token) ?u64 {
    const raw = tokenNumber(tok) orelse return null;
    const i = std.fmt.parseInt(i64, raw, 10) catch return null;
    if (i < 0) return null;
    return @intCast(i);
}

fn tokenInt(comptime T: type, tok: std.json.Token) ?T {
    const raw = tokenNumber(tok) orelse return null;
    const i = std.fmt.parseInt(i64, raw, 10) catch return null;
    return std.math.cast(T, i);
}

fn quantFromParts(scheme_raw: ?[]const u8, bits_opt: ?u8, gs_opt: ?u32) ?kv_quant.KVQuantConfig {
    const s = scheme_raw orelse return null;
    const scheme = std.meta.stringToEnum(kv_quant.Scheme, s) orelse return null;
    if (scheme == .off) return .{ .scheme = .off, .bits = bits_opt orelse 0, .group_size = gs_opt orelse 0 };
    if (scheme == .sym_i8) {
        const bits = bits_opt orelse return null;
        const gs = gs_opt orelse return null;
        if (bits != 8 or gs != kv_quant.KVQuantConfig.sym_i8_group_size) return null;
        return kv_quant.KVQuantConfig.symI8();
    }
    if (scheme != .affine) return null;
    const bits = bits_opt orelse return null;
    if (!kv_quant.KVQuantConfig.supportedBits(bits)) return null;
    const gs = gs_opt orelse return null;
    if (gs == 0) return null;
    var q = kv_quant.KVQuantConfig.affine(bits);
    q.group_size = gs;
    return q;
}

fn scanOptU64Array(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr![]const ?u64 {
    var list: std.ArrayList(?u64) = .empty;
    while (true) {
        const tok = try scanNext(scanner, a);
        if (tok == .array_end) break;
        const val = tokenU64(tok);
        if (val == null) try scanSkipFromToken(scanner, a, tok);
        try list.append(a, val);
    }
    return list.toOwnedSlice(a);
}

fn scanSegsObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?OwnedSegsMeta {
    var files: ?[]const ?SideSeg = null;
    var inherited: ?u32 = null;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "inherited")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            inherited = tokenInt(u32, vtok);
            if (inherited == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "files")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            if (vtok != .array_begin) {
                files = null;
                try scanSkipFromToken(scanner, a, vtok);
                continue;
            }
            var list: std.ArrayList(?SideSeg) = .empty;
            while (true) {
                const itok = try scanNext(scanner, a);
                if (itok == .array_end) break;
                if (itok != .array_begin) {
                    try scanSkipFromToken(scanner, a, itok);
                    try list.append(a, null);
                    continue;
                }
                // Expect `[bytes, "hex_hash"]` (exact length 2).
                var idx: usize = 0;
                var b_opt: ?u64 = null;
                var h_opt: ?u64 = null;
                while (true) {
                    const etok = try scanNext(scanner, a);
                    if (etok == .array_end) break;
                    if (idx == 0) {
                        b_opt = tokenU64(etok);
                        if (b_opt == null) try scanSkipFromToken(scanner, a, etok);
                    } else if (idx == 1) {
                        if (tokenString(etok)) |hs| {
                            h_opt = std.fmt.parseInt(u64, hs, 16) catch null;
                        } else {
                            try scanSkipFromToken(scanner, a, etok);
                        }
                    } else {
                        try scanSkipFromToken(scanner, a, etok);
                    }
                    idx += 1;
                }
                if (idx == 2 and b_opt != null and h_opt != null) {
                    try list.append(a, .{ .bytes = b_opt.?, .hash = h_opt.? });
                } else {
                    try list.append(a, null);
                }
            }
            files = try list.toOwnedSlice(a);
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const f = files orelse return null;
    const inh = inherited orelse return null;
    return .{ .files = f, .inherited = inh };
}

fn scanSpecHeadObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?SpecHeadMeta {
    var pos_base: ?i32 = null;
    var ratio: ?i32 = null;
    var pooled: ?bool = null;
    var rows: i32 = 0;
    var marks: [HEAD_MARKS_MAX]i32 = @splat(0);
    var mark_count: u8 = 0;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "pos_base")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            pos_base = tokenInt(i32, vtok);
            if (pos_base == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "ratio")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            ratio = tokenInt(i32, vtok);
            if (ratio == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "pooled")) {
            try seen.markKnown(2);
            const vtok = try scanNext(scanner, a);
            switch (vtok) {
                .true => pooled = true,
                .false => pooled = false,
                else => {
                    pooled = null;
                    try scanSkipFromToken(scanner, a, vtok);
                },
            }
        } else if (std.mem.eql(u8, key, "rows")) {
            try seen.markKnown(3);
            const vtok = try scanNext(scanner, a);
            if (tokenInt(i32, vtok)) |r| rows = r else {
                rows = 0;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else if (std.mem.eql(u8, key, "marks")) {
            try seen.markKnown(4);
            const vtok = try scanNext(scanner, a);
            if (vtok != .array_begin) {
                mark_count = 0;
                try scanSkipFromToken(scanner, a, vtok);
                continue;
            }
            mark_count = 0;
            var stop = false;
            while (true) {
                const itok = try scanNext(scanner, a);
                if (itok == .array_end) break;
                if (!stop and mark_count < HEAD_MARKS_MAX) {
                    if (tokenInt(i32, itok)) |m| {
                        marks[mark_count] = m;
                        mark_count += 1;
                    } else {
                        stop = true;
                        try scanSkipFromToken(scanner, a, itok);
                    }
                } else {
                    stop = true;
                    try scanSkipFromToken(scanner, a, itok);
                }
            }
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const pb = pos_base orelse return null;
    const rt = ratio orelse return null;
    if (rt == 0) return null;
    const pl = pooled orelse return null;
    return .{ .pos_base = pb, .ratio = rt, .pooled = pl, .rows = rows, .marks = marks, .mark_count = mark_count };
}

fn scanSpecMetaObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?SpecMeta {
    var base: ?u64 = null;
    var step: ?u32 = null;
    var layers: ?u32 = null;
    var scheme_raw: ?[]const u8 = null;
    var bits_opt: ?u8 = null;
    var gs_opt: ?u32 = null;
    var head: ?SpecHeadMeta = null;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "base")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            base = tokenU64(vtok);
            if (base == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "step")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            step = tokenInt(u32, vtok);
            if (step == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "layers")) {
            try seen.markKnown(2);
            const vtok = try scanNext(scanner, a);
            layers = tokenInt(u32, vtok);
            if (layers == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "scheme")) {
            try seen.markKnown(3);
            const vtok = try scanNext(scanner, a);
            scheme_raw = tokenString(vtok);
            if (scheme_raw == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "bits")) {
            try seen.markKnown(4);
            const vtok = try scanNext(scanner, a);
            bits_opt = tokenInt(u8, vtok);
            if (bits_opt == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "group_size")) {
            try seen.markKnown(5);
            const vtok = try scanNext(scanner, a);
            gs_opt = tokenInt(u32, vtok);
            if (gs_opt == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "head")) {
            try seen.markKnown(6);
            const vtok = try scanNext(scanner, a);
            if (vtok == .object_begin) {
                head = try scanSpecHeadObject(scanner, a);
            } else {
                head = null;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const b = base orelse return null;
    const st = step orelse return null;
    const ly = layers orelse return null;
    if (st == 0 or st > std.math.maxInt(c_int) or ly == 0) return null;
    const q = quantFromParts(scheme_raw, bits_opt, gs_opt) orelse return null;
    return .{ .base = b, .step = st, .layers = ly, .quant = q, .head = head };
}

fn scanGrownObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?OwnedGrownMeta {
    var span: ?u32 = null;
    var bytes: ?[]const ?u64 = null;
    var inherited: ?u32 = null;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "span")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            span = tokenInt(u32, vtok);
            if (span == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "inherited")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            inherited = tokenInt(u32, vtok);
            if (inherited == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "bytes")) {
            try seen.markKnown(2);
            const vtok = try scanNext(scanner, a);
            if (vtok == .array_begin) {
                bytes = try scanOptU64Array(scanner, a);
            } else {
                bytes = null;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const sp = span orelse return null;
    const by = bytes orelse return null;
    if (sp == 0) return null;
    return .{ .span = sp, .bytes = by, .inherited = inherited };
}

fn scanSsmArray(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr![]const SsmItem {
    var list: std.ArrayList(SsmItem) = .empty;
    while (true) {
        const itok = try scanNext(scanner, a);
        if (itok == .array_end) break;
        if (itok != .object_begin) {
            try scanSkipFromToken(scanner, a, itok);
            continue;
        }
        var pos: ?u64 = null;
        var bytes: ?u64 = null;
        var seen: SeenKeys = .{};
        while (true) {
            const ktok = try scanNext(scanner, a);
            if (ktok == .object_end) break;
            const key = tokenString(ktok) orelse return error.InvalidJson;
            if (std.mem.eql(u8, key, "pos")) {
                try seen.markKnown(0);
                const vtok = try scanNext(scanner, a);
                pos = tokenU64(vtok);
                if (pos == null) try scanSkipFromToken(scanner, a, vtok);
            } else if (std.mem.eql(u8, key, "bytes")) {
                try seen.markKnown(1);
                const vtok = try scanNext(scanner, a);
                bytes = tokenU64(vtok);
                if (bytes == null) try scanSkipFromToken(scanner, a, vtok);
            } else {
                try seen.markExtra(a, key);
                try scanSkip(scanner, a);
            }
        }
        if (pos != null and bytes != null) try list.append(a, .{ .pos = pos.?, .bytes = bytes.? });
    }
    return list.toOwnedSlice(a);
}

fn scanRingArray(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr![]const RingFile {
    var list: std.ArrayList(RingFile) = .empty;
    while (true) {
        const itok = try scanNext(scanner, a);
        if (itok == .array_end) break;
        if (itok != .object_begin) {
            try scanSkipFromToken(scanner, a, itok);
            continue;
        }
        var pos: ?u32 = null;
        var rows: ?u32 = null;
        var bytes: ?u64 = null;
        var seen: SeenKeys = .{};
        while (true) {
            const ktok = try scanNext(scanner, a);
            if (ktok == .object_end) break;
            const key = tokenString(ktok) orelse return error.InvalidJson;
            if (std.mem.eql(u8, key, "pos")) {
                try seen.markKnown(0);
                const vtok = try scanNext(scanner, a);
                pos = tokenInt(u32, vtok);
                if (pos == null) try scanSkipFromToken(scanner, a, vtok);
            } else if (std.mem.eql(u8, key, "rows")) {
                try seen.markKnown(1);
                const vtok = try scanNext(scanner, a);
                rows = tokenInt(u32, vtok);
                if (rows == null) try scanSkipFromToken(scanner, a, vtok);
            } else if (std.mem.eql(u8, key, "bytes")) {
                try seen.markKnown(2);
                const vtok = try scanNext(scanner, a);
                bytes = tokenU64(vtok);
                if (bytes == null) try scanSkipFromToken(scanner, a, vtok);
            } else {
                try seen.markExtra(a, key);
                try scanSkip(scanner, a);
            }
        }
        if (pos != null and rows != null and bytes != null) try list.append(a, .{ .pos = pos.?, .rows = rows.?, .bytes = bytes.? });
    }
    return list.toOwnedSlice(a);
}

/// The v13 `kvp` section: `bytes` is required (a section without it is none), `base` is optional and defaults to 0.
fn scanKvpObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?KvpMeta {
    var bytes: ?u64 = null;
    var base: u64 = 0;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "bytes")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            bytes = tokenU64(vtok);
            if (bytes == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "base")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            base = tokenU64(vtok) orelse 0;
            if (tokenU64(vtok) == null) try scanSkipFromToken(scanner, a, vtok);
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const b = bytes orelse return null;
    return .{ .bytes = b, .base = base };
}

fn scanQsaHistoryObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?OwnedQsaHistoryMeta {
    var bytes: ?u64 = null;
    var rows: ?u32 = null;
    var inherited = false;
    var pooled = true;
    var segs: ?OwnedSegsMeta = null;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "bytes")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            bytes = tokenU64(vtok);
            if (bytes == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "rows")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            rows = tokenInt(u32, vtok);
            if (rows == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "inherited")) {
            try seen.markKnown(2);
            const vtok = try scanNext(scanner, a);
            switch (vtok) {
                .true => inherited = true,
                .false => inherited = false,
                else => {
                    inherited = false;
                    try scanSkipFromToken(scanner, a, vtok);
                },
            }
        } else if (std.mem.eql(u8, key, "pooled")) {
            try seen.markKnown(3);
            const vtok = try scanNext(scanner, a);
            switch (vtok) {
                .true => pooled = true,
                .false => pooled = false,
                else => {
                    pooled = true;
                    try scanSkipFromToken(scanner, a, vtok);
                },
            }
        } else if (std.mem.eql(u8, key, "segs")) {
            try seen.markKnown(4);
            const vtok = try scanNext(scanner, a);
            if (vtok == .object_begin) {
                segs = try scanSegsObject(scanner, a);
            } else {
                segs = null;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const b = bytes orelse return null;
    const r = rows orelse return null;
    return .{ .bytes = b, .rows = r, .inherited = inherited, .pooled = pooled, .segs = segs };
}

fn scanSpecObject(scanner: *std.json.Scanner, a: std.mem.Allocator) ScanErr!?OwnedSpecSidecar {
    var bytes: ?u64 = null;
    var mtp: ?SpecMeta = null;
    var segs: ?OwnedSegsMeta = null;
    var seen: SeenKeys = .{};
    while (true) {
        const ktok = try scanNext(scanner, a);
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return error.InvalidJson;
        if (std.mem.eql(u8, key, "bytes")) {
            try seen.markKnown(0);
            const vtok = try scanNext(scanner, a);
            bytes = tokenU64(vtok);
            if (bytes == null) try scanSkipFromToken(scanner, a, vtok);
        } else if (std.mem.eql(u8, key, "mtp")) {
            try seen.markKnown(1);
            const vtok = try scanNext(scanner, a);
            if (vtok == .object_begin) {
                mtp = try scanSpecMetaObject(scanner, a);
            } else {
                mtp = null;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else if (std.mem.eql(u8, key, "segs")) {
            try seen.markKnown(2);
            const vtok = try scanNext(scanner, a);
            if (vtok == .object_begin) {
                segs = try scanSegsObject(scanner, a);
            } else {
                segs = null;
                try scanSkipFromToken(scanner, a, vtok);
            }
        } else {
            try seen.markExtra(a, key);
            try scanSkip(scanner, a);
        }
    }
    const b = bytes orelse return null;
    return .{ .bytes = b, .mtp = mtp, .segs = segs };
}

const ParsedManifestFields = struct {
    version: u64,
    inherited_chunks: u64,
    kv_len: u64,
    tokens: u64,
    chunk_tokens: u64,
    has_tools: bool,
    chunk_bytes: []const ?u64,
    quant: kv_quant.KVQuantConfig,
    grown: ?OwnedGrownMeta,
    ssm: []const SsmItem,
    ring: []const RingFile,
    qsa_history: ?OwnedQsaHistoryMeta,
    spec: ?OwnedSpecSidecar,
    media: ?MediaMeta,
    kvp: ?KvpMeta,
};

/// Single-pass streaming `std.json.Scanner` equivalent of `std.json.parseFromSlice` + `parseManifest`.
/// Avoids building an intermediate `std.json.Value` DOM tree while preserving exact field validation,
/// partial-salvage semantics, and malformed-JSON rejection.
pub fn parseManifestSlice(allocator: std.mem.Allocator, content: []const u8) ?OwnedManifest {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    const fields = parseManifestSliceInner(arena_state.allocator(), content) orelse {
        arena_state.deinit();
        return null;
    };
    return .{
        .arena = arena_state,
        .version = fields.version,
        .inherited_chunks = fields.inherited_chunks,
        .kv_len = fields.kv_len,
        .tokens = fields.tokens,
        .chunk_tokens = fields.chunk_tokens,
        .has_tools = fields.has_tools,
        .chunk_bytes = fields.chunk_bytes,
        .quant = fields.quant,
        .grown = fields.grown,
        .ssm = fields.ssm,
        .ring = fields.ring,
        .qsa_history = fields.qsa_history,
        .spec = fields.spec,
        .media = fields.media,
        .kvp = fields.kvp,
    };
}

fn parseManifestSliceInner(a: std.mem.Allocator, content: []const u8) ?ParsedManifestFields {
    var scanner = std.json.Scanner.initCompleteInput(a, content);
    defer scanner.deinit();
    const first = scanNext(&scanner, a) catch return null;
    if (first != .object_begin) return null;

    var version: ?u64 = null;
    var inherited_chunks: u64 = 0;
    var kv_len: ?u64 = null;
    var n_tokens: ?u64 = null;
    var chunk_tokens: ?u64 = null;
    var has_tools: ?bool = null;
    var chunk_bytes: ?[]const ?u64 = null;
    var scheme_raw: ?[]const u8 = null;
    var bits_opt: ?u8 = null;
    var gs_opt: ?u32 = null;
    var grown: ?OwnedGrownMeta = null;
    var ssm: []const SsmItem = &.{};
    var ring: []const RingFile = &.{};
    var qsa_history: ?OwnedQsaHistoryMeta = null;
    var spec: ?OwnedSpecSidecar = null;
    var media_seen = false;
    var media_bad = false;
    var media_key: ?u64 = null;
    var media_start: ?u32 = null;
    var kvp: ?KvpMeta = null;

    var seen: SeenKeys = .{};
    while (true) {
        const ktok = scanNext(&scanner, a) catch return null;
        if (ktok == .object_end) break;
        const key = tokenString(ktok) orelse return null;
        if (std.mem.eql(u8, key, "v")) {
            seen.markKnown(0) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            version = tokenU64(vtok);
            if (version == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "inherited_chunks")) {
            seen.markKnown(1) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (tokenU64(vtok)) |ic| inherited_chunks = ic else {
                inherited_chunks = 0;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "kv_len")) {
            seen.markKnown(2) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            kv_len = tokenU64(vtok);
            if (kv_len == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "tokens")) {
            seen.markKnown(3) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            n_tokens = tokenU64(vtok);
            if (n_tokens == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "chunk_tokens")) {
            seen.markKnown(4) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            chunk_tokens = tokenU64(vtok);
            if (chunk_tokens == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "has_tools")) {
            seen.markKnown(5) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            switch (vtok) {
                .true => has_tools = true,
                .false => has_tools = false,
                else => {
                    has_tools = null;
                    scanSkipFromToken(&scanner, a, vtok) catch return null;
                },
            }
        } else if (std.mem.eql(u8, key, "scheme")) {
            seen.markKnown(6) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            scheme_raw = tokenString(vtok);
            if (scheme_raw == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "bits")) {
            seen.markKnown(7) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            bits_opt = tokenInt(u8, vtok);
            if (bits_opt == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "group_size")) {
            seen.markKnown(8) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            gs_opt = tokenInt(u32, vtok);
            if (gs_opt == null) scanSkipFromToken(&scanner, a, vtok) catch return null;
        } else if (std.mem.eql(u8, key, "chunk_bytes")) {
            seen.markKnown(9) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .array_begin) {
                chunk_bytes = scanOptU64Array(&scanner, a) catch return null;
            } else {
                chunk_bytes = null;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "grown")) {
            seen.markKnown(10) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .object_begin) {
                grown = scanGrownObject(&scanner, a) catch return null;
            } else {
                grown = null;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "ssm")) {
            seen.markKnown(11) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .array_begin) {
                ssm = scanSsmArray(&scanner, a) catch return null;
            } else {
                ssm = &.{};
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "ring")) {
            seen.markKnown(12) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .array_begin) {
                ring = scanRingArray(&scanner, a) catch return null;
            } else {
                ring = &.{};
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "qsa_history")) {
            seen.markKnown(13) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .object_begin) {
                qsa_history = scanQsaHistoryObject(&scanner, a) catch return null;
            } else {
                qsa_history = null;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "spec")) {
            seen.markKnown(14) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .object_begin) {
                spec = scanSpecObject(&scanner, a) catch return null;
            } else {
                spec = null;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "kvp")) {
            seen.markKnown(16) catch return null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok == .object_begin) {
                kvp = scanKvpObject(&scanner, a) catch return null;
            } else {
                kvp = null;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
            }
        } else if (std.mem.eql(u8, key, "media")) {
            seen.markKnown(15) catch return null;
            media_seen = true;
            media_bad = false;
            media_key = null;
            media_start = null;
            const vtok = scanNext(&scanner, a) catch return null;
            if (vtok != .object_begin) {
                media_bad = true;
                scanSkipFromToken(&scanner, a, vtok) catch return null;
                continue;
            }
            var media_seen_keys: SeenKeys = .{};
            while (true) {
                const mktok = scanNext(&scanner, a) catch return null;
                if (mktok == .object_end) break;
                const mkey = tokenString(mktok) orelse return null;
                if (std.mem.eql(u8, mkey, "key")) {
                    media_seen_keys.markKnown(0) catch return null;
                    const mvtok = scanNext(&scanner, a) catch return null;
                    if (tokenString(mvtok)) |ks| {
                        media_key = std.fmt.parseInt(u64, ks, 16) catch null;
                    } else {
                        media_key = null;
                        scanSkipFromToken(&scanner, a, mvtok) catch return null;
                    }
                } else if (std.mem.eql(u8, mkey, "start")) {
                    media_seen_keys.markKnown(1) catch return null;
                    const mvtok = scanNext(&scanner, a) catch return null;
                    media_start = tokenInt(u32, mvtok);
                    if (media_start == null) scanSkipFromToken(&scanner, a, mvtok) catch return null;
                } else {
                    media_seen_keys.markExtra(a, mkey) catch return null;
                    scanSkip(&scanner, a) catch return null;
                }
            }
        } else {
            seen.markExtra(a, key) catch return null;
            scanSkip(&scanner, a) catch return null;
        }
    }
    const eof = scanNext(&scanner, a) catch return null;
    if (eof != .end_of_document) return null;

    const ver = version orelse return null;
    if (ver < 2 or ver > META_VERSION_MAX) return null;
    const kv = kv_len orelse return null;
    const toks = n_tokens orelse return null;
    const ct = chunk_tokens orelse return null;
    const tools = has_tools orelse return null;
    const cb = chunk_bytes orelse return null;
    const quant = quantFromParts(scheme_raw, bits_opt, gs_opt) orelse return null;

    var media: ?MediaMeta = null;
    if (media_seen) {
        if (media_bad) return null;
        const mk = media_key orelse return null;
        const ms = media_start orelse return null;
        if (mk == 0 or ms >= toks) return null;
        media = .{ .key = mk, .start = ms };
    }

    return .{
        .version = ver,
        .inherited_chunks = inherited_chunks,
        .kv_len = kv,
        .tokens = toks,
        .chunk_tokens = ct,
        .has_tools = tools,
        .chunk_bytes = cb,
        .quant = quant,
        .grown = grown,
        .ssm = ssm,
        .ring = ring,
        .qsa_history = qsa_history,
        .spec = spec,
        .media = media,
        .kvp = kvp,
    };
}

/// One `__metadata__` entry. The encoder refuses anything needing JSON escaping.
pub const MetaPair = struct { key: []const u8, value: []const u8 };

/// Is `v` safe inside a JSON string with no escaping?
fn plainJsonAscii(v: []const u8) bool {
    for (v) |c| {
        if (c < 0x20 or c > 0x7e or c == '"' or c == '\\') return false;
    }
    return true;
}

/// What a safetensors header says of one tensor.
pub const TensorDesc = struct {
    key: []const u8,
    dtype: []const u8,
    shape: []const c_int,
    nbytes: u64,
};

/// The 8-byte little-endian header length and the header JSON, as `mlx::core::save_safetensors` writes
/// them. `src` has `len()` and `desc(i)` over the file's tensors in order.
pub fn encodeHeader(allocator: std.mem.Allocator, src: anytype, meta: []const MetaPair) ![]u8 {
    var header = std.ArrayList(u8).empty;
    errdefer header.deinit(allocator);
    try header.appendNTimes(allocator, 0, 8);
    try header.appendSlice(allocator, "{\"__metadata__\":{");
    var seen_meta: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_meta.deinit(allocator);
    if (meta.len > 1) try seen_meta.ensureTotalCapacity(allocator, @intCast(meta.len));
    for (meta, 0..) |m, mi| {
        if (!plainJsonAscii(m.key) or !plainJsonAscii(m.value)) return error.DiskCacheBadMetadata;
        if (meta.len > 1 and (try seen_meta.getOrPut(allocator, m.key)).found_existing) return error.DiskCacheBadMetadata;
        if (mi > 0) try header.appendSlice(allocator, ",");
        try header.print(allocator, "\"{s}\":\"{s}\"", .{ m.key, m.value });
    }
    try header.appendSlice(allocator, "}");
    const n_tensors = src.len();
    var seen_keys: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_keys.deinit(allocator);
    if (n_tensors > 1) try seen_keys.ensureTotalCapacity(allocator, @intCast(n_tensors));
    var off: u64 = 0;
    for (0..n_tensors) |ti| {
        const t = try src.desc(ti);
        // A tensor's name is whatever its checkpoint calls it: written as the JSON string it is, as MLX's writer did.
        if (!std.unicode.utf8ValidateSlice(t.key)) return error.DiskCacheBadTensorName;
        if (std.mem.eql(u8, t.key, "__metadata__")) return error.DiskCacheBadMetadata;
        if (n_tensors > 1 and (try seen_keys.getOrPut(allocator, t.key)).found_existing) return error.DiskCacheBadMetadata;
        const end = std.math.add(u64, off, t.nbytes) catch return error.DiskCacheBadMetadata;
        try header.print(allocator, ",{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(t.key, .{}), t.dtype });
        for (t.shape, 0..) |d, i| {
            if (i > 0) try header.appendSlice(allocator, ",");
            try header.print(allocator, "{d}", .{d});
        }
        try header.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ off, end });
        off = end;
    }
    try header.appendSlice(allocator, "}");
    std.mem.writeInt(u64, header.items[0..8], @intCast(header.items.len - 8), .little);
    return header.toOwnedSlice(allocator);
}

const testing = std.testing;

fn testEntry() IndexEntry {
    return .{
        .id = 7,
        .tokens = @constCast(&[_]u32{ 1, 2, 3 }),
        .kv_len = 600,
        .has_tools = true,
        .quant = kv_quant.KVQuantConfig.affine(8),
        .bytes = 9000,
        .chunk_bytes = @constCast(&[_]u64{ 4096, 2048 }),
        .ssm_positions = @constCast(&[_]u32{512}),
        .ssm_bytes = @constCast(&[_]u64{777}),
        .last_used = 1,
    };
}

const full_manifest =
    "{\"v\":11,\"kv_len\":600,\"tokens\":3,\"has_tools\":true,\"scheme\":\"affine\",\"bits\":8,\"group_size\":64," ++
    "\"chunk_tokens\":1024,\"inherited_chunks\":1,\"bytes\":9000,\"chunk_bytes\":[4096,2048]," ++
    "\"ssm\":[{\"pos\":512,\"bytes\":777}]," ++
    "\"grown\":{\"span\":8192,\"inherited\":1,\"bytes\":[100,200]}," ++
    "\"ring\":[{\"pos\":600,\"rows\":64,\"bytes\":50}]," ++
    "\"media\":{\"key\":\"abc\",\"start\":2}," ++
    "\"qsa_history\":{\"bytes\":10,\"rows\":5,\"inherited\":true}," ++
    "\"spec\":{\"bytes\":30," ++
    "\"mtp\":{\"base\":9,\"step\":4,\"layers\":1,\"scheme\":\"off\",\"bits\":0,\"group_size\":0," ++
    "\"head\":{\"pos_base\":1,\"ratio\":4,\"pooled\":true,\"rows\":2,\"marks\":[64,128]}}}}";

fn fullEntry() IndexEntry {
    var e = testEntry();
    e.inherited_chunks = 1;
    e.grown = @constCast(&[_]u64{ 100, 200 });
    e.grown_span = 8192;
    e.inherited_grown = 1;
    e.rings = @constCast(&[_]RingFile{.{ .pos = 600, .rows = 64, .bytes = 50 }});
    e.vision_key = 0xabc;
    e.media_start = 2;
    e.qsa_history_bytes = 10;
    e.qsa_history_rows = 5;
    e.inherited_qsa = true;
    e.qsa_has_pooled = true;
    e.spec_bytes = 30;
    var head: SpecHeadMeta = .{ .pos_base = 1, .ratio = 4, .pooled = true, .rows = 2, .mark_count = 2 };
    head.marks[0] = 64;
    head.marks[1] = 128;
    e.spec_mtp = .{ .base = 9, .step = 4, .layers = 1, .quant = kv_quant.KVQuantConfig.dense, .head = head };
    return e;
}

test "manifest: the bytes of a plain and of a fully loaded entry are pinned" {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(testing.allocator);
    var plain = testEntry();
    plain.inherited_chunks = 1;
    try renderMeta(testing.allocator, &out, plain, 1024);
    try testing.expectEqualStrings(
        "{\"v\":6,\"kv_len\":600,\"tokens\":3,\"has_tools\":true,\"scheme\":\"affine\",\"bits\":8,\"group_size\":64," ++
            "\"chunk_tokens\":1024,\"inherited_chunks\":1,\"bytes\":9000,\"chunk_bytes\":[4096,2048],\"ssm\":[{\"pos\":512,\"bytes\":777}]}",
        out.items,
    );
    out.clearRetainingCapacity();
    try renderMeta(testing.allocator, &out, fullEntry(), 1024);
    try testing.expectEqualStrings(full_manifest, out.items);
}

test "manifest: the lowest version that describes an entry is stamped" {
    var e = testEntry();
    e.ssm_positions = &.{};
    e.ssm_bytes = &.{};
    const kv_only = SpecMeta{ .base = 0, .step = 600, .layers = 2, .quant = kv_quant.KVQuantConfig.dense };
    const with_head = SpecMeta{
        .base = 0,
        .step = 600,
        .layers = 1,
        .quant = kv_quant.KVQuantConfig.dense,
        .head = .{ .pos_base = 1, .ratio = 4, .pooled = true },
    };
    try testing.expectEqual(@as(u8, 4), metaVersionFor(e));
    // A KV-only MTP snap is still v4; the in-checkpoint head's QSA half lifts it to v5.
    e.spec_bytes = 4096;
    e.spec_mtp = kv_only;
    try testing.expectEqual(@as(u8, 4), metaVersionFor(e));
    e.spec_mtp = with_head;
    try testing.expectEqual(@as(u8, 5), metaVersionFor(e));
    // Inherited (hard-linked) chunks are v6: an older reader would bill and delete a donor's files.
    e.inherited_chunks = 4;
    try testing.expectEqual(@as(u8, 6), metaVersionFor(e));
    e.spec_mtp = null;
    try testing.expectEqual(@as(u8, 6), metaVersionFor(e));
    e.qsa_history_rows = 256;
    e.qsa_history_bytes = 4096;
    try testing.expectEqual(@as(u8, 8), metaVersionFor(e));
    e.rings = @constCast(&[_]RingFile{.{ .pos = 600, .rows = 64, .bytes = 50 }});
    try testing.expectEqual(@as(u8, 9), metaVersionFor(e));
    e.vision_key = 1;
    try testing.expectEqual(@as(u8, 10), metaVersionFor(e));
    e.grown = @constCast(&[_]u64{1});
    try testing.expectEqual(@as(u8, 11), metaVersionFor(e));
}

test "manifest: v12 spec segments render, stamp v12 and parse back with their hashes past i64" {
    var e = testEntry();
    e.spec_bytes = 30;
    e.spec_mtp = .{ .base = 0, .step = 9000, .layers = 1, .quant = kv_quant.KVQuantConfig.dense };
    e.spec_segs = @constCast(&[_]SideSeg{ .{ .bytes = 100, .hash = 0xffff_0000_aaaa_5555 }, .{ .bytes = 200, .hash = 7 } });
    e.spec_segs_inherited = 1;
    try testing.expectEqual(@as(u8, 12), metaVersionFor(e));
    var out = std.ArrayList(u8).empty;
    defer out.deinit(testing.allocator);
    try renderMeta(testing.allocator, &out, e, 1024);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.items, .{});
    defer parsed.deinit();
    const m = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
    const segs = m.spec.?.segs orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 1), segs.inherited);
    try testing.expectEqual(SideSeg{ .bytes = 100, .hash = 0xffff_0000_aaaa_5555 }, segItem(segs.files[0]).?);
    try testing.expectEqual(SideSeg{ .bytes = 200, .hash = 7 }, segItem(segs.files[1]).?);
}

test "manifest: what renderMeta writes parseManifest reads back" {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, full_manifest, .{});
    defer parsed.deinit();
    const m = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 11), m.version);
    try testing.expectEqual(@as(u64, 1), m.inherited_chunks);
    try testing.expectEqual(@as(u64, 600), m.kv_len);
    try testing.expectEqual(@as(u64, 3), m.tokens);
    try testing.expectEqual(@as(u64, 1024), m.chunk_tokens);
    try testing.expect(m.has_tools);
    try testing.expectEqual(@as(usize, 2), m.chunk_bytes.len);
    try testing.expectEqual(kv_quant.KVQuantConfig.affine(8), m.quant);
    const g = m.grown orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u32, 8192), g.span);
    try testing.expectEqual(@as(?u32, 1), g.inherited);
    try testing.expectEqual(@as(?u64, 200), valueU64(g.bytes[1]));
    const s = ssmItem(m.ssm[0]) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 512), s.pos);
    try testing.expectEqual(@as(u64, 777), s.bytes);
    const r = ringItem(m.ring[0]) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(RingFile{ .pos = 600, .rows = 64, .bytes = 50 }, r);
    try testing.expectEqual(QsaHistoryMeta{ .bytes = 10, .rows = 5, .inherited = true }, m.qsa_history.?);
    try testing.expectEqual(MediaMeta{ .key = 0xabc, .start = 2 }, m.media.?);
    const sp = m.spec orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 30), sp.bytes);
    try testing.expectEqualSlices(i32, &.{ 64, 128 }, sp.mtp.?.head.?.marks[0..sp.mtp.?.head.?.mark_count]);
}

test "manifest: qsa_history pooled flag defaults true on legacy manifests and round-trips false for non-QSA loop entries" {
    var e = testEntry();
    e.qsa_history_bytes = 256;
    e.qsa_history_rows = 512;
    e.qsa_has_pooled = false;
    var out = std.ArrayList(u8).empty;
    defer out.deinit(testing.allocator);
    try renderMeta(testing.allocator, &out, e, 1024);
    try testing.expect(std.mem.indexOf(u8, out.items, "\"pooled\":false") != null);
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.items, .{});
        defer parsed.deinit();
        const m = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(QsaHistoryMeta{ .bytes = 256, .rows = 512, .inherited = false, .pooled = false }, m.qsa_history.?);
    }

    e.qsa_has_pooled = true;
    out.clearRetainingCapacity();
    try renderMeta(testing.allocator, &out, e, 1024);
    try testing.expect(std.mem.indexOf(u8, out.items, "\"pooled\":false") == null);
    {
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, out.items, .{});
        defer parsed.deinit();
        const m = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(QsaHistoryMeta{ .bytes = 256, .rows = 512, .inherited = false, .pooled = true }, m.qsa_history.?);
    }
}

test "manifest: a record this build cannot restore parses to null" {
    const base = "\"kv_len\":600,\"tokens\":3,\"has_tools\":false,\"scheme\":\"off\",\"chunk_tokens\":1024,\"chunk_bytes\":[]";
    const bad = [_][]const u8{
        "{\"v\":14," ++ base ++ "}",
        "{\"v\":1," ++ base ++ "}",
        "{" ++ base ++ "}",
        "{\"v\":4,\"tokens\":3,\"has_tools\":false,\"scheme\":\"off\",\"chunk_tokens\":1024,\"chunk_bytes\":[]}",
        "{\"v\":4,\"kv_len\":600,\"tokens\":3,\"has_tools\":0,\"scheme\":\"off\",\"chunk_tokens\":1024,\"chunk_bytes\":[]}",
        "{\"v\":4," ++ base ++ ",\"media\":{\"key\":\"0\",\"start\":1}}",
        "{\"v\":4," ++ base ++ ",\"media\":{\"key\":\"ff\"}}",
        "{\"v\":4," ++ base ++ ",\"media\":{\"key\":\"ff\",\"start\":3}}",
        "{\"v\":4,\"kv_len\":600,\"tokens\":3,\"has_tools\":false,\"scheme\":\"affine\",\"bits\":5,\"group_size\":64,\"chunk_tokens\":1024,\"chunk_bytes\":[]}",
    };
    for (bad) |text| {
        var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, text, .{});
        defer parsed.deinit();
        try testing.expect(parseManifest(parsed.value.object) == null);
    }
    var ok = try std.json.parseFromSlice(std.json.Value, testing.allocator, "{\"v\":2," ++ base ++ "}", .{});
    defer ok.deinit();
    const m = parseManifest(ok.value.object) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 0), m.inherited_chunks);
    try testing.expect(m.grown == null and m.spec == null and m.media == null and m.qsa_history == null);
}

test "manifest: a grown section with no usable inherited count is still listed, a spec with no snapshot still has its size" {
    const text = "{\"v\":11,\"kv_len\":600,\"tokens\":3,\"has_tools\":false,\"scheme\":\"off\",\"chunk_tokens\":1024,\"chunk_bytes\":[]," ++
        "\"grown\":{\"span\":4,\"bytes\":[1]},\"spec\":{\"bytes\":9}}";
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, text, .{});
    defer parsed.deinit();
    const m = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(?u32, null), m.grown.?.inherited);
    try testing.expectEqual(@as(usize, 1), m.grown.?.bytes.len);
    try testing.expectEqual(@as(u64, 9), m.spec.?.bytes);
    try testing.expect(m.spec.?.mtp == null);
}

test "spec meta json: the v5 head half round-trips and a v4 record parses without one" {
    var w = std.ArrayList(u8).empty;
    defer w.deinit(testing.allocator);
    const sm: SpecMeta = .{
        .base = 62_000,
        .step = 700,
        .layers = 1,
        .quant = kv_quant.KVQuantConfig.dense,
        .head = .{ .pos_base = 1, .ratio = 4, .pooled = true },
    };
    try writeSpecMetaJson(testing.allocator, &w, "mtp", sm);
    const rec = try std.fmt.allocPrint(testing.allocator, "{{\"bytes\":1{s}}}", .{w.items});
    defer testing.allocator.free(rec);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, rec, .{});
    defer parsed.deinit();
    const back = parseSpecMeta(parsed.value.object, "mtp") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(sm.base, back.base);
    try testing.expectEqual(sm.step, back.step);
    const h = back.head orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(i32, 1), h.pos_base);
    try testing.expectEqual(@as(i32, 4), h.ratio);
    try testing.expect(h.pooled);

    // A v4-shaped record (no "head") parses, with the head half absent.
    const v4 = "{\"mtp\":{\"base\":5,\"step\":9,\"layers\":1,\"scheme\":\"off\",\"bits\":0,\"group_size\":0}}";
    var p4 = try std.json.parseFromSlice(std.json.Value, testing.allocator, v4, .{});
    defer p4.deinit();
    const old = parseSpecMeta(p4.value.object, "mtp") orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(u64, 5), old.base);
    try testing.expectEqual(@as(?SpecHeadMeta, null), old.head);
}

test "spec meta json: a head sidecar keeps at most HEAD_MARKS_MAX marks" {
    var text = std.ArrayList(u8).empty;
    defer text.deinit(testing.allocator);
    try text.appendSlice(testing.allocator, "{\"mtp\":{\"base\":5,\"step\":9,\"layers\":1,\"scheme\":\"off\",\"head\":{\"pos_base\":1,\"ratio\":4,\"pooled\":true,\"marks\":[");
    for (0..HEAD_MARKS_MAX + 8) |i| try text.print(testing.allocator, "{s}{d}", .{ if (i > 0) "," else "", i + 1 });
    try text.appendSlice(testing.allocator, "]}}}");
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, text.items, .{});
    defer parsed.deinit();
    const sm = parseSpecMeta(parsed.value.object, "mtp") orelse return error.TestUnexpectedResult;
    const head = sm.head orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, HEAD_MARKS_MAX), head.mark_count);
    try testing.expectEqual(@as(i32, HEAD_MARKS_MAX), head.marks[HEAD_MARKS_MAX - 1]);
}

const TestTensors = struct {
    list: []const TensorDesc,

    fn len(self: TestTensors) usize {
        return self.list.len;
    }

    fn desc(self: TestTensors, i: usize) !TensorDesc {
        return self.list[i];
    }
};

test "safetensors header: the length prefix, the metadata and the offsets are pinned" {
    const a = [_]TensorDesc{
        .{ .key = "a", .dtype = "F16", .shape = &.{ 2, 3 }, .nbytes = 12 },
        .{ .key = "b.x", .dtype = "I32", .shape = &.{}, .nbytes = 4 },
    };
    const meta = [_]MetaPair{ .{ .key = "init", .value = "0" }, .{ .key = "k", .value = "v" } };
    const head = try encodeHeader(testing.allocator, TestTensors{ .list = &a }, &meta);
    defer testing.allocator.free(head);
    const json = "{\"__metadata__\":{\"init\":\"0\",\"k\":\"v\"},\"a\":{\"dtype\":\"F16\",\"shape\":[2,3],\"data_offsets\":[0,12]}," ++
        "\"b.x\":{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[12,16]}}";
    try testing.expectEqual(@as(u64, json.len), std.mem.readInt(u64, head[0..8], .little));
    try testing.expectEqualStrings(json, head[8..]);

    const bare = try encodeHeader(testing.allocator, TestTensors{ .list = &.{} }, &.{});
    defer testing.allocator.free(bare);
    try testing.expectEqualStrings("{\"__metadata__\":{}}", bare[8..]);
    try testing.expectEqual(@as(u64, bare.len - 8), std.mem.readInt(u64, bare[0..8], .little));
}

test "safetensors header: a metadata value that needs JSON escaping is refused" {
    const bad = [_]MetaPair{.{ .key = "init", .value = "0\",\"x" }};
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &.{} }, &bad));
    const ctl = [_]MetaPair{.{ .key = "k", .value = "a\nb" }};
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &.{} }, &ctl));
    const dup_meta = [_]MetaPair{ .{ .key = "k", .value = "1" }, .{ .key = "k", .value = "2" } };
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &.{} }, &dup_meta));
}

test "safetensors header: reserved, duplicate, or overflowing tensor entries are refused" {
    const reserved = [_]TensorDesc{.{ .key = "__metadata__", .dtype = "F32", .shape = &.{1}, .nbytes = 4 }};
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &reserved }, &.{}));
    const dup = [_]TensorDesc{
        .{ .key = "w", .dtype = "F32", .shape = &.{1}, .nbytes = 4 },
        .{ .key = "w", .dtype = "F32", .shape = &.{1}, .nbytes = 4 },
    };
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &dup }, &.{}));
    const overflow = [_]TensorDesc{
        .{ .key = "a", .dtype = "U8", .shape = &.{1}, .nbytes = std.math.maxInt(u64) },
        .{ .key = "b", .dtype = "U8", .shape = &.{1}, .nbytes = 1 },
    };
    try expectError(error.DiskCacheBadMetadata, encodeHeader(testing.allocator, TestTensors{ .list = &overflow }, &.{}));
}

test "safetensors header: a tensor name that needs JSON escaping is written escaped and reads back as itself" {
    const names = [_][]const u8{ "plain.weight", "quo\"te", "back\\slash", "tab\tname", "caf\u{e9}.weight" };
    var list: [names.len]TensorDesc = undefined;
    for (names, &list) |n, *d| d.* = .{ .key = n, .dtype = "U8", .shape = &.{1}, .nbytes = 1 };
    const head = try encodeHeader(testing.allocator, TestTensors{ .list = &list }, &.{});
    defer testing.allocator.free(head);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, head[8..], .{});
    defer parsed.deinit();
    // The metadata object, then one entry per tensor in order, each under the name it was given.
    try testing.expectEqual(names.len + 1, parsed.value.object.count());
    for (names, parsed.value.object.keys()[1..]) |want, got| try testing.expectEqualStrings(want, got);
    // A name that is not UTF-8 is no JSON string.
    const not_utf8 = [_]TensorDesc{.{ .key = "w\xff", .dtype = "U8", .shape = &.{1}, .nbytes = 1 }};
    try expectError(error.DiskCacheBadTensorName, encodeHeader(testing.allocator, TestTensors{ .list = &not_utf8 }, &.{}));
}

test "metaVersionFor: MTP head marks require v8 even when inherited_chunks > 0" {
    var e: IndexEntry = .{
        .id = 1,
        .tokens = &.{},
        .kv_len = 256,
        .has_tools = false,
        .quant = .{ .scheme = .off, .bits = 0, .group_size = 0 },
        .bytes = 100,
        .chunk_bytes = &.{},
        .inherited_chunks = 2,
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .spec_mtp = .{
            .base = 0,
            .step = 4,
            .layers = 1,
            .quant = .{ .scheme = .off, .bits = 0, .group_size = 0 },
            .head = .{ .pos_base = 0, .ratio = 1, .pooled = false, .rows = 4, .mark_count = 1 },
        },
        .last_used = 1,
    };
    try testing.expectEqual(@as(u8, 8), metaVersionFor(e));
    e.spec_mtp.?.head.?.mark_count = 0;
    try testing.expectEqual(@as(u8, 6), metaVersionFor(e));
}

test "shrinkOwned / freeOwned / replaceOwned: OOM on shrink keeps logical length accurate and frees exact backing allocation" {
    // Wrap testing.allocator so `realloc` fails on shrink when `fail_realloc` is true (exercising the fallback
    // path while GPA still enforces exact slice length on `free`).
    const NoShrink = struct {
        inner: std.mem.Allocator,
        fail_realloc: bool = false,

        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail_realloc) return null;
            return self.inner.rawAlloc(len, alignment, ret_addr);
        }
        fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail_realloc) return false;
            return self.inner.rawResize(memory, alignment, new_len, ret_addr);
        }
        fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail_realloc) return null;
            return self.inner.rawRemap(memory, alignment, new_len, ret_addr);
        }
        fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.inner.rawFree(memory, alignment, ret_addr);
        }
        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }
    };
    var ns: NoShrink = .{ .inner = testing.allocator };
    const a = ns.allocator();
    var slice = try a.dupe(u32, &.{ 10, 20, 30, 40 });
    var cap: usize = 0;
    defer freeOwned(u32, a, &slice, &cap);

    // Force realloc failure during shrink: logical slice shrinks to 2, cap remembers 4, GPA free succeeds.
    ns.fail_realloc = true;
    shrinkOwned(u32, a, &slice, &cap, 2);
    ns.fail_realloc = false;
    try testing.expectEqualSlices(u32, &.{ 10, 20 }, slice);
    try testing.expectEqual(@as(usize, 4), fullSlice(u32, slice, cap).len);

    // Shrinking again to 1 with realloc allowed shrinks the real allocation and clears cap.
    shrinkOwned(u32, a, &slice, &cap, 1);
    try testing.expectEqualSlices(u32, &.{10}, slice);
    try testing.expectEqual(@as(usize, 0), cap);

    // Force realloc failure again, then shrink to 0 (frees unconditionally without realloc).
    var s2 = try a.dupe(u32, &.{ 1, 2, 3 });
    var cap2: usize = 0;
    ns.fail_realloc = true;
    shrinkOwned(u32, a, &s2, &cap2, 2);
    shrinkOwned(u32, a, &s2, &cap2, 0);
    ns.fail_realloc = false;
    try testing.expectEqual(@as(usize, 0), s2.len);
    try testing.expectEqual(@as(usize, 0), cap2);

    // replaceOwned frees old full allocation and installs new slice with cap = 0.
    const next = try a.dupe(u32, &.{ 7, 8 });
    replaceOwned(u32, a, &slice, &cap, next);
    try testing.expectEqualSlices(u32, &.{ 7, 8 }, slice);
    try testing.expectEqual(@as(usize, 0), cap);
}

test "R3S-01: parseSpecMeta rejects step exceeding maxInt(c_int)" {
    const raw =
        \\{"mtp":{"base":0,"step":2147483648,"layers":1,"scheme":"off","bits":0,"group_size":0}}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, raw, .{});
    defer parsed.deinit();
    try testing.expect(parseSpecMeta(parsed.value.object, "mtp") == null);
}

test "IndexEntry.tokensHash: non-zero hashTokens and cached vs fallback behavior" {
    var toks_a = [_]u32{ 1, 2, 3, 4 };
    var toks_b = [_]u32{ 1, 2, 3, 5 };
    const ha = hashTokens(&toks_a);
    const hb = hashTokens(&toks_b);
    try testing.expect(ha != 0 and hb != 0 and ha != hb);
    try testing.expect(hashTokens(&.{}) != 0);

    var entry: IndexEntry = .{
        .id = 1,
        .tokens = &toks_a,
        .kv_len = 4,
        .has_tools = false,
        .quant = kv_quant.KVQuantConfig.dense,
        .bytes = 16,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 1,
    };
    // Default tokens_hash == 0 falls back to live hashTokens(tokens).
    try testing.expectEqual(@as(u64, 0), entry.tokens_hash);
    try testing.expectEqual(ha, entry.tokensHash());
    // Cached tokens_hash is returned directly in O(1).
    entry.tokens_hash = ha;
    try testing.expectEqual(ha, entry.tokensHash());
    entry.tokens = &toks_b;
    entry.tokens_hash = hashTokens(entry.tokens);
    try testing.expectEqual(hb, entry.tokensHash());
}

fn expectManifestParity(raw: []const u8) !void {
    const a = testing.allocator;
    var dom_parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch {
        var scan_opt = parseManifestSlice(a, raw);
        defer if (scan_opt) |*s| s.deinit();
        try testing.expect(scan_opt == null);
        return;
    };
    defer dom_parsed.deinit();
    const dom_opt: ?Manifest = if (dom_parsed.value == .object) parseManifest(dom_parsed.value.object) else null;
    var scan_opt = parseManifestSlice(a, raw);
    defer if (scan_opt) |*s| s.deinit();
    if (dom_opt == null) {
        try testing.expect(scan_opt == null);
        return;
    }
    const dom = dom_opt.?;
    const sc = scan_opt orelse return error.TestUnexpectedResult;
    try testing.expectEqual(dom.version, sc.version);
    try testing.expectEqual(dom.inherited_chunks, sc.inherited_chunks);
    try testing.expectEqual(dom.kv_len, sc.kv_len);
    try testing.expectEqual(dom.tokens, sc.tokens);
    try testing.expectEqual(dom.chunk_tokens, sc.chunk_tokens);
    try testing.expectEqual(dom.has_tools, sc.has_tools);
    try testing.expectEqual(dom.quant, sc.quant);
    try testing.expectEqual(dom.chunk_bytes.len, sc.chunk_bytes.len);
    for (dom.chunk_bytes, sc.chunk_bytes) |dv, sv| {
        try testing.expectEqual(valueU64(dv), sv);
    }
    try testing.expectEqual(dom.grown != null, sc.grown != null);
    if (dom.grown) |dg| {
        const sg = sc.grown.?;
        try testing.expectEqual(dg.span, sg.span);
        try testing.expectEqual(dg.inherited, sg.inherited);
        try testing.expectEqual(dg.bytes.len, sg.bytes.len);
        for (dg.bytes, sg.bytes) |dv, sv| try testing.expectEqual(valueU64(dv), sv);
    }
    var dom_ssm: std.ArrayList(SsmItem) = .empty;
    defer dom_ssm.deinit(a);
    for (dom.ssm) |v| if (ssmItem(v)) |it| try dom_ssm.append(a, .{ .pos = it.pos, .bytes = it.bytes });
    try testing.expectEqualSlices(SsmItem, dom_ssm.items, sc.ssm);

    var dom_ring: std.ArrayList(RingFile) = .empty;
    defer dom_ring.deinit(a);
    for (dom.ring) |v| if (ringItem(v)) |it| try dom_ring.append(a, it);
    try testing.expectEqualSlices(RingFile, dom_ring.items, sc.ring);

    try testing.expectEqual(dom.qsa_history != null, sc.qsa_history != null);
    if (dom.qsa_history) |dq| {
        const sq = sc.qsa_history.?;
        try testing.expectEqual(dq.bytes, sq.bytes);
        try testing.expectEqual(dq.rows, sq.rows);
        try testing.expectEqual(dq.inherited, sq.inherited);
        try testing.expectEqual(dq.pooled, sq.pooled);
        try testing.expectEqual(dq.segs != null, sq.segs != null);
        if (dq.segs) |ds| {
            const ss = sq.segs.?;
            try testing.expectEqual(ds.inherited, ss.inherited);
            try testing.expectEqual(ds.files.len, ss.files.len);
            for (ds.files, ss.files) |df, sf| try testing.expectEqual(segItem(df), sf);
        }
    }
    try testing.expectEqual(dom.spec != null, sc.spec != null);
    if (dom.spec) |ds| {
        const ss = sc.spec.?;
        try testing.expectEqual(ds.bytes, ss.bytes);
        try testing.expectEqual(ds.mtp, ss.mtp);
        try testing.expectEqual(ds.segs != null, ss.segs != null);
        if (ds.segs) |dseg| {
            const sseg = ss.segs.?;
            try testing.expectEqual(dseg.inherited, sseg.inherited);
            try testing.expectEqual(dseg.files.len, sseg.files.len);
            for (dseg.files, sseg.files) |df, sf| try testing.expectEqual(segItem(df), sf);
        }
    }
    try testing.expectEqual(dom.media, sc.media);
    try testing.expectEqual(dom.kvp, sc.kvp);
}

test "manifest: kvp sidecar bytes and base round-trip through renderMeta and both parsers; v13 only when a sidecar exists" {
    var e = fullEntry();
    try testing.expect(metaVersionFor(e) != 13);
    e.kvp_bytes = 5 * 1024 * 1024;
    e.kvp_base = 41;
    try testing.expectEqual(@as(u8, 13), metaVersionFor(e));
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    try renderMeta(testing.allocator, &buf, e, 1024);
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, buf.items, .{});
    defer parsed.deinit();
    const dom = parseManifest(parsed.value.object) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(KvpMeta{ .bytes = 5 * 1024 * 1024, .base = 41 }, dom.kvp.?);
    var sc = parseManifestSlice(testing.allocator, buf.items) orelse return error.TestUnexpectedResult;
    defer sc.deinit();
    try testing.expectEqual(dom.kvp, sc.kvp);
    try testing.expectEqual(@as(u64, 13), sc.version);
    // An older manifest parses with no sidecar.
    var old = fullEntry();
    buf.clearRetainingCapacity();
    try renderMeta(testing.allocator, &buf, old, 1024);
    var sc2 = parseManifestSlice(testing.allocator, buf.items) orelse return error.TestUnexpectedResult;
    defer sc2.deinit();
    try testing.expect(sc2.kvp == null);
    old.kvp_base = 9; // a base with no sidecar writes nothing
    try testing.expect(metaVersionFor(old) != 13);
}

test "parseManifestSlice matches DOM parseManifest bit-for-bit across v2..v12, key orders, salvage, and malformed inputs" {
    const samples = [_][]const u8{
        // Full v12 manifest with every optional section, hex media key > maxInt(i64), head marks, and unknown fields.
        \\{"v":12,"kv_len":512,"tokens":600,"has_tools":true,"scheme":"affine","bits":8,"group_size":64,"chunk_tokens":256,"inherited_chunks":1,"bytes":99999,"extra_nested":{"a":[1,2,{"b":true}]},"chunk_bytes":[4096,4096],"ssm":[{"pos":256,"bytes":128},{"pos":"bad"},{"pos":512,"bytes":256}],"grown":{"span":256,"inherited":1,"bytes":[1024,2048]},"ring":[{"pos":256,"rows":64,"bytes":512},{"pos":512,"rows":64,"bytes":512}],"media":{"key":"fedcba9876543210","start":12},"qsa_history":{"bytes":8192,"rows":512,"inherited":true,"pooled":false,"segs":{"inherited":1,"files":[[512,"abcdef01"],[512,"12345678"]]}},"spec":{"bytes":2048,"segs":{"inherited":0,"files":[[256,"deadbeef"]]},"extra_spec":{"base":0,"step":16},"mtp":{"base":0,"step":32,"layers":2,"scheme":"affine","bits":4,"group_size":64,"head":{"pos_base":0,"ratio":4,"pooled":true,"rows":8,"marks":[16,32]}}}}
        ,
        // v13 page-offload sidecar: full, base omitted, bytes missing (section ignored), wrong type, unknown nested key.
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":{"bytes":123456,"base":7,"extra":[1]}}
        ,
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":{"bytes":99}}
        ,
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":{"base":3}}
        ,
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":5}
        ,
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":{"bytes":"bad","base":-1}}
        ,
        \\{"v":13,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"kvp":{"bytes":1,"bytes":2}}
        ,
        // Minimal v2 pure-attention manifest.
        \\{"v":2,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","bits":0,"group_size":0,"chunk_tokens":256,"chunk_bytes":[1024]}
        ,
        // Reversed key order: media before tokens, bits/group_size before scheme.
        \\{"media":{"start":4,"key":"1234"},"bits":4,"group_size":64,"scheme":"affine","chunk_bytes":[100,-5,"bad"],"has_tools":false,"chunk_tokens":128,"tokens":200,"kv_len":128,"v":10}
        ,
        // Corrupt/malformed optional sections (should null out only the bad optional section, matching DOM).
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"grown":{"span":0,"bytes":[1]},"qsa_history":123,"spec":{"bytes":"bad"}}
        ,
        // Malformed segs entry inside valid qsa_history.
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"qsa_history":{"bytes":64,"rows":16,"inherited":false,"segs":{"inherited":0,"files":[[10,"abc"],["bad"],[1,2,3]]}}}
        ,
        // Duplicate keys (top-level, nested known, and nested unknown): both default DOM (`parseFromSlice(..., .{})`) and `parseManifestSlice` reject them.
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","bits":0,"group_size":0,"chunk_tokens":256,"inherited_chunks":2,"inherited_chunks":"bad","chunk_bytes":[1024]}
        ,
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","bits":0,"group_size":0,"chunk_tokens":256,"chunk_bytes":[1024],"qsa_history":{"bytes":64,"rows":16,"inherited":false,"segs":{"inherited":1,"files":[[10,"abc"]],"files":"bad"}}}
        ,
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","bits":0,"group_size":0,"chunk_tokens":256,"chunk_bytes":[1024],"spec":{"bytes":128,"mtp":{"base":0,"step":32,"layers":2,"scheme":"off","bits":0,"group_size":0,"head":{"pos_base":0,"ratio":4,"pooled":true,"rows":8,"rows":"bad","marks":[16,32],"marks":"bad"}}}}
        ,
        \\{"v":12,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","bits":0,"group_size":0,"chunk_tokens":256,"chunk_bytes":[1024],"extra":{"x":1,"x":2}}
        ,
        // Rejection cases: bad version, missing required field, media start >= tokens, bad media, truncated, trailing garbage, non-object.
        \\{"v":1,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024]}
        ,
        \\{"v":99,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024]}
        ,
        \\{"v":4,"kv_len":256,"tokens":256,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024]}
        ,
        \\{"v":10,"kv_len":256,"tokens":10,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"media":{"key":"abcd","start":10}}
        ,
        \\{"v":10,"kv_len":256,"tokens":10,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024],"media":42}
        ,
        \\{"v":4,"kv_len":256
        ,
        \\{"v":4,"kv_len":256,"tokens":256,"has_tools":false,"scheme":"off","chunk_tokens":256,"chunk_bytes":[1024]} trailing
        ,
        \\[1,2,3]
        ,
    };
    for (samples) |raw| try expectManifestParity(raw);
}

test "parseManifestSlice rejects deeply nested unknown values without stack overflow" {
    const a = std.testing.allocator;
    const prefix = "{\"v\":2,\"kv_len\":1,\"tokens\":1,\"chunk_tokens\":1,\"has_tools\":false,\"chunk_bytes\":[],\"scheme\":\"off\",\"extra\":";

    // 45,000-deep truncated array (under the 64 KiB meta.json read cap) must return null cleanly.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        try buf.appendNTimes(a, '[', 45_000);
        try std.testing.expect(buf.items.len <= 64 * 1024);
        try std.testing.expect(parseManifestSlice(a, buf.items) == null);
    }

    // Well-formed balanced array deeper than MAX_SKIP_DEPTH must also be rejected cleanly.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        try buf.appendNTimes(a, '[', MAX_SKIP_DEPTH + 1);
        try buf.appendNTimes(a, ']', MAX_SKIP_DEPTH + 1);
        try buf.append(a, '}');
        try std.testing.expect(parseManifestSlice(a, buf.items) == null);
    }

    // Well-formed nested object deeper than MAX_SKIP_DEPTH must be rejected cleanly.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        for (0..MAX_SKIP_DEPTH + 1) |_| try buf.appendSlice(a, "{\"k\":");
        try buf.append(a, '1');
        try buf.appendNTimes(a, '}', MAX_SKIP_DEPTH + 2);
        try std.testing.expect(parseManifestSlice(a, buf.items) == null);
    }

    // Exactly MAX_SKIP_DEPTH nested arrays still parses cleanly.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        try buf.appendNTimes(a, '[', MAX_SKIP_DEPTH);
        try buf.appendNTimes(a, ']', MAX_SKIP_DEPTH);
        try buf.append(a, '}');
        var m = parseManifestSlice(a, buf.items) orelse return error.TestUnexpectedResult;
        defer m.deinit();
        try std.testing.expectEqual(@as(u64, 2), m.version);
    }

    // Exactly MAX_SKIP_DEPTH nested objects parses cleanly and matches DOM parity.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, prefix);
        for (0..MAX_SKIP_DEPTH) |_| try buf.appendSlice(a, "{\"k\":");
        try buf.append(a, '1');
        try buf.appendNTimes(a, '}', MAX_SKIP_DEPTH + 1);
        try expectManifestParity(buf.items);
        var m = parseManifestSlice(a, buf.items) orelse return error.TestUnexpectedResult;
        defer m.deinit();
        try std.testing.expectEqual(@as(u64, 2), m.version);
    }

    // Deeply nested wrong-typed known field (`chunk_bytes` element) is also rejected without stack overflow.
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{\"v\":2,\"kv_len\":1,\"tokens\":1,\"chunk_tokens\":1,\"has_tools\":false,\"scheme\":\"off\",\"chunk_bytes\":[");
        try buf.appendNTimes(a, '[', 45_000);
        try std.testing.expect(buf.items.len <= 64 * 1024);
        try std.testing.expect(parseManifestSlice(a, buf.items) == null);
    }
}

test "parseManifestSlice scanSkipFromToken edge cases, DOM parity, OOM safety, and bounded 64 KiB arena" {
    const a = std.testing.allocator;
    const base = "\"v\":2,\"kv_len\":1,\"tokens\":1,\"chunk_tokens\":1,\"has_tools\":false,\"chunk_bytes\":[],\"scheme\":\"off\"";

    // Parity cases for skipped containers: empty objects/arrays, sibling/nested duplicate keys, escaped duplicate keys, malformed syntax.
    const parity_samples = [_][]const u8{
        "{" ++ base ++ ",\"e1\":{},\"e2\":[],\"e3\":[{},[]],\"e4\":{\"a\":{},\"b\":[]}}",
        "{" ++ base ++ ",\"e\":{\"a\":{\"a\":1},\"b\":[{\"a\":1},{\"a\":2}]}}",
        "{" ++ base ++ ",\"e\":{\"a\":{\"b\":1},\"a\":2}}",
        "{" ++ base ++ ",\"e\":{\"a\":1,\"\\u0061\":2}}",
        "{" ++ base ++ ",\"e\":[{\"x\":1,\"x\":2}]}",
        "{" ++ base ++ ",\"e\":{\"a\":[1,2}}}",
        "{" ++ base ++ ",\"e\":{\"a\":1,}}",
        "{" ++ base ++ ",\"e\":[1,2,]}",
        "{" ++ base ++ ",\"e\":{}} trailing",
    };
    for (parity_samples) |raw| try expectManifestParity(raw);

    // 64 KiB adversarial inputs with thousands of skipped empty objects, 1-key objects, and escaped strings must not blow up the arena.
    const payloads = [_][]const u8{ "{}", "[]", "{\"a\":1}", "\"a\\nb\"" };
    for (payloads) |item| {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "{" ++ base ++ ",\"extra\":[");
        var first = true;
        while (buf.items.len + item.len + 4 <= 64 * 1024) {
            if (!first) try buf.append(a, ',');
            first = false;
            try buf.appendSlice(a, item);
        }
        try buf.appendSlice(a, "]}");
        var m = parseManifestSlice(a, buf.items) orelse return error.TestUnexpectedResult;
        defer m.deinit();
        try std.testing.expectEqual(@as(u64, 2), m.version);
        try std.testing.expect(m.arena.queryCapacity() <= 16 * 1024);
    }

    // OOM at every allocation point inside parseManifestSlice + nested scanSkipFromToken must unwind with zero leaks.
    const nested = "{" ++ base ++ ",\"extra\":{\"a\":{\"b\":[1,\"x\\ny\",{\"c\":true,\"d\":null}]},\"z\":{}}}";
    var fail_idx: usize = 0;
    while (fail_idx < 128) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        if (parseManifestSlice(fa.allocator(), nested)) |m_val| {
            var m = m_val;
            m.deinit();
            break;
        }
    }
    try std.testing.expect(fail_idx > 0 and fail_idx < 128);
}

test "disk_format: sym_i8 round-trips cleanly, rejects wrong geometry, and misses affine8" {
    const a = std.testing.allocator;
    const ok_raw =
        "{\"v\":4,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"sym_i8\",\"bits\":8,\"group_size\":16,\"chunk_tokens\":16,\"inherited_chunks\":0,\"bytes\":1024,\"chunk_bytes\":[1024],\"ssm\":[]}";
    try expectManifestParity(ok_raw);
    var m = parseManifestSlice(a, ok_raw) orelse return error.TestUnexpectedResult;
    defer m.deinit();
    try std.testing.expectEqual(kv_quant.KVQuantConfig.symI8(), m.quant);
    try std.testing.expect(!std.meta.eql(m.quant, kv_quant.KVQuantConfig.affine(8)));

    const bad_gs32 =
        "{\"v\":4,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"sym_i8\",\"bits\":8,\"group_size\":32,\"chunk_tokens\":16,\"inherited_chunks\":0,\"bytes\":1024,\"chunk_bytes\":[1024],\"ssm\":[]}";
    try std.testing.expect(parseManifestSlice(a, bad_gs32) == null);

    const bad_gs64 =
        "{\"v\":4,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"sym_i8\",\"bits\":8,\"group_size\":64,\"chunk_tokens\":16,\"inherited_chunks\":0,\"bytes\":1024,\"chunk_bytes\":[1024],\"ssm\":[]}";
    try std.testing.expect(parseManifestSlice(a, bad_gs64) == null);

    const bad_bits =
        "{\"v\":4,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"sym_i8\",\"bits\":4,\"group_size\":16,\"chunk_tokens\":16,\"inherited_chunks\":0,\"bytes\":1024,\"chunk_bytes\":[1024],\"ssm\":[]}";
    try std.testing.expect(parseManifestSlice(a, bad_bits) == null);

    const aff_raw =
        "{\"v\":4,\"kv_len\":16,\"tokens\":16,\"has_tools\":false,\"scheme\":\"affine\",\"bits\":8,\"group_size\":64,\"chunk_tokens\":16,\"inherited_chunks\":0,\"bytes\":1024,\"chunk_bytes\":[1024],\"ssm\":[]}";
    var ma = parseManifestSlice(a, aff_raw) orelse return error.TestUnexpectedResult;
    defer ma.deinit();
    try std.testing.expectEqual(kv_quant.KVQuantConfig.affine(8), ma.quant);
    try std.testing.expect(!std.meta.eql(ma.quant, m.quant));
}
