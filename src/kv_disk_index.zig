//! SSD prefix cache index lifecycle: manifest I/O, scan, poisoning, writer failure harvesting,
//! budget/GC/cut, held-point list operations, and point bequeathing.
//!
//! Strictly acyclic host-tier leaf (Rank 3): never imports `kv_disk_cache.zig`, `kv_disk_restore.zig`,
//! `kv_disk_persist.zig`, `mlx.zig`, `trunk.zig`, or `arch/prefix.zig`.

const std = @import("std");
const cache_stats = @import("cache_stats.zig");
const io_util = @import("io_util.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const disk_format = @import("disk_format.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const types = @import("kv_disk_types.zig");

const IndexEntry = types.IndexEntry;
const SideSeg = types.SideSeg;
const RingFile = types.RingFile;
const SpecMeta = types.SpecMeta;
const MIN_PERSIST_TOKENS = types.MIN_PERSIST_TOKENS;
const mib = types.mib;
const commonPrefixLen = types.commonPrefixLen;
const commitShares = types.commitShares;

/// Monotonic TTL for cached volume-space probes on hot store paths (30 s).
pub const BUDGET_PROBE_TTL_MS: i64 = 30 * 1000;
/// Headroom below `max_bytes` within which every store probes live volume space.
pub const BUDGET_PROBE_NEAR_CAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;
pub const metaVersionFor = disk_format.metaVersionFor;

pub fn Ops(comptime DiskTier: type) type {
    return struct {
        /// Deletes the plain-file `e<id>` records a `real` tier left under this root: the content-addressed layer never
        /// reads or frees them, and they are not converted. Runs under the root lock, before the first scan.
        pub fn dropPlainRecords(self: *DiskTier) void {
            var d = std.Io.Dir.openDirAbsolute(self.io, self.root, .{ .iterate = true }) catch return;
            defer d.close(self.io);
            var names = std.ArrayList([]u8).empty;
            defer {
                for (names.items) |n| self.allocator.free(n);
                names.deinit(self.allocator);
            }
            var it = d.iterate();
            while (it.next(self.io) catch null) |dent| {
                if (dent.kind != .directory or dent.name.len < 2 or dent.name[0] != 'e') continue;
                _ = std.fmt.parseInt(u64, dent.name[1..], 10) catch continue;
                const name = self.allocator.dupe(u8, dent.name) catch continue;
                names.append(self.allocator, name) catch self.allocator.free(name);
            }
            var seen = disk_placement.InodeSet.init(self.allocator);
            defer seen.deinit();
            var removed: usize = 0;
            var freed: u64 = 0;
            for (names.items) |name| {
                var buf: [std.fs.max_path_bytes]u8 = undefined;
                const abs = std.fmt.bufPrint(&buf, "{s}/{s}", .{ self.root, name }) catch continue;
                const bytes = disk_placement.dirBytes(self.io, abs, &seen);
                d.deleteTree(self.io, name) catch continue;
                removed += 1;
                freed += bytes;
            }
            if (removed > 0) log.info("[disk-cache] removed {d} plain-file entries ({d:.1} MB) from {s}: the content-addressed layer does not read them\n", .{
                removed,
                @as(f64, @floatFromInt(freed)) / (1024.0 * 1024.0),
                self.root,
            });
        }


        /// Attribute the writer's failed blobs to the entries that staged them and poison those
        /// entries. A counter alone misses the failure that lands between two spill passes.
        pub fn harvestWriteFailures(self: *DiskTier) usize {
            const w = self.writer orelse return 0;
            const fails = w.takeFailures();
            defer {
                for (fails) |f| self.allocator.free(f.path);
                self.allocator.free(fails);
            }
            var poisoned: usize = 0;
            for (fails) |f| {
                const id = entryIdFromPath(self, f.path) orelse {
                    poisoned += poisonAll(self, f.err_name);
                    continue;
                };
                for (self.entries.items) |*e| {
                    if (e.id != id or e.poisoned) continue;
                    poisonEntry(self, e, f.err_name);
                    poisoned += 1;
                }
            }
            if (w.takeUnattributed()) poisoned += poisonAll(self, "unrecorded");
            return poisoned;
        }

        /// The `e<id>` this absolute path belongs to, or null.
        pub fn entryIdFromPath(self: *const DiskTier, path: []const u8) ?u64 {
            if (!std.mem.startsWith(u8, path, self.root)) return null;
            var rest = path[self.root.len..];
            if (rest.len == 0 or rest[0] != '/') return null;
            rest = rest[1..];
            if (rest.len < 2 or rest[0] != 'e') return null;
            rest = rest[1..];
            const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
            return std.fmt.parseInt(u64, rest[0..slash], 10) catch null;
        }

        /// Whether entry `id` is still on the tier, unpoisoned, with a restore point at `pos`: the budget, a cache clear,
        /// a poisoned read or a thinning of the entry's points can each take one away after it was written.
        pub fn holdsPoint(self: *const DiskTier, id: u64, pos: usize) bool {
            if (pos > std.math.maxInt(u32)) return false;
            for (self.entries.items) |*e| {
                if (e.id != id) continue;
                return !e.poisoned and std.mem.indexOfScalar(u32, e.ssm_positions, @intCast(pos)) != null;
            }
            return false;
        }

        pub fn poisonId(self: *DiskTier, id: u64, err_name: []const u8) bool {
            for (self.entries.items) |*e| {
                if (e.id != id) continue;
                if (!e.poisoned) poisonEntry(self, e, err_name);
                return true;
            }
            return false;
        }

        /// Mark one entry dead. `chunk_bytes` stays its billing estimate: the removal path credits what the
        /// commit billed, and every whole-ness reader checks `poisoned` itself.
        pub fn poisonEntry(self: *DiskTier, e: *IndexEntry, err_name: []const u8) void {
            _ = self;
            e.poisoned = true;
            log.warn("  [disk-cache] e{d} invalidated ({s})\n", .{ e.id, err_name });
        }

        pub fn poisonAll(self: *DiskTier, err_name: []const u8) usize {
            var n: usize = 0;
            for (self.entries.items) |*e| {
                if (e.poisoned) continue;
                poisonEntry(self, e, err_name);
                n += 1;
            }
            return n;
        }

        /// Reclaim the directories of poisoned entries. Runs on the commit path, never on the spill's check.
        pub fn dropPoisonedEntries(self: *DiskTier) void {
            var i: usize = self.entries.items.len;
            while (i > 0) {
                i -= 1;
                if (!self.entries.items[i].poisoned) continue;
                log.info("  [disk-cache] dropping invalidated entry e{d}\n", .{self.entries.items[i].id});
                // `removeAt` swap-removes; the element moved into `i` was already checked.
                removeAt(self, i);
            }
        }

        pub fn chunkOnDisk(self: *DiskTier, e: *const IndexEntry, chunk: u32) bool {
            if (chunk >= e.chunk_bytes.len) return true;
            const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, e.id, chunk }) catch return true;
            defer self.allocator.free(cp);
            const st = self.fs.stat(cp) orelse return false;
            return st.size == e.chunk_bytes[chunk];
        }

        /// Does the filesystem agree with the index about entry `id`? One stat per chunk; catches
        /// a byte that went missing with no failed write at all.
        pub fn entryWholeOnDisk(self: *DiskTier, id: u64) bool {
            for (self.entries.items) |*e| {
                if (e.id != id) continue;
                if (e.poisoned) return false;
                for (e.chunk_bytes, 0..) |want, i| {
                    if (want == 0) return false;
                    const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, id, i }) catch return false;
                    defer self.allocator.free(cp);
                    const st = self.fs.stat(cp) orelse return false;
                    if (st.size != want) return false;
                }
                return true;
            }
            return false;
        }

        /// Is entry `id` poisoned, or gone?
        pub fn entryPoisoned(self: *const DiskTier, id: u64) bool {
            for (self.entries.items) |*e| {
                if (e.id == id) return e.poisoned;
            }
            return true;
        }

        /// Wait only for the files of entry `id`.
        pub fn drainEntry(self: *DiskTier, id: u64) void {
            const w = self.writer orelse return;
            const pre = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, id }) catch {
                w.drain();
                return;
            };
            defer self.allocator.free(pre);
            w.drainPrefix(pre);
        }


        /// Free everything an IndexEntry owns. Every removal path (deinit,
        /// eviction, invalidation, scan-append failure, extend-replace) must go
        /// through this so a new owned field can't leak on one of them.
        pub fn freeIndexEntryOwned(self: *DiskTier, e: *IndexEntry) void {
            self.allocator.free(e.tokens);
            disk_format.freeOwned(u64, self.allocator, &e.chunk_bytes, &e.chunk_bytes_cap);
            disk_format.freeOwned(u32, self.allocator, &e.ssm_positions, &e.ssm_positions_cap);
            disk_format.freeOwned(u64, self.allocator, &e.ssm_bytes, &e.ssm_bytes_cap);
            disk_format.freeOwned(RingFile, self.allocator, &e.rings, &e.rings_cap);
            disk_format.freeOwned(u64, self.allocator, &e.grown, &e.grown_cap);
            self.allocator.free(e.spec_segs);
            self.allocator.free(e.qsa_segs);
        }


        /// Re-derive `max_bytes` from the volume unconditionally (used by `setCap`, `sweepSiblings`, and when the
        /// TTL cache is stale). A failed probe keeps the operator cap; a volume with nothing left after the reserve
        /// declines new stores without touching what is already persisted.
        pub fn refreshDiskBudget(self: *DiskTier) void {
            const vs = self.space_probe(self.root) orelse return;
            self.budget_probe_ms = io_util.nowMsMonotonic(self.io);
            self.budget_probe_cap = self.operator_cap;
            self.budget_probe_fn = self.space_probe;
            // The tier's own bytes are in the volume's `used`: what it may hold is what is free plus what it holds.
            const budget = disk_placement.diskBudgetFromFreeSpace(self.operator_cap, vs.free +| diskBytes(self));
            if (budget) |b| {
                self.store_declined = false;
                if (b != self.max_bytes) self.max_bytes = b;
                // The cap may have moved under a resident that already holds more (a lowered `--prefix-cache-disk`,
                // `set_cap`); apply it now, not at the next allocation.
                if (budgetBytes(self) > self.max_bytes) enforceBudget(self) else self.budget_deferred = false;
            } else if (!self.store_declined) {
                self.store_declined = true;
                log.warn("[disk-cache] {s}: {d} MB free leaves nothing after the {d} MB reserve — no NEW entries persist (already-persisted entries stay restorable)\n", .{
                    self.root,
                    vs.free >> 20,
                    disk_placement.DISK_FREE_RESERVE >> 20,
                });
            }
        }

        /// Re-derive `max_bytes` from the volume if the cached probe is missing/stale (> 30 s), `store_declined`,
        /// unbounded (`max_bytes == 0`), `operator_cap` or `space_probe` changed, or usage is within 2 GiB of `max_bytes`.
        /// Returns true when a fresh probe ran, false when the cached budget was reused.
        pub fn refreshDiskBudgetIfDue(self: *DiskTier) bool {
            if (self.budget_probe_ms) |last_ms| {
                const now_ms = io_util.nowMsMonotonic(self.io);
                if (!self.store_declined and
                    self.max_bytes != 0 and
                    self.operator_cap == self.budget_probe_cap and
                    self.space_probe == self.budget_probe_fn and
                    (budgetBytes(self) +| BUDGET_PROBE_NEAR_CAP_BYTES) < self.max_bytes and
                    now_ms >= last_ms and (now_ms -| last_ms) < BUDGET_PROBE_TTL_MS)
                {
                    return false;
                }
            }
            refreshDiskBudget(self);
            return true;
        }

        /// Sweep other models' fingerprints under the same base: strays always, LRU once they
        /// collectively exceed one budget's worth. SSD-first only.
        pub fn sweepSiblings(self: *DiskTier) void {
            if (!self.ssd_first) return;
            const base = self.base_dir orelse return;
            refreshDiskBudget(self);
            disk_placement.sweepBase(self.allocator, self.io, base, self.root, self.max_bytes);
        }


        /// A new entry's id, claimed by creating its `e<id>`: an existing directory is never adopted.
        pub fn claimEntryId(self: *DiskTier) !u64 {
            while (true) {
                const id = self.next_id;
                self.next_id += 1;
                const dir = try std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, id });
                defer self.allocator.free(dir);
                self.fs.mkdirExclusive(dir) catch |err| switch (err) {
                    error.PathAlreadyExists => continue,
                    else => return err,
                };
                return id;
            }
        }


        /// A manifest's segment list checked against the files: null unless every one is there at its size.
        pub fn scanSegs(self: *DiskTier, id: u64, letter: u8, sm: disk_format.SegsMeta) ?struct { segs: []SideSeg, inherited: u32, own_bytes: u64 } {
            const list = self.allocator.alloc(SideSeg, sm.files.len) catch return null;
            var own: u64 = 0;
            for (sm.files, list, 0..) |fv, *dst, j| {
                const sg = disk_format.segItem(fv) orelse break;
                const pp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/{c}{d:0>5}.safetensors", .{ self.root, id, letter, j }) catch break;
                defer self.allocator.free(pp);
                if (self.fs.size(pp) != sg.bytes) break;
                dst.* = sg;
                if (j >= sm.inherited) own += sg.bytes;
            } else return .{ .segs = list, .inherited = @min(sm.inherited, @as(u32, @intCast(list.len))), .own_bytes = own };
            self.allocator.free(list);
            return null;
        }


        // ── Invalidation (mirrors the RAM cache API) ──

        pub fn invalidateAll(self: *DiskTier) void {
            while (self.held.items.len > 0) dropHeldAt(self, 0);
            for (self.entries.items) |*e| {
                deleteEntryDir(self, e.id);
                freeIndexEntryOwned(self, e);
            }
            self.entries.clearRetainingCapacity();
            self.total_bytes = 0;
            self.budget_deferred = false;
            // An empty layer keeps only its snapshot's state record, not the journal of every delete.
            self.fs.compact();
        }

        pub fn invalidateNewest(self: *DiskTier) void {
            if (self.entries.items.len == 0) return;
            var newest_idx: usize = 0;
            var newest_used: u64 = 0;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used >= newest_used) {
                    newest_used = e.last_used;
                    newest_idx = i;
                }
            }
            removeAt(self, newest_idx);
        }


        // ── Internals ──

        pub fn bump(self: *DiskTier) u64 {
            self.counter += 1;
            return self.counter;
        }

        pub fn removeAt(self: *DiskTier, idx: usize) void {
            var e = self.entries.swapRemove(idx);
            dropHeldOf(self, e.id);
            // Fenced first: what its writer had staged for the directory is discarded, not counted.
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            if (std.fmt.bufPrint(&buf, "{s}/e{d}/", .{ self.root, e.id })) |dir_abs| {
                if (self.writer) |w| w.fence(dir_abs);
            } else |_| {}
            self.total_bytes -|= bytesFreedByRemoving(self, &e);
            deleteEntryDir(self, e.id);
            freeIndexEntryOwned(self, &e);
        }

        /// Bytes deleting `e`'s directory returns to the volume: its non-chunk files plus every
        /// chunk file nobody else links (`nlink == 1`). The filesystem is the refcount. Reads only: the eviction asks it of
        /// every entry to pick its victim (`evictionVictim`).
        pub fn bytesFreedByRemoving(self: *const DiskTier, e: *const IndexEntry) u64 {
            const dir_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, e.id }) catch return e.bytes;
            defer self.allocator.free(dir_abs);
            var freed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
            for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, [_]u32{ e.spec_segs_inherited, e.qsa_segs_inherited }, "pq") |segs, inh, letter| {
                for (segs, 0..) |sg, j| {
                    const sp = std.fmt.allocPrint(self.allocator, "{s}{c}{d:0>5}.safetensors", .{ dir_abs, letter, j }) catch {
                        freed += sg.bytes;
                        continue;
                    };
                    defer self.allocator.free(sp);
                    if (self.fs.stat(sp)) |st| {
                        if (st.nlink <= 1) freed += st.size;
                    } else if (j >= inh) {
                        freed += sg.bytes;
                    }
                }
            }
            for (e.ssm_bytes) |b| freed += b;
            for (e.grown, 0..) |gb, i| {
                const gp = std.fmt.allocPrint(self.allocator, "{s}g{d:0>5}.safetensors", .{ dir_abs, i + 1 }) catch {
                    freed += gb;
                    continue;
                };
                defer self.allocator.free(gp);
                if (self.fs.stat(gp)) |st| {
                    if (st.nlink <= 1) freed += st.size;
                } else if (i >= e.inherited_grown) {
                    freed += gb;
                }
            }
            for (e.rings) |r| freed += r.bytes;
            if (e.qsa_history_bytes > 0) {
                if (std.fmt.allocPrint(self.allocator, "{s}qsa.safetensors", .{dir_abs})) |qp| {
                    defer self.allocator.free(qp);
                    if (self.fs.stat(qp)) |st| {
                        if (st.nlink <= 1) freed += st.size;
                    } else if (!e.inherited_qsa) {
                        freed += e.qsa_history_bytes;
                    }
                } else |_| {
                    if (!e.inherited_qsa) freed += e.qsa_history_bytes;
                }
            }
            for (e.chunk_bytes, 0..) |cb, i| {
                const cp = std.fmt.allocPrint(self.allocator, "{s}c{d:0>6}.safetensors", .{ dir_abs, i }) catch {
                    freed += cb;
                    continue;
                };
                defer self.allocator.free(cp);
                if (self.fs.stat(cp)) |st| {
                    if (st.nlink <= 1) freed += st.size;
                } else if (i >= e.inherited_chunks) {
                    freed += cb;
                }
            }
            return freed;
        }


        /// On-disk bytes deleting `e` would free (`freed`) alongside `e`'s full on-disk logical size (`logical`), excluding
        /// RAM-held restore points (which occupy 0 bytes on SSD). Used by `evictionVictim` so neither RAM-held points nor
        /// scan-order-dependent `e.bytes` can misclassify a linked donor.
        const DiskSizeReport = struct { freed: u64, logical: u64 };

        fn diskBytesFreedAndLogical(self: *const DiskTier, e: *const IndexEntry) DiskSizeReport {
            const dir_abs = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, e.id }) catch return .{ .freed = e.bytes, .logical = e.bytes };
            defer self.allocator.free(dir_abs);
            const own_base: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
            var freed: u64 = own_base;
            var logical: u64 = own_base;
            for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, [_]u32{ e.spec_segs_inherited, e.qsa_segs_inherited }, "pq") |segs, inh, letter| {
                for (segs, 0..) |sg, j| {
                    const sp = std.fmt.allocPrint(self.allocator, "{s}{c}{d:0>5}.safetensors", .{ dir_abs, letter, j }) catch {
                        logical += sg.bytes;
                        if (j >= inh) freed += sg.bytes;
                        continue;
                    };
                    defer self.allocator.free(sp);
                    if (self.fs.stat(sp)) |st| {
                        logical += st.size;
                        if (st.nlink <= 1) freed += st.size;
                    } else {
                        logical += sg.bytes;
                        if (j >= inh) freed += sg.bytes;
                    }
                }
            }
            for (e.ssm_positions, e.ssm_bytes) |pos, b| {
                // A point held in RAM occupies no SSD bytes; removing `e` frees nothing on SSD for it.
                if (heldIndex(self, e.id, pos) != null) continue;
                const sp = std.fmt.allocPrint(self.allocator, "{s}s{d:0>7}.safetensors", .{ dir_abs, pos }) catch {
                    logical += b;
                    freed += b;
                    continue;
                };
                defer self.allocator.free(sp);
                if (self.fs.stat(sp)) |st| {
                    logical += st.size;
                    if (st.nlink <= 1) freed += st.size;
                } else {
                    logical += b;
                    freed += b;
                }
            }
            for (e.grown, 0..) |gb, i| {
                const gp = std.fmt.allocPrint(self.allocator, "{s}g{d:0>5}.safetensors", .{ dir_abs, i + 1 }) catch {
                    logical += gb;
                    if (i >= e.inherited_grown) freed += gb;
                    continue;
                };
                defer self.allocator.free(gp);
                if (self.fs.stat(gp)) |st| {
                    logical += st.size;
                    if (st.nlink <= 1) freed += st.size;
                } else {
                    logical += gb;
                    if (i >= e.inherited_grown) freed += gb;
                }
            }
            for (e.rings) |r| {
                logical += r.bytes;
                freed += r.bytes;
            }
            if (e.qsa_history_bytes > 0) {
                if (std.fmt.allocPrint(self.allocator, "{s}qsa.safetensors", .{dir_abs})) |qp| {
                    defer self.allocator.free(qp);
                    if (self.fs.stat(qp)) |st| {
                        logical += st.size;
                        if (st.nlink <= 1) freed += st.size;
                    } else {
                        logical += e.qsa_history_bytes;
                        if (!e.inherited_qsa) freed += e.qsa_history_bytes;
                    }
                } else |_| {
                    logical += e.qsa_history_bytes;
                    if (!e.inherited_qsa) freed += e.qsa_history_bytes;
                }
            }
            for (e.chunk_bytes, 0..) |cb, i| {
                const cp = std.fmt.allocPrint(self.allocator, "{s}c{d:0>6}.safetensors", .{ dir_abs, i }) catch {
                    logical += cb;
                    if (i >= e.inherited_chunks) freed += cb;
                    continue;
                };
                defer self.allocator.free(cp);
                if (self.fs.stat(cp)) |st| {
                    logical += st.size;
                    if (st.nlink <= 1) freed += st.size;
                } else {
                    logical += cb;
                    if (i >= e.inherited_chunks) freed += cb;
                }
            }
            return .{ .freed = freed, .logical = logical };
        }


        pub fn deleteEntryDir(self: *DiskTier, id: u64) void {
            // Epoch fence, the one removal site: staged bytes for this directory are discarded.
            // Format into a stack buffer so OOM can never degrade `w.fence(dir_abs)` into a global `w.fence(null)`.
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const dir_abs = std.fmt.bufPrint(&buf, "{s}/e{d}/", .{ self.root, id }) catch return;
            if (self.writer) |w| w.fence(dir_abs);
            self.fs.deleteTree(dir_abs[0 .. dir_abs.len - 1]);
            self.fs.reclaim();
        }


        /// What the tier holds on the volume: its files' bytes, which on the content-addressed layer are the packs,
        /// journal and snapshot.
        pub fn diskBytes(self: *const DiskTier) u64 {
            return self.fs.heldBytes();
        }

        /// Logical bytes billed in `total_bytes` for restore points currently held in RAM (0 bytes on SSD).
        fn heldListedBytes(self: *const DiskTier) u64 {
            if (self.held.items.len == 0) return 0;
            var n: u64 = 0;
            for (self.entries.items) |*e| {
                for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
                    if (heldIndex(self, e.id, pos) != null) n +|= cb;
                }
            }
            return n;
        }

        /// What the byte cap is measured against, the one reading every budget decision takes (`gcToBudget`,
        /// `enforceBudget`, `refreshDiskBudget`): the bytes the tier's live files hold on the volume plus those the writer
        /// has staged or in flight, capped by logical on-disk bytes (`total_bytes` minus RAM-held points, which bounds any
        /// brief overlap while an in-flight write lands before `inflight_bytes` clears). A deleted file's unpunched pages
        /// are excluded so evictions immediately see room.
        pub fn budgetBytes(self: *const DiskTier) u64 {
            const on_volume = self.fs.liveBytes();
            const logical_disk = self.total_bytes -| heldListedBytes(self);
            return @min(logical_disk, on_volume +| if (self.writer) |w| w.pendingBytes() else 0);
        }

        /// The record a tier over its cap by `need` bytes gives up: never the most recently used, which a commit in flight
        /// is writing. The least recently used whose removal makes room: one that frees `need`, or at least half of its
        /// own logical on-disk bytes. A record whose chunks an heir links frees little, and removing it costs a conversation
        /// for no room, so it goes only where no other makes room: then the one that frees most, then the least recently used,
        /// so the tier always comes down to one record (`enforceBudget` cuts that one). Null with one record or none.
        pub fn evictionVictim(self: *const DiskTier, need: u64) ?usize {
            const items = self.entries.items;
            if (items.len < 2) return null;
            var newest: usize = 0;
            for (items, 0..) |*e, i| {
                if (e.last_used > items[newest].last_used) newest = i;
            }
            var roomy: ?usize = null;
            var most: ?usize = null;
            var most_freed: u64 = 0;
            var oldest: ?usize = null;
            for (items, 0..) |*e, i| {
                if (i == newest or isRestoringEntry(self, e.id)) continue;
                if (oldest == null or e.last_used < items[oldest.?].last_used) oldest = i;
                const rep = diskBytesFreedAndLogical(self, e);
                if (rep.freed == 0) continue;
                if ((rep.freed >= need or rep.freed >= rep.logical / 2) and (roomy == null or e.last_used < items[roomy.?].last_used)) roomy = i;
                if (most == null or rep.freed > most_freed or (rep.freed == most_freed and e.last_used < items[most.?].last_used)) {
                    most = i;
                    most_freed = rep.freed;
                }
            }
            return roomy orelse most orelse oldest;
        }

        /// The one owner of the byte cap, called wherever a budget is applied (scan, `refreshDiskBudget`,
        /// a commit): points off the grid and then whole records go, then a sole resident over the cap sheds its own off-grid
        /// points and if still over is cut to the highest restore point that fits, or dropped whole when none does, so the
        /// tier is never left over its cap.
        pub fn enforceBudget(self: *DiskTier) void {
            self.fs.reclaim();
            if (self.max_bytes == 0) {
                self.budget_deferred = false;
                return;
            }
            if (self.entries.items.len > 1) {
                thinOffGridPointsMode(self, false);
                evictToBudgetMulti(self);
            }
            // `evictToBudgetMulti` drains down to at most one entry (or two if one is restoring) while over budget;
            // what follows handles a sole resident.
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            if (self.entries.items.len != 1) {
                if (self.restoring != null) self.budget_deferred = true;
                return;
            }
            const e = &self.entries.items[0];
            // A poisoned entry cannot be restored; honouring the cap means dropping it, not keeping a cut corpse.
            if (e.poisoned) {
                log.info("  [disk-cache] dropped the last entry e{d} (byte budget; it is invalid)\n", .{e.id});
                removeAt(self, 0);
                self.budget_deferred = false;
                return;
            }
            // A restore is reading it (`restoring`): `HotPrefixCache.finishRestore` re-applies the cap when it ends.
            if (isRestoringEntry(self, e.id)) {
                self.budget_deferred = true;
                return;
            }
            // Its own commit is still writing it; the store's pre-flight refresh applies the cap first.
            if (entryWritesPending(self, e.id)) return;
            // Thin the sole survivor's off-grid points first (including a survivor spared while other entries existed);
            // defer `meta.json` if still over budget so a newly staged `meta.json` never blocks the cut/eviction below.
            thinOffGridPointsMode(self, true);
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            const target = entryCutTarget(self, e) orelse {
                log.info("  [disk-cache] evicted the last entry (byte budget; {d:.1} MB; no restore point fits)\n", .{mib(self.total_bytes)});
                cache_stats.process.recordEviction(.ssd, e.bytes);
                removeAt(self, 0);
                self.budget_deferred = false;
                return;
            };
            log.info("  [disk-cache] cut the last entry e{d} to {d} tokens for the {d:.1} MB byte budget\n", .{ e.id, target, mib(self.max_bytes) });
            cutEntryTo(self, 0, target);
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
                return;
            }
            log.info("  [disk-cache] evicted the last entry (byte budget; {d:.1} MB; the cut left it over)\n", .{mib(self.total_bytes)});
            cache_stats.process.recordEviction(.ssd, self.entries.items[0].bytes);
            removeAt(self, 0);
            self.budget_deferred = false;
        }

        /// The highest restore point of `e` whose kept files fit `max_bytes`: a ring or checkpoint point, or a
        /// chunk boundary on plain attention. Null when none does.
        pub fn entryCutTarget(self: *const DiskTier, e: *const IndexEntry) ?u32 {
            var best: u32 = 0;
            if (e.rings.len > 0) {
                for (e.rings) |r| {
                    if (r.pos < e.kv_len and r.pos > best and cutBytes(self, e, r.pos) <= self.max_bytes) best = r.pos;
                }
            } else if (e.ssm_positions.len > 0) {
                for (e.ssm_positions) |p| {
                    if (p < e.kv_len and p > best and cutBytes(self, e, p) <= self.max_bytes) best = p;
                }
            } else {
                var k: usize = e.chunk_bytes.len;
                while (k > 0) : (k -= 1) {
                    const p: u32 = @intCast(@min(@as(u64, k) * self.chunk_tokens, e.kv_len));
                    if (p < e.kv_len and cutBytes(self, e, p) <= self.max_bytes) {
                        best = p;
                        break;
                    }
                }
            }
            return if (best >= MIN_PERSIST_TOKENS) best else null;
        }

        /// Number of row segments (`e.grown`) needed after cutting `e` to `p`: shared between `cutBytes` and `cutEntryTo`
        /// so budget estimation and actual deletion never disagree.
        fn keepGrownForCut(e: *const IndexEntry, p: u32) usize {
            if (e.grown.len == 0 or e.grown_span == 0) return 0;
            var top: u32 = if (e.ssm_positions.len == 0) p else 0;
            for (e.ssm_positions) |pos| {
                if (pos <= p) top = @max(top, pos);
            }
            return @min(top / e.grown_span, e.grown.len);
        }

        /// What `e` bills on disk after a cut to `p`: the on-disk files it keeps at the sizes it billed them (excluding
        /// RAM-held points, which occupy 0 bytes on SSD), its spec state and its token tail gone. When `e` is the sole
        /// resident and `total_bytes > e.bytes` (inherited files whose donor was evicted still live in `total_bytes`),
        /// compute against `total_bytes` dropping all files past `p` so `entryCutTarget` matches what `cutEntryTo`
        /// actually leaves on disk (`budgetBytes`).
        pub fn cutBytes(self: *const DiskTier, e: *const IndexEntry, p: u32) u64 {
            const sole_with_inherited = self.entries.items.len == 1 and self.total_bytes > e.bytes;
            var b: u64 = if (sole_with_inherited) self.total_bytes else e.bytes;
            const keep: usize = @min((@as(usize, p) + self.chunk_tokens - 1) / self.chunk_tokens, e.chunk_bytes.len);
            for (e.chunk_bytes[keep..], keep..) |cb, i| {
                if (sole_with_inherited or i >= e.inherited_chunks) b -|= cb;
            }
            for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
                if (pos > p or heldIndex(self, e.id, pos) != null) b -|= cb;
            }
            for (e.rings) |r| {
                if (r.pos > p) b -|= r.bytes;
            }
            const keep_grown = keepGrownForCut(e, p);
            if (e.grown.len > 0 and e.grown_span > 0) {
                for (e.grown[keep_grown..], keep_grown..) |gb, i| {
                    if (sole_with_inherited or i >= e.inherited_grown) b -|= gb;
                }
            }
            b -|= e.spec_bytes;
            const spec_inh = if (sole_with_inherited) 0 else @min(e.spec_segs_inherited, e.spec_segs.len);
            for (e.spec_segs[spec_inh..]) |sg| b -|= sg.bytes;
            b -|= @as(u64, e.tokens.len -| p) * 4;
            return b;
        }

        /// Cut entry `idx` to `p` tokens: drop every file the restore point no longer reaches, shorten the token
        /// record and its manifest, and credit the volume and the tier's bill with exactly what left.
        pub fn cutEntryTo(self: *DiskTier, idx: usize, p: u32) void {
            const e = &self.entries.items[idx];
            if (p > e.tokens.len) return;
            var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
            const dir_abs = std.fmt.bufPrint(&dir_buf, "{s}/e{d}/", .{ self.root, e.id }) catch return;
            const tokens = self.allocator.dupe(u32, e.tokens[0..p]) catch return;
            if (self.writer) |w| w.fence(dir_abs);
            // Compute kept row segments BEFORE shrinking `e.ssm_positions` so an entry whose checkpoints are all
            // dropped (`pos > p`) keeps 0 segments rather than falling back to `p / grown_span`.
            const keep_grown = keepGrownForCut(e, p);
            var freed: u64 = 0;
            const keep: usize = @min((@as(usize, p) + self.chunk_tokens - 1) / self.chunk_tokens, e.chunk_bytes.len);
            var name_buf: [32]u8 = undefined;
            for (keep..e.chunk_bytes.len) |i| {
                const name = std.fmt.bufPrint(&name_buf, "c{d:0>6}.safetensors", .{i}) catch continue;
                freed += deleteCountFreed(self, dir_abs, name);
                if (i >= e.inherited_chunks) e.bytes -|= e.chunk_bytes[i];
            }
            disk_format.shrinkOwned(u64, self.allocator, &e.chunk_bytes, &e.chunk_bytes_cap, keep);
            if (e.inherited_chunks > e.chunk_bytes.len) e.inherited_chunks = @intCast(e.chunk_bytes.len);
            var w: usize = 0;
            for (e.ssm_positions, e.ssm_bytes) |pos, cb| {
                if (pos > p) {
                    if (heldIndex(self, e.id, pos)) |hi| {
                        dropHeldAt(self, hi);
                        freed += cb;
                    } else {
                        const name = std.fmt.bufPrint(&name_buf, "s{d:0>7}.safetensors", .{pos}) catch continue;
                        freed += deleteCountFreed(self, dir_abs, name);
                    }
                    e.bytes -|= cb;
                    continue;
                }
                e.ssm_positions[w] = pos;
                e.ssm_bytes[w] = cb;
                w += 1;
            }
            disk_format.shrinkOwned(u32, self.allocator, &e.ssm_positions, &e.ssm_positions_cap, w);
            disk_format.shrinkOwned(u64, self.allocator, &e.ssm_bytes, &e.ssm_bytes_cap, w);
            w = 0;
            for (e.rings) |r| {
                if (r.pos > p) {
                    const name = std.fmt.bufPrint(&name_buf, "r{d:0>7}.safetensors", .{r.pos}) catch continue;
                    freed += deleteCountFreed(self, dir_abs, name);
                    e.bytes -|= r.bytes;
                    continue;
                }
                e.rings[w] = r;
                w += 1;
            }
            disk_format.shrinkOwned(RingFile, self.allocator, &e.rings, &e.rings_cap, w);
            if (e.grown.len > 0 and e.grown_span > 0) {
                for (e.grown[keep_grown..], keep_grown..) |gb, i| {
                    const name = std.fmt.bufPrint(&name_buf, "g{d:0>5}.safetensors", .{i + 1}) catch continue;
                    freed += deleteCountFreed(self, dir_abs, name);
                    if (i >= e.inherited_grown) e.bytes -|= gb;
                }
                disk_format.shrinkOwned(u64, self.allocator, &e.grown, &e.grown_cap, keep_grown);
                if (e.inherited_grown > e.grown.len) e.inherited_grown = @intCast(e.grown.len);
            }
            // The spec describes the whole record; a cut record carries none (as the commit-time cut does).
            freed += deleteCountFreed(self, dir_abs, "spec.safetensors");
            for (0..e.spec_segs.len) |j| {
                const name = std.fmt.bufPrint(&name_buf, "p{d:0>5}.safetensors", .{j}) catch continue;
                freed += deleteCountFreed(self, dir_abs, name);
            }
            e.bytes -|= e.spec_bytes;
            const spec_inh = @min(e.spec_segs_inherited, e.spec_segs.len);
            for (e.spec_segs[spec_inh..]) |sg| e.bytes -|= sg.bytes;
            self.allocator.free(e.spec_segs);
            e.spec_segs = &.{};
            e.spec_segs_inherited = 0;
            e.spec_bytes = 0;
            e.spec_dflash = null;
            e.spec_mtp = null;
            // Trim or invalidate QSA history past `p` so stale rows from the cut tail
            // can never survive on disk and corrupt a subsequent diverged continuation.
            var qsa_added: u64 = 0;
            trimOrInvalidateQsaOnCut(self, e, dir_abs, p, &freed, &qsa_added);
            const tail: u64 = @as(u64, e.tokens.len - p) * 4;
            self.allocator.free(e.tokens);
            e.tokens = tokens;
            e.bytes -|= tail;
            e.kv_len = p;
            // Cutting below the first media row leaves a pure-text prefix; keeping the pixel key would bar text prompts.
            if (e.media_start) |ms| if (ms >= p) {
                e.vision_key = 0;
                e.media_start = null;
            };
            e.last_used = bump(self);
            e.meta_dirty = false;
            self.total_bytes = (self.total_bytes -| (freed +| tail)) +| qsa_added;
            if (self.entries.items.len == 1) e.bytes = self.total_bytes;
            var tpath_buf: [std.fs.max_path_bytes]u8 = undefined;
            if (std.fmt.bufPrint(&tpath_buf, "{s}tokens.bin", .{dir_abs})) |tpath| {
                self.fs.writeAt(tpath, true, 0, std.mem.sliceAsBytes(e.tokens), e.tokens.len * 4) catch {};
            } else |_| {}
            writeMeta(self, e.*) catch {};
        }

        fn safetensorsDtypeBytes(dtype: []const u8) ?usize {
            if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32") or std.mem.eql(u8, dtype, "U32")) return 4;
            if (std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16") or std.mem.eql(u8, dtype, "I16") or std.mem.eql(u8, dtype, "U16")) return 2;
            if (std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "BOOL")) return 1;
            if (std.mem.eql(u8, dtype, "F64") or std.mem.eql(u8, dtype, "I64") or std.mem.eql(u8, dtype, "U64")) return 8;
            return null;
        }

        fn isSafeQsaTensorKey(key: []const u8) bool {
            if (key.len == 0) return false;
            for (key) |c| {
                if (!std.ascii.isAlphanumeric(c) and c != '.' and c != '_') return false;
            }
            return true;
        }

        const QsaFileMeta = struct {
            ratio: u32 = 4,
            rows: ?u32 = null,
        };

        /// Pure-Zig safetensors slicer for `qsa.safetensors` during `cutEntryTo`:
        /// - `.pooled` tensors are sliced from `pooled_raw` (either `qsa.safetensors` or the kept
        ///   cut segment `q{keep_segs}.safetensors`) to `tail_rows / ratio` blocks.
        /// - `.aux` tensors live unsegmented in `aux_raw` (`qsa.safetensors`) as a trailing ring
        ///   holding logical rows `[old_rows - old_dim1, old_rows)`. They are sliced to
        ///   `[0 .. total_rows - old_ring_start)` when `total_rows > old_ring_start`, or omitted
        ///   when `total_rows <= old_ring_start` (retaining `.pooled` without serving stale tail rows).
        /// Rewrites `__metadata__` with `qsa_rows = total_rows`. Returns null on any mismatch so the
        /// caller falls back to full QSA invalidation.
        fn buildTrimmedQsaSafetensors(
            allocator: std.mem.Allocator,
            pooled_raw: []const u8,
            aux_raw: []const u8,
            old_rows_opt: ?u32,
            total_rows: u32,
            tail_rows: u32,
            keep_segs: usize,
            ratio: u32,
        ) ?[]u8 {
            if (pooled_raw.len < 8 or aux_raw.len < 8 or total_rows == 0 or tail_rows == 0 or ratio == 0) return null;
            const pooled_hdr_len = std.mem.readInt(u64, pooled_raw[0..8], .little);
            if (pooled_hdr_len == 0 or pooled_hdr_len > 16 * 1024 * 1024) return null;
            const pooled_data_base = std.math.add(usize, 8, std.math.cast(usize, pooled_hdr_len) orelse return null) catch return null;
            if (pooled_data_base > pooled_raw.len) return null;

            var parsed_pooled = std.json.parseFromSlice(std.json.Value, allocator, pooled_raw[8..pooled_data_base], .{}) catch return null;
            defer parsed_pooled.deinit();
            if (parsed_pooled.value != .object) return null;

            const same_src = pooled_raw.ptr == aux_raw.ptr and pooled_raw.len == aux_raw.len;
            var parsed_aux: ?std.json.Parsed(std.json.Value) = null;
            defer if (parsed_aux) |*pa| pa.deinit();
            var aux_data_base: usize = pooled_data_base;
            if (!same_src) {
                const aux_hdr_len = std.mem.readInt(u64, aux_raw[0..8], .little);
                if (aux_hdr_len == 0 or aux_hdr_len > 16 * 1024 * 1024) return null;
                aux_data_base = std.math.add(usize, 8, std.math.cast(usize, aux_hdr_len) orelse return null) catch return null;
                if (aux_data_base > aux_raw.len) return null;
                parsed_aux = std.json.parseFromSlice(std.json.Value, allocator, aux_raw[8..aux_data_base], .{}) catch return null;
                if (parsed_aux.?.value != .object) return null;
            }

            const Slice = struct {
                key: []const u8,
                dtype: []const u8,
                new_dim1: u64,
                tail_shape: []const std.json.Value,
                bytes: []const u8,
            };
            var slices = std.ArrayList(Slice).empty;
            defer slices.deinit(allocator);
            var total_data: usize = 0;

            const Slicer = struct {
                fn appendFrom(
                    alloc: std.mem.Allocator,
                    out_slices: *std.ArrayList(Slice),
                    out_total: *usize,
                    raw: []const u8,
                    data_base: usize,
                    root_obj: std.json.ObjectMap,
                    want_kind: enum { pooled, aux },
                    old_rows_in: ?u32,
                    tot_rows: u32,
                    t_rows: u32,
                    k_segs: usize,
                    rat: u32,
                ) bool {
                    var it = root_obj.iterator();
                    while (it.next()) |kv| {
                        const key = kv.key_ptr.*;
                        if (std.mem.eql(u8, key, "__metadata__")) continue;
                        if (!isSafeQsaTensorKey(key)) return false;
                        const is_pooled = std.mem.endsWith(u8, key, ".pooled");
                        const is_aux = std.mem.endsWith(u8, key, ".aux");
                        if (!is_pooled and !is_aux) return false;
                        if (want_kind == .pooled and !is_pooled) continue;
                        if (want_kind == .aux and !is_aux) continue;

                        if (kv.value_ptr.* != .object) return false;
                        const obj = kv.value_ptr.*.object;

                        const dtype_v = obj.get("dtype") orelse return false;
                        if (dtype_v != .string) return false;
                        const elem_bytes = safetensorsDtypeBytes(dtype_v.string) orelse return false;

                        const shape_v = obj.get("shape") orelse return false;
                        if (shape_v != .array or shape_v.array.items.len < 2) return false;
                        const shape_items = shape_v.array.items;
                        if (shape_items[0] != .integer or shape_items[0].integer != 1) return false;
                        if (shape_items[1] != .integer or shape_items[1].integer <= 0) return false;
                        const old_dim1: u64 = @intCast(shape_items[1].integer);

                        const new_dim1: u64 = switch (want_kind) {
                            .pooled => blk: {
                                const nb = @as(u64, t_rows) / @as(u64, rat);
                                if (nb == 0) {
                                    if (k_segs > 0) continue;
                                    return false;
                                }
                                if (nb > old_dim1) return false;
                                break :blk nb;
                            },
                            .aux => blk: {
                                const old_rows = old_rows_in orelse return false;
                                if (old_rows < tot_rows or old_dim1 > old_rows) return false;
                                const old_ring_start: u64 = @as(u64, old_rows) - old_dim1;
                                if (@as(u64, tot_rows) <= old_ring_start) continue;
                                const keep = @as(u64, tot_rows) - old_ring_start;
                                if (keep == 0 or keep > old_dim1) return false;
                                break :blk keep;
                            },
                        };

                        var inner: u64 = elem_bytes;
                        for (shape_items[2..]) |dim_v| {
                            if (dim_v != .integer or dim_v.integer <= 0) return false;
                            inner = std.math.mul(u64, inner, @intCast(dim_v.integer)) catch return false;
                        }
                        const new_len_u64 = std.math.mul(u64, new_dim1, inner) catch return false;
                        const new_len = std.math.cast(usize, new_len_u64) orelse return false;

                        const offs_v = obj.get("data_offsets") orelse return false;
                        if (offs_v != .array or offs_v.array.items.len != 2) return false;
                        if (offs_v.array.items[0] != .integer or offs_v.array.items[1] != .integer) return false;
                        if (offs_v.array.items[0].integer < 0 or offs_v.array.items[1].integer < offs_v.array.items[0].integer) return false;
                        const off0 = std.math.cast(usize, offs_v.array.items[0].integer) orelse return false;
                        const off1 = std.math.cast(usize, offs_v.array.items[1].integer) orelse return false;
                        if (off1 - off0 < new_len) return false;
                        const src_start = std.math.add(usize, data_base, off0) catch return false;
                        const src_end = std.math.add(usize, src_start, new_len) catch return false;
                        if (src_end > raw.len) return false;

                        out_total.* = std.math.add(usize, out_total.*, new_len) catch return false;
                        out_slices.append(alloc, .{
                            .key = key,
                            .dtype = dtype_v.string,
                            .new_dim1 = new_dim1,
                            .tail_shape = shape_items[2..],
                            .bytes = raw[src_start..src_end],
                        }) catch return false;
                    }
                    return true;
                }
            };

            if (!Slicer.appendFrom(allocator, &slices, &total_data, pooled_raw, pooled_data_base, parsed_pooled.value.object, .pooled, old_rows_opt, total_rows, tail_rows, keep_segs, ratio)) {
                return null;
            }
            const aux_obj = if (parsed_aux) |pa| pa.value.object else parsed_pooled.value.object;
            if (!Slicer.appendFrom(allocator, &slices, &total_data, aux_raw, aux_data_base, aux_obj, .aux, old_rows_opt, total_rows, tail_rows, keep_segs, ratio)) {
                return null;
            }
            if (slices.items.len == 0) return null;

            std.mem.sort(Slice, slices.items, {}, struct {
                fn lt(_: void, a: Slice, b: Slice) bool {
                    return std.mem.lessThan(u8, a.key, b.key);
                }
            }.lt);

            var hdr = std.ArrayList(u8).empty;
            defer hdr.deinit(allocator);
            hdr.print(allocator, "{{\"__metadata__\":{{\"qsa_ratio\":\"{d}\",\"qsa_rows\":\"{d}\"}}", .{ ratio, total_rows }) catch return null;
            var cur_off: usize = 0;
            for (slices.items) |sl| {
                hdr.print(allocator, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[1,{d}", .{ sl.key, sl.dtype, sl.new_dim1 }) catch return null;
                for (sl.tail_shape) |dim_v| {
                    hdr.print(allocator, ",{d}", .{dim_v.integer}) catch return null;
                }
                hdr.print(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ cur_off, cur_off + sl.bytes.len }) catch return null;
                cur_off += sl.bytes.len;
            }
            hdr.append(allocator, '}') catch return null;
            while (hdr.items.len % 8 != 0) hdr.append(allocator, ' ') catch return null;

            const out_len = std.math.add(usize, 8 + hdr.items.len, total_data) catch return null;
            const out = allocator.alloc(u8, out_len) catch return null;
            std.mem.writeInt(u64, out[0..8], hdr.items.len, .little);
            @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);
            var dst: usize = 8 + hdr.items.len;
            for (slices.items) |sl| {
                @memcpy(out[dst .. dst + sl.bytes.len], sl.bytes);
                dst += sl.bytes.len;
            }
            return out;
        }

        fn parseQsaMetaFromSafetensors(allocator: std.mem.Allocator, raw: []const u8) QsaFileMeta {
            var out: QsaFileMeta = .{};
            if (raw.len < 8) return out;
            const hdr_len = std.mem.readInt(u64, raw[0..8], .little);
            if (hdr_len == 0 or hdr_len > 16 * 1024 * 1024) return out;
            const data_base = std.math.add(usize, 8, std.math.cast(usize, hdr_len) orelse return out) catch return out;
            if (data_base > raw.len) return out;
            var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw[8..data_base], .{}) catch return out;
            defer parsed.deinit();
            if (parsed.value != .object) return out;
            const meta = parsed.value.object.get("__metadata__") orelse return out;
            if (meta != .object) return out;
            if (meta.object.get("qsa_ratio")) |rv| {
                if (rv == .string) {
                    if (std.fmt.parseInt(u32, rv.string, 10)) |ratio| {
                        if (ratio >= 1 and ratio <= 64) out.ratio = ratio;
                    } else |_| {}
                }
            }
            if (meta.object.get("qsa_rows")) |rowv| {
                if (rowv == .string) {
                    if (std.fmt.parseInt(u32, rowv.string, 10)) |rows| {
                        if (rows > 0) out.rows = rows;
                    } else |_| {}
                }
            }
            return out;
        }

        /// Trims `qsa.safetensors` (and any `q<j>.safetensors` segments) to `p` rows when
        /// `cutEntryTo` shortens an entry below `e.qsa_history_rows`, or invalidates (unlinks)
        /// them if trimming is not possible so stale rows past `p` never survive on disk.
        fn trimOrInvalidateQsaOnCut(
            self: *DiskTier,
            e: *IndexEntry,
            dir_abs: []const u8,
            p: u32,
            freed: *u64,
            added: *u64,
        ) void {
            if (e.qsa_history_bytes == 0 and e.qsa_history_rows == 0 and e.qsa_segs.len == 0) return;
            const segs_exceed = e.qsa_segs.len > 0 and (self.seg_span == 0 or p == 0 or @as(u64, e.qsa_segs.len) * self.seg_span >= p);
            if (e.qsa_history_rows <= p and !segs_exceed) return;

            var name_buf: [32]u8 = undefined;
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            const qpath = std.fmt.bufPrint(&path_buf, "{s}qsa.safetensors", .{dir_abs}) catch null;

            // Attempt lossless in-place trim so the cut entry stays restorable at <= p with zero stale tail rows.
            trim_blk: {
                if (p == 0 or qpath == null) break :trim_blk;
                if (e.qsa_segs.len > 0 and self.seg_span == 0) break :trim_blk;
                const qraw = self.fs.readSafetensorsAlloc(self.allocator, qpath.?, 64 * 1024 * 1024) orelse break :trim_blk;
                defer self.allocator.free(qraw);
                const meta = parseQsaMetaFromSafetensors(self.allocator, qraw);
                const keep_segs: usize = if (e.qsa_segs.len > 0)
                    @min((@as(usize, p) - 1) / self.seg_span, e.qsa_segs.len)
                else
                    0;
                const tail_rows: u32 = p - @as(u32, @intCast(keep_segs)) * self.seg_span;
                var seg_raw: ?[]u8 = null;
                defer if (seg_raw) |sr| self.allocator.free(sr);
                const pooled_raw: []const u8 = if (keep_segs == e.qsa_segs.len) qraw else blk: {
                    var sp_buf: [std.fs.max_path_bytes]u8 = undefined;
                    const sp = std.fmt.bufPrint(&sp_buf, "{s}q{d:0>5}.safetensors", .{ dir_abs, keep_segs }) catch break :trim_blk;
                    seg_raw = self.fs.readSafetensorsAlloc(self.allocator, sp, 64 * 1024 * 1024) orelse break :trim_blk;
                    break :blk seg_raw.?;
                };
                const trimmed = buildTrimmedQsaSafetensors(self.allocator, pooled_raw, qraw, meta.rows, p, tail_rows, keep_segs, meta.ratio) orelse break :trim_blk;
                defer self.allocator.free(trimmed);
                const kept_segs: []SideSeg = if (keep_segs > 0)
                    (self.allocator.dupe(SideSeg, e.qsa_segs[0..keep_segs]) catch break :trim_blk)
                else
                    &.{};

                // Unlink old qsa.safetensors first so a hard-linked sibling's inode is never mutated.
                freed.* += deleteCountFreed(self, dir_abs, "qsa.safetensors");
                const new_bytes = self.fs.saveSafetensorsBytesNow(qpath.?, trimmed, .qsa) catch {
                    if (keep_segs > 0) self.allocator.free(kept_segs);
                    // Old qsa.safetensors was already unlinked; fall through to full invalidation.
                    if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
                    e.qsa_history_bytes = 0;
                    e.qsa_history_rows = 0;
                    e.inherited_qsa = false;
                    break :trim_blk;
                };
                for (keep_segs..e.qsa_segs.len) |j| {
                    const name = std.fmt.bufPrint(&name_buf, "q{d:0>5}.safetensors", .{j}) catch continue;
                    freed.* += deleteCountFreed(self, dir_abs, name);
                    if (j >= e.qsa_segs_inherited) e.bytes -|= e.qsa_segs[j].bytes;
                }
                if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
                e.bytes +|= new_bytes;
                added.* +|= new_bytes;
                self.allocator.free(e.qsa_segs);
                e.qsa_segs = kept_segs;
                e.qsa_segs_inherited = @min(e.qsa_segs_inherited, @as(u32, @intCast(keep_segs)));
                e.qsa_history_bytes = new_bytes;
                e.qsa_history_rows = p;
                e.inherited_qsa = false;
                return;
            }

            // Fallback: invalidate QSA files wholesale so zero stale rows past `p` survive.
            freed.* += deleteCountFreed(self, dir_abs, "qsa.safetensors");
            for (0..e.qsa_segs.len) |j| {
                const name = std.fmt.bufPrint(&name_buf, "q{d:0>5}.safetensors", .{j}) catch continue;
                freed.* += deleteCountFreed(self, dir_abs, name);
            }
            if (!e.inherited_qsa) e.bytes -|= e.qsa_history_bytes;
            const qsa_inh = @min(e.qsa_segs_inherited, e.qsa_segs.len);
            for (e.qsa_segs[qsa_inh..]) |sg| e.bytes -|= sg.bytes;
            self.allocator.free(e.qsa_segs);
            e.qsa_segs = &.{};
            e.qsa_segs_inherited = 0;
            e.qsa_history_bytes = 0;
            e.qsa_history_rows = 0;
            e.inherited_qsa = false;
        }

        /// Bytes deleting `<dir_abs><name>` returns to the volume: its size when it is the last link, else 0.
        pub fn deleteCountFreed(self: *DiskTier, dir_abs: []const u8, name: []const u8) u64 {
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            const path = std.fmt.bufPrint(&path_buf, "{s}{s}", .{ dir_abs, name }) catch return 0;
            const st = self.fs.stat(path) orelse return 0;
            self.fs.deleteFile(path);
            return if (st.nlink <= 1) st.size else 0;
        }

        /// Before a whole record goes for room: every record gives up its restore points off the grid but its newest
        /// point, least recently used first, until the tier fits. A point there is one turn's fallback; a record is a
        /// conversation. A point held in RAM takes no room and stays.
        pub fn thinOffGridPoints(self: *DiskTier) void {
            thinOffGridPointsMode(self, false);
        }

        fn thinOffGridPointsMode(self: *DiskTier, defer_sole_meta_if_over: bool) void {
            if (self.entries.items.len == 0) return;
            var freed: u64 = 0;
            var points: usize = 0;
            // The most recently used record (highest `(last_used, idx)`) is spared while older entries exist.
            var newest_idx: usize = 0;
            for (self.entries.items, 0..) |*e, i| {
                if (e.last_used > self.entries.items[newest_idx].last_used or
                    (e.last_used == self.entries.items[newest_idx].last_used and i > newest_idx))
                {
                    newest_idx = i;
                }
            }
            var have_prev = false;
            var prev_used: u64 = 0;
            var prev_idx: usize = 0;
            while (budgetBytes(self) > self.max_bytes) {
                var next: ?usize = null;
                for (self.entries.items, 0..) |*e, i| {
                    if (have_prev and (e.last_used < prev_used or (e.last_used == prev_used and i <= prev_idx))) continue;
                    if (next) |n| {
                        const ne = &self.entries.items[n];
                        if (e.last_used < ne.last_used or (e.last_used == ne.last_used and i < n)) next = i;
                    } else {
                        next = i;
                    }
                }
                const idx = next orelse break;
                const e = &self.entries.items[idx];
                have_prev = true;
                prev_used = e.last_used;
                prev_idx = idx;
                // The most recently used record is the conversation being served: its points are the next turn's.
                if (idx == newest_idx and self.entries.items.len > 1) continue;
                if (e.poisoned or e.ssm_positions.len < 2 or entryWritesPending(self, e.id) or isRestoringEntry(self, e.id)) continue;
                const grid = pointGridFor(self, e);
                const id = e.id;
                const newest = e.ssm_positions[e.ssm_positions.len - 1];
                var at: usize = 0;
                var dropped = false;
                while (at < self.entries.items[idx].ssm_positions.len and budgetBytes(self) > self.max_bytes) {
                    const p = self.entries.items[idx].ssm_positions[at];
                    if (p == newest or p % grid == 0 or heldIndex(self, id, p) != null) {
                        at += 1;
                        continue;
                    }
                    freed += self.entries.items[idx].ssm_bytes[at];
                    points += 1;
                    dropped = true;
                    deleteSsmFile(self, id, p);
                    unlistPoint(self, id, p);
                }
                if (dropped) {
                    self.fs.reclaim();
                    // When `enforceBudget` is immediately about to cut or evict this still-over-budget sole entry, skip
                    // staging `meta.json` here (both `cutEntryTo` and `removeAt` write/delete it next).
                    const skip_meta = defer_sole_meta_if_over and self.entries.items.len == 1 and budgetBytes(self) > self.max_bytes;
                    if (!skip_meta) {
                        // The record on disk names its points: it follows the list at once, not at the entry's next commit.
                        writeMeta(self, self.entries.items[idx]) catch |err| {
                            self.entries.items[idx].meta_dirty = true;
                            log.warn("  [disk-cache] e{d}: the record of its thinned points was not written ({s})\n", .{ id, @errorName(err) });
                        };
                    }
                }
            }
            if (points > 0) log.info("  [disk-cache] dropped {d} restore points off the grid ({d:.1} MB) before any record (byte budget)\n", .{ points, mib(freed) });
        }

        fn evictToBudgetMulti(self: *DiskTier) void {
            while (self.entries.items.len > 1) {
                const held = budgetBytes(self);
                if (held <= self.max_bytes) break;
                const idx = evictionVictim(self, held - self.max_bytes) orelse break;
                const e = &self.entries.items[idx];
                log.info("  [disk-cache] evicted e{d} (byte budget; {d:.1} MB of {d:.1} MB over)\n", .{ e.id, mib(diskBytesFreedAndLogical(self, e).freed), mib(held - self.max_bytes) });
                cache_stats.process.recordEviction(.ssd, e.bytes);
                bequeathPoint(self, idx);
                removeAt(self, idx);
            }
        }

        pub fn gcToBudget(self: *DiskTier) void {
            // Files the writer replaced since the last GC left dead bytes; an eviction reclaims its own.
            self.fs.reclaim();
            if (self.max_bytes == 0) {
                self.budget_deferred = false;
                return;
            }
            thinOffGridPoints(self);
            evictToBudgetMulti(self);
            if (budgetBytes(self) <= self.max_bytes) {
                self.budget_deferred = false;
            } else if (self.restoring != null) {
                self.budget_deferred = true;
            }
        }

        pub fn writeMeta(self: *DiskTier, e: IndexEntry) !void {
            var buf = std.ArrayList(u8).empty;
            defer buf.deinit(self.allocator);
            try renderMeta(self, &buf, e);

            const final_path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json", .{ self.root, e.id });
            // One owner per branch: the staged branch hands `final_path` over on every path (a `defer`
            // does not cancel an enclosing `errdefer`, and that was a double free on ENOSPC).
            if (self.writer) |w| {
                // The index rides the same FIFO queue as the chunks, so it is the last file to land.
                // Its rendering is handed over, not copied, once the permit has room for it.
                w.waitForRoom(buf.items.len);
                const bytes = buf.toOwnedSlice(self.allocator) catch |err| {
                    self.allocator.free(final_path);
                    return err;
                };
                return self.fs.stageBytes(w, final_path, bytes, .meta);
            }
            defer self.allocator.free(final_path);
            const tmp_path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json.{d}.tmp", .{ self.root, e.id, std.c.getpid() });
            defer self.allocator.free(tmp_path);
            errdefer self.stats.recordFailed(buf.items.len);
            try self.fs.writeRenamed(tmp_path, final_path, buf.items);
            self.stats.recordWritten(.meta, buf.items.len);
        }


        pub fn renderMeta(self: *DiskTier, out: *std.ArrayList(u8), e: IndexEntry) !void {
            return disk_format.renderMeta(self.allocator, out, e, self.chunk_tokens);
        }

        pub fn scan(self: *DiskTier) !void {
            const dents = self.fs.list(self.allocator, self.root) catch return;
            defer kv_disk_fs.Fs.freeEntries(self.allocator, dents);

            // Collected (entry, mtime) pairs; sorted by mtime → LRU order.
            const Pending = struct { e: IndexEntry, mtime: i128 };
            var pending = std.ArrayList(Pending).empty;
            defer pending.deinit(self.allocator);

            for (dents) |dent| {
                if (!dent.is_dir) continue;
                if (dent.name.len < 2 or dent.name[0] != 'e') continue;
                const id = std.fmt.parseInt(u64, dent.name[1..], 10) catch continue;
                // Never reuse an id that has ever existed on disk — even a
                // dropped leftover's delete could fail and leave a dirty dir.
                if (id >= self.next_id) self.next_id = id + 1;
                if (loadEntry(self, id)) |loaded| {
                    pending.append(self.allocator, .{ .e = loaded.e, .mtime = loaded.mtime }) catch {
                        var le = loaded.e;
                        freeIndexEntryOwned(self, &le);
                        continue;
                    };
                } else {
                    // Crash leftover / corrupt — remove it. No age bar: `root_lock` keeps every other
                    // writer out of this root, so an index-less entry has no live writer.
                    log.info("  [disk-cache] dropping incomplete entry e{d}\n", .{id});
                    deleteEntryDir(self, id);
                }
            }

            std.mem.sort(Pending, pending.items, {}, struct {
                fn lessThan(_: void, a: Pending, b: Pending) bool {
                    return a.mtime < b.mtime;
                }
            }.lessThan);

            // Shared chunk files are counted once.
            var seen = std.AutoHashMap(u64, void).init(self.allocator);
            defer seen.deinit();
            for (pending.items) |*p| {
                p.e.last_used = bump(self);
                billChunksOnce(self, &p.e, &seen);
                self.entries.append(self.allocator, p.e) catch {
                    freeIndexEntryOwned(self, &p.e);
                    continue;
                };
                self.total_bytes += p.e.bytes;
            }
            if (self.entries.items.len > 0) {
                log.info("  [disk-cache] scanned {d} persisted entries ({d:.1} MB) at {s}\n", .{
                    self.entries.items.len,
                    @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0),
                    self.root,
                });
            }
        }

        /// Re-bill a scanned entry's chunk files against the inodes already counted this scan: the
        /// first entry to see an inode pays for it.
        pub fn billChunksOnce(self: *DiskTier, e: *IndexEntry, seen: *std.AutoHashMap(u64, void)) void {
            var billed: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
            for ([_][]const SideSeg{ e.spec_segs, e.qsa_segs }, "pq") |segs, letter| {
                for (segs, 0..) |sg, j| {
                    const sp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/{c}{d:0>5}.safetensors", .{ self.root, e.id, letter, j }) catch {
                        billed += sg.bytes;
                        continue;
                    };
                    defer self.allocator.free(sp);
                    billed += billSharedFile(&self.fs, sp, sg.bytes, seen);
                }
            }
            for (e.ssm_bytes) |b| billed += b;
            for (e.grown, 0..) |gb, i| {
                const gp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ self.root, e.id, i + 1 }) catch {
                    billed += gb;
                    continue;
                };
                defer self.allocator.free(gp);
                billed += billSharedFile(&self.fs, gp, gb, seen);
            }
            for (e.rings) |r| billed += r.bytes;
            if (e.qsa_history_bytes > 0) {
                if (std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, e.id })) |qp| {
                    defer self.allocator.free(qp);
                    if (self.fs.stat(qp)) |st| {
                        if (st.nlink <= 1) {
                            billed += st.size;
                        } else {
                            const ino: u64 = @intCast(st.inode);
                            if (seen.getOrPut(ino)) |gop| {
                                if (!gop.found_existing) billed += st.size;
                            } else |_| {
                                billed += st.size;
                            }
                        }
                    } else if (!e.inherited_qsa) {
                        billed += e.qsa_history_bytes;
                    }
                } else |_| {
                    if (!e.inherited_qsa) billed += e.qsa_history_bytes;
                }
            }
            for (e.chunk_bytes, 0..) |cb, i| {
                const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, e.id, i }) catch {
                    billed += cb;
                    continue;
                };
                defer self.allocator.free(cp);
                billed += billSharedFile(&self.fs, cp, cb, seen);
            }
            e.bytes = billed;
        }

        pub fn loadEntry(self: *DiskTier, id: u64) ?struct { e: IndexEntry, mtime: i128 } {
            const meta_path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/meta.json", .{ self.root, id }) catch return null;
            defer self.allocator.free(meta_path);

            const stat = self.fs.stat(meta_path) orelse return null;
            const content = self.fs.readAlloc(self.allocator, meta_path, 64 * 1024) orelse return null;
            defer self.allocator.free(content);

            var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, content, .{}) catch return null;
            defer parsed.deinit();
            if (parsed.value != .object) return null;
            const obj = parsed.value.object;

            // v2 = pure-attention (no ssm field); v3 adds SSM checkpoints; v4
            // adds optional spec snapshots; v5 the in-checkpoint MTP head's QSA half; v6 inherited
            // chunks; v9 ring restore points; v10 the media identity; v11 row segments. All restore; a
            // lower-version entry just carries none of the newer state, and a pre-v10 one holds no media row.
            const man = disk_format.parseManifest(obj) orelse return null;
            // v6: the leading `inherited_chunks` chunk files are hard links into a donor's.
            const inherited_rec = man.inherited_chunks;
            var kv_len = man.kv_len;
            const n_tokens = man.tokens;
            const chunk_tokens = man.chunk_tokens;
            const chunk_bytes_items = man.chunk_bytes;

            // Chunk geometry must match this tier's configuration — a stale root
            // written under a different chunk size can't be extended coherently.
            if (chunk_tokens != self.chunk_tokens) return null;
            if (kv_len == 0 or kv_len > n_tokens) return null;

            const n_chunks: u64 = std.math.divCeil(u64, kv_len, chunk_tokens) catch return null;
            if (chunk_bytes_items.len != n_chunks) return null;

            // Validate each chunk file's size against the recorded one. A kill -9
            // mid-flush truncates the chunk being (re)written while meta still
            // describes the previous valid state — restoring it would poison the
            // cache (live: MLX "invalid data offsets exceeding the size of the
            // file"). Clamp to the last contiguous valid chunk and salvage the
            // prefix.
            var valid_chunks: u64 = 0;
            while (valid_chunks < n_chunks) : (valid_chunks += 1) {
                const want = disk_format.valueU64(chunk_bytes_items[@intCast(valid_chunks)]) orelse break;
                const cp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, id, valid_chunks }) catch return null;
                defer self.allocator.free(cp);
                const have = self.fs.size(cp) orelse break;
                if (have != want) break;
            }
            if (valid_chunks < n_chunks) {
                const salvaged = valid_chunks * chunk_tokens;
                log.info("  [disk-cache] e{d}: chunk {d} invalid — salvaging {d}/{d} tokens\n", .{ id, valid_chunks, salvaged, kv_len });
                kv_len = salvaged;
                if (kv_len < MIN_PERSIST_TOKENS) return null;
            }

            const chunk_bytes = self.allocator.alloc(u64, @intCast(valid_chunks)) catch return null;
            for (chunk_bytes, 0..) |*cb, i| cb.* = disk_format.valueU64(chunk_bytes_items[i]).?;

            // Token record.
            const tokens_path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/tokens.bin", .{ self.root, id }) catch {
                self.allocator.free(chunk_bytes);
                return null;
            };
            defer self.allocator.free(tokens_path);
            const raw = self.fs.readAlloc(self.allocator, tokens_path, 64 * 1024 * 1024) orelse {
                self.allocator.free(chunk_bytes);
                return null;
            };
            defer self.allocator.free(raw);
            // Longer is an extend's append that died before its manifest landed: the first `n_tokens` are the record.
            const want_tok_bytes = std.math.mul(u64, n_tokens, 4) catch {
                self.allocator.free(chunk_bytes);
                return null;
            };
            if (raw.len < want_tok_bytes) {
                self.allocator.free(chunk_bytes);
                return null;
            }
            const tokens = self.allocator.alloc(u32, n_tokens) catch {
                self.allocator.free(chunk_bytes);
                return null;
            };
            for (tokens, 0..) |*t, i| {
                t.* = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            }

            const inherited: u32 = @intCast(@min(inherited_rec, chunk_bytes.len));
            var total: u64 = @as(u64, tokens.len) * 4;
            for (chunk_bytes[inherited..]) |cb| total += cb;

            // v11 row segments, kept up to the first one whose file is missing or the wrong size: a restore point
            // leaning on a later segment is dropped below.
            var grown_recorded: []const std.json.Value = &.{};
            var grown_valid: usize = 0;
            var grown_span: u32 = 0;
            var grown_rec_span: u32 = 1;
            var grown_inherited: u32 = 0;
            if (man.grown) |gm| grown_blk: {
                grown_recorded = gm.bytes;
                grown_rec_span = gm.span;
                grown_inherited = gm.inherited orelse break :grown_blk;
                for (grown_recorded, 1..) |bv, j| {
                    const want = disk_format.valueU64(bv) orelse break;
                    const gp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ self.root, id, j }) catch break;
                    defer self.allocator.free(gp);
                    const have = self.fs.size(gp) orelse break;
                    if (have != want) break;
                    grown_valid = j;
                    total += have;
                }
                if (grown_valid > 0) grown_span = gm.span;
            }

            // v3 SSM checkpoints (v2 entries have no "ssm" field → pure-attention,
            // stays empty). Each file's size is validated against the recorded one
            // — the same kill -9 salvage as chunks: a position whose file mismatches
            // (or now sits beyond a salvaged-down kv_len) is dropped individually.
            var ssm_positions: []u32 = &[_]u32{};
            var ssm_bytes: []u64 = &[_]u64{};
            const had_ssm_listed = man.ssm.len > 0;
            var pos_list = std.ArrayList(u32).empty;
            defer pos_list.deinit(self.allocator);
            var byte_list = std.ArrayList(u64).empty;
            defer byte_list.deinit(self.allocator);
            for (man.ssm) |it_v| {
                const item = disk_format.ssmItem(it_v) orelse continue;
                const pos = item.pos;
                const szrec = item.bytes;
                if (pos == 0 or pos > kv_len) continue; // beyond the salvaged KV → unusable
                if (grown_recorded.len > 0 and pos / grown_rec_span > grown_valid) continue; // its rows are in a lost segment
                const sp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, id, pos }) catch continue;
                defer self.allocator.free(sp);
                const have = self.fs.size(sp) orelse continue;
                if (have != szrec) continue; // truncated mid-flush — drop this position
                pos_list.append(self.allocator, @intCast(pos)) catch continue;
                byte_list.append(self.allocator, szrec) catch {
                    _ = pos_list.pop();
                    continue;
                };
            }
            if (pos_list.items.len > 0) {
                // meta lists positions ascending, but re-sort defensively so
                // highestSsmPosAtOrBelow / retention can trust the order.
                const Pair = struct { pos: u32, bytes: u64 };
                const pairs = self.allocator.alloc(Pair, pos_list.items.len) catch {
                    self.allocator.free(tokens);
                    self.allocator.free(chunk_bytes);
                    return null;
                };
                defer self.allocator.free(pairs);
                for (pairs, 0..) |*pr, i| pr.* = .{ .pos = pos_list.items[i], .bytes = byte_list.items[i] };
                std.mem.sort(Pair, pairs, {}, struct {
                    fn lt(_: void, a: Pair, b: Pair) bool {
                        return a.pos < b.pos;
                    }
                }.lt);
                // Deduplicate positions defensively so a hand-edited manifest cannot double-bill or repeat entries.
                var unique_ssm: usize = 0;
                for (pairs) |pr| {
                    if (unique_ssm == 0 or pairs[unique_ssm - 1].pos != pr.pos) {
                        pairs[unique_ssm] = pr;
                        unique_ssm += 1;
                    }
                }
                const uniq_pairs = pairs[0..unique_ssm];
                const sp_arr = self.allocator.alloc(u32, uniq_pairs.len) catch {
                    self.allocator.free(tokens);
                    self.allocator.free(chunk_bytes);
                    return null;
                };
                const sb_arr = self.allocator.alloc(u64, uniq_pairs.len) catch {
                    self.allocator.free(sp_arr);
                    self.allocator.free(tokens);
                    self.allocator.free(chunk_bytes);
                    return null;
                };
                for (uniq_pairs, 0..) |pr, i| {
                    sp_arr[i] = pr.pos;
                    sb_arr[i] = pr.bytes;
                    total += pr.bytes;
                }
                ssm_positions = sp_arr;
                ssm_bytes = sb_arr;
            }
            // A hybrid entry (SSM listed in meta) whose checkpoints ALL failed
            // validation is unusable — KV without any SSM state can't restore a
            // recurrent arch (the RAM path resets to cold in that case too). Drop
            // it wholesale.
            if (had_ssm_listed and ssm_positions.len == 0) {
                log.info("  [disk-cache] e{d}: all SSM checkpoints invalid — dropping hybrid entry\n", .{id});
                self.allocator.free(tokens);
                self.allocator.free(chunk_bytes);
                return null;
            }

            // v9 ring restore points, salvaged per file like the SSM checkpoints. A ringed entry whose
            // files all fail restores nothing (its chunks lack the ringed layers): dropped wholesale.
            var rings: []RingFile = &.{};
            if (man.ring.len > 0) {
                var list = std.ArrayList(RingFile).empty;
                defer list.deinit(self.allocator);
                for (man.ring) |it_v| {
                    const item = disk_format.ringItem(it_v) orelse continue;
                    const pos = item.pos;
                    const rows = item.rows;
                    const szrec = item.bytes;
                    if (pos > kv_len or rows == 0 or rows > pos) continue;
                    const rp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/r{d:0>7}.safetensors", .{ self.root, id, pos }) catch continue;
                    defer self.allocator.free(rp);
                    const have = self.fs.size(rp) orelse continue;
                    if (have != szrec) continue; // truncated mid-flush — drop this position
                    list.append(self.allocator, .{ .pos = pos, .rows = rows, .bytes = szrec }) catch continue;
                }
                std.mem.sort(RingFile, list.items, {}, struct {
                    fn lt(_: void, a: RingFile, b: RingFile) bool {
                        return a.pos < b.pos;
                    }
                }.lt);
                var unique_rings: usize = 0;
                for (list.items) |r| {
                    if (unique_rings == 0 or list.items[unique_rings - 1].pos != r.pos) {
                        list.items[unique_rings] = r;
                        unique_rings += 1;
                    }
                }
                list.shrinkRetainingCapacity(unique_rings);
                rings = if (list.items.len == 0) &.{} else list.toOwnedSlice(self.allocator) catch &.{};
                if (rings.len == 0) {
                    log.info("  [disk-cache] e{d}: no valid ring file — dropping ringed entry\n", .{id});
                    self.allocator.free(tokens);
                    self.allocator.free(chunk_bytes);
                    self.allocator.free(ssm_positions);
                    self.allocator.free(ssm_bytes);
                    return null;
                }
                for (rings) |r| total += r.bytes;
            }

            var qsa_history_bytes: u64 = 0;
            var qsa_history_rows: u32 = 0;
            var inherited_qsa = false;
            var qsa_segs: []SideSeg = &.{};
            var qsa_segs_inherited: u32 = 0;
            if (man.qsa_history) |qh| qh_blk: {
                const rec_bytes = qh.bytes;
                const rec_rows = qh.rows;
                const qp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/qsa.safetensors", .{ self.root, id }) catch break :qh_blk;
                defer self.allocator.free(qp);
                const have = self.fs.size(qp) orelse break :qh_blk;
                if (have != rec_bytes) {
                    log.info("  [disk-cache] e{d}: qsa history size mismatch — dropping the history\n", .{id});
                    break :qh_blk;
                }
                if (qh.segs) |sm| {
                    const got = scanSegs(self, id, 'q', sm) orelse {
                        log.info("  [disk-cache] e{d}: qsa history segment missing or short — dropping the history\n", .{id});
                        break :qh_blk;
                    };
                    qsa_segs = got.segs;
                    qsa_segs_inherited = got.inherited;
                    total += got.own_bytes;
                }
                inherited_qsa = qh.inherited;
                qsa_history_bytes = rec_bytes;
                qsa_history_rows = @min(rec_rows, @as(u32, @intCast(kv_len)));
                if (!inherited_qsa) total += rec_bytes;
            }

            // v4 spec snapshots: validated by recorded file size (kill -9
            // salvage), but a bad spec drops only the SPEC — a restore then
            // starts blind, which is today's v2/v3 behavior anyway.
            var spec_bytes: u64 = 0;
            var spec_dflash: ?SpecMeta = null;
            var spec_mtp: ?SpecMeta = null;
            var spec_segs: []SideSeg = &.{};
            var spec_segs_inherited: u32 = 0;
            if (man.spec) |sc| parse_spec: {
                const rec_bytes = sc.bytes;
                // Spare segments a spec-less commit kept: no sidecar, no spec.
                const spare = rec_bytes == 0;
                if (!spare) {
                    const sp = std.fmt.allocPrint(self.allocator, "{s}/e{d}/spec.safetensors", .{ self.root, id }) catch break :parse_spec;
                    defer self.allocator.free(sp);
                    const have = self.fs.size(sp) orelse break :parse_spec;
                    if (have != rec_bytes) {
                        log.info("  [disk-cache] e{d}: spec sidecar size mismatch — dropping the spec\n", .{id});
                        break :parse_spec;
                    }
                }
                // Every listed segment must be whole, or the history is not.
                var seg_total: u64 = 0;
                if (sc.segs) |sm| {
                    const got = scanSegs(self, id, 'p', sm) orelse {
                        log.info("  [disk-cache] e{d}: spec segment missing or short — dropping the spec\n", .{id});
                        break :parse_spec;
                    };
                    spec_segs = got.segs;
                    spec_segs_inherited = got.inherited;
                    seg_total = got.own_bytes;
                }
                if (spare) {
                    total += seg_total;
                    break :parse_spec;
                }
                spec_dflash = sc.dflash;
                spec_mtp = sc.mtp;
                if (spec_dflash == null and spec_mtp == null) {
                    self.allocator.free(spec_segs);
                    spec_segs = &.{};
                    spec_segs_inherited = 0;
                    break :parse_spec;
                }
                spec_bytes = rec_bytes;
                total += rec_bytes + seg_total;
            }

            const vision_key: u64 = if (man.media) |md| md.key else 0;
            const media_start: ?u32 = if (man.media) |md| md.start else null;

            const grown = self.allocator.alloc(u64, grown_valid) catch {
                self.allocator.free(tokens);
                self.allocator.free(chunk_bytes);
                self.allocator.free(ssm_positions);
                self.allocator.free(ssm_bytes);
                self.allocator.free(rings);
                self.allocator.free(spec_segs);
                self.allocator.free(qsa_segs);
                return null;
            };
            for (grown, grown_recorded[0..grown_valid]) |*g, rec| g.* = disk_format.valueU64(rec).?;

            return .{
                .e = .{
                    .id = id,
                    .tokens = tokens,
                    .grown = grown,
                    .grown_span = grown_span,
                    .inherited_grown = @min(grown_inherited, @as(u32, @intCast(grown_valid))),
                    .kv_len = @intCast(kv_len),
                    .has_tools = man.has_tools,
                    .vision_key = vision_key,
                    .media_start = media_start,
                    .quant = man.quant,
                    .bytes = total,
                    .inherited_chunks = inherited,
                    .chunk_bytes = chunk_bytes,
                    .ssm_positions = ssm_positions,
                    .ssm_bytes = ssm_bytes,
                    .spec_bytes = spec_bytes,
                    .spec_dflash = spec_dflash,
                    .spec_mtp = spec_mtp,
                    .spec_segs = spec_segs,
                    .spec_segs_inherited = spec_segs_inherited,
                    .qsa_history_bytes = qsa_history_bytes,
                    .qsa_history_rows = qsa_history_rows,
                    .inherited_qsa = inherited_qsa,
                    .qsa_segs = qsa_segs,
                    .qsa_segs_inherited = qsa_segs_inherited,
                    .rings = rings,
                    .last_used = 0,
                },
                .mtime = stat.mtime_ns,
            };
        }

        /// What a scanned file adds to the bill: its size the first time its inode is seen, 0 after (hard links), `missing` if gone.
        fn billSharedFile(fs: *const kv_disk_fs.Fs, path: []const u8, missing: u64, seen: *std.AutoHashMap(u64, void)) u64 {
            const st = fs.stat(path) orelse return missing;
            if (st.nlink <= 1) return st.size;
            const gop = seen.getOrPut(@intCast(st.inode)) catch return st.size;
            return if (gop.found_existing) 0 else st.size;
        }


        /// Non-blocking: does entry `id` still have files staged or in flight? An unarmed tier
        /// answers false (its writes were synchronous).
        pub fn entryWritesPending(self: *DiskTier, id: u64) bool {
            const w = self.writer orelse return false;
            const pre = std.fmt.allocPrint(self.allocator, "{s}/e{d}/", .{ self.root, id }) catch return true;
            defer self.allocator.free(pre);
            return w.pendingPrefix(pre);
        }

        pub fn isRestoringEntry(self: *const DiskTier, id: u64) bool {
            const r = self.restoring orelse return false;
            return r.id == id;
        }

        pub fn restoringPos(self: *const DiskTier, id: u64) ?u32 {
            const r = self.restoring orelse return null;
            return if (r.id == id) r.pos else null;
        }

        /// The grid a tier's restore points sit on: its row segments', else the one its load's prefills checkpoint on
        /// (`hold_stride`). 1 where the tier was told neither: every point is then a grid point, and none is dropped as off it.
        pub fn pointGrid(self: *const DiskTier) u32 {
            if (self.grown) |g| return g.span;
            return @max(self.hold_stride, 1);
        }

        /// The grid for `e`: uses `self.grown.span`, falling back to `e.grown_span` persisted in `meta.json` (so a tier
        /// reopened before `setDiskGrownSpec` still knows the entry's row-segment grid), else `self.hold_stride`.
        pub fn pointGridFor(self: *const DiskTier, e: *const IndexEntry) u32 {
            if (self.grown) |g| return g.span;
            if (e.grown_span > 0) return e.grown_span;
            return @max(self.hold_stride, 1);
        }

        /// Takes out of `positions` (ascending) the points off the grid a request that restored at `landed` has passed:
        /// below there an entry keeps its grid points and its highest point off the grid, the tip a later turn can still
        /// land on. A turn's prompt-end point so goes once the next turn restored at or past the reply's end, never before:
        /// until then it is the fallback of a reply that renders differently. Points past `landed` are the turn's own, and
        /// `keep_pos` (the point a live `PointJob` is reading) is never dropped.
        pub fn dropSuperseded(self: *const DiskTier, positions: *std.ArrayList(u32), landed: u32, keep_pos: ?u32) void {
            const grid = pointGrid(self);
            var tip: u32 = 0;
            for (positions.items) |p| {
                if (p <= landed and p % grid != 0) tip = @max(tip, p);
            }
            var i: usize = 0;
            while (i < positions.items.len) {
                const p = positions.items[i];
                if (p < tip and p % grid != 0 and (keep_pos == null or p != keep_pos.?)) _ = positions.orderedRemove(i) else i += 1;
            }
        }


        /// Largest persisted SSM checkpoint position ≤ `limit` for entry `idx`;
        /// null when none qualifies (hybrid KV without SSM state is unusable, so
        /// the caller must skip the entry entirely).
        pub fn highestSsmPosAtOrBelow(self: *const DiskTier, idx: usize, limit: u32) ?u32 {
            var best: ?u32 = null;
            for (self.entries.items[idx].ssm_positions) |p| {
                if (p > limit) break; // sorted ascending
                best = p;
            }
            return best;
        }


        pub fn deleteSsmFile(self: *DiskTier, id: u64, pos: u32) void {
            if (heldIndex(self, id, pos)) |i| return dropHeldAt(self, i);
            const path = std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, id, pos }) catch return;
            defer self.allocator.free(path);
            // A staged checkpoint may still be in the writer's queue; fence it before deleting, or
            // the write lands a file no index names.
            if (self.writer) |w| w.fence(path);
            self.fs.deleteFile(path);
        }


        pub fn heldIndex(self: *const DiskTier, id: u64, pos: u32) ?usize {
            for (self.held.items, 0..) |h, i| if (h.id == id and h.pos == pos) return i;
            return null;
        }


        pub fn dropHeldAt(self: *DiskTier, i: usize) void {
            const h = self.held.orderedRemove(i);
            self.held_bytes -|= h.bytes.len;
            self.allocator.free(h.bytes);
        }

        pub fn dropHeldOf(self: *DiskTier, id: u64) void {
            var i: usize = 0;
            while (i < self.held.items.len) {
                if (self.held.items[i].id == id) dropHeldAt(self, i) else i += 1;
            }
        }

        /// Takes `pos` out of entry `id`'s listed points (a held point that goes unwritten); its manifest on disk still
        /// names it, and the next scan drops it there, as it drops any point whose file is missing.
        pub fn unlistPoint(self: *DiskTier, id: u64, pos: u32) void {
            const e = for (self.entries.items) |*e| {
                if (e.id == id) break e;
            } else return;
            const at = std.mem.indexOfScalar(u32, e.ssm_positions, pos) orelse return;
            const sz = e.ssm_bytes[at];
            std.mem.copyForwards(u32, e.ssm_positions[at..], e.ssm_positions[at + 1 ..]);
            std.mem.copyForwards(u64, e.ssm_bytes[at..], e.ssm_bytes[at + 1 ..]);
            disk_format.shrinkOwned(u32, self.allocator, &e.ssm_positions, &e.ssm_positions_cap, e.ssm_positions.len - 1);
            disk_format.shrinkOwned(u64, self.allocator, &e.ssm_bytes, &e.ssm_bytes_cap, e.ssm_bytes.len - 1);
            e.bytes -|= sz;
            self.total_bytes -|= sz;
        }


        /// Before `idx` is evicted: hard-link its highest point inside the prefix a resident entry provably holds
        /// the same rows for into that entry, when it beats that entry's own. Heirs keep points only past where they
        /// diverged, so once the oldest record of a conversation went a request that changed an early image restored
        /// nothing. The point's bytes move to the heir's bill: the tier's total stays the bytes on disk.
        pub fn bequeathPoint(self: *DiskTier, idx: usize) void {
            const dead = &self.entries.items[idx];
            if (dead.poisoned or dead.rings.len > 0) return;
            var best: ?struct { heir: usize, pos: u32, bytes: u64 } = null;
            for (self.entries.items, 0..) |*e, i| {
                if (i == idx or e.poisoned or e.rings.len > 0 or e.has_tools != dead.has_tools or !std.meta.eql(e.quant, dead.quant)) continue;
                const media_cap = commitShares(e, .{ .key = dead.vision_key, .start = dead.media_start });
                const token_shared: u32 = @intCast(@min(commonPrefixLen(e.tokens, dead.tokens), e.kv_len, dead.kv_len));
                const shared: u32 = if (self.grown != null) token_shared else @min(token_shared, media_cap);
                const own: u32 = highestSsmPosAtOrBelow(self, i, shared) orelse 0;
                for (dead.ssm_positions, dead.ssm_bytes) |p, b| {
                    if (p > shared) break;
                    if (p <= own or (best != null and p <= best.?.pos)) continue;
                    // Skip held or unlanded points so they cannot shadow a lower landed point that CAN be bequeathed.
                    if (heldIndex(self, dead.id, p) != null) continue;
                    var pb: [std.fs.max_path_bytes]u8 = undefined;
                    const old_abs = std.fmt.bufPrint(&pb, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, dead.id, p }) catch continue;
                    if (self.writer) |w| if (w.isPending(old_abs)) continue;
                    if (self.fs.size(old_abs) != b) continue;
                    // Past `media_cap` on a split tier, only a grid point whose every segment is a hard link
                    // proves identical rows; an off-grid tail is unverified past `k * span`.
                    if (p > media_cap and (dead.grown_span == 0 or p % dead.grown_span != 0)) continue;
                    if (!sameRowsBelow(self, dead, e, p)) continue;
                    best = .{ .heir = i, .pos = p, .bytes = b };
                }
            }
            const pick = best orelse return;
            linkPointInto(self, dead.id, pick.heir, pick.pos, pick.bytes) catch |err| {
                log.warn("  [disk-cache] keeping e{d}'s point at {d} failed: {s}\n", .{ dead.id, pick.pos, @errorName(err) });
                return;
            };
            log.info("  [disk-cache] e{d} keeps e{d}'s restore point at {d} by hard link\n", .{ self.entries.items[pick.heir].id, dead.id, pick.pos });
        }

        /// Do `a` and `b` hold the same bytes for every row a restore at `p` reads: the same KV chunk files,
        /// the same row segments on a split tier, and on a QSA record the same history segments?
        pub fn sameRowsBelow(self: *DiskTier, a: *const IndexEntry, b: *const IndexEntry, p: u32) bool {
            if (!self.points_hold_state or a.chunk_bytes.len > 0 or b.chunk_bytes.len > 0) {
                if (self.chunk_tokens == 0) return false;
                const n_chunks: usize = @intCast((@as(u64, p) + self.chunk_tokens - 1) / self.chunk_tokens);
                if (a.chunk_bytes.len < n_chunks or b.chunk_bytes.len < n_chunks) return false;
                for (0..n_chunks) |i| {
                    var pa: [1024]u8 = undefined;
                    var pb: [1024]u8 = undefined;
                    const fa = std.fmt.bufPrint(&pa, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, a.id, i }) catch return false;
                    const fb = std.fmt.bufPrint(&pb, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, b.id, i }) catch return false;
                    const sa = self.fs.stat(fa) orelse return false;
                    const sb = self.fs.stat(fb) orelse return false;
                    if (sa.inode != sb.inode) return false;
                }
            } else if (self.grown == null) {
                return false;
            }
            if (self.grown != null) {
                if (a.grown_span == 0 or a.grown_span != b.grown_span) return false;
                const k = p / a.grown_span;
                if (a.grown.len < k or b.grown.len < k) return false;
                for (1..k + 1) |j| {
                    var pa: [1024]u8 = undefined;
                    var pb: [1024]u8 = undefined;
                    const fa = std.fmt.bufPrint(&pa, "{s}/e{d}/g{d:0>5}.safetensors", .{ self.root, a.id, j }) catch return false;
                    const fb = std.fmt.bufPrint(&pb, "{s}/e{d}/g{d:0>5}.safetensors", .{ self.root, b.id, j }) catch return false;
                    const sa = self.fs.stat(fa) orelse return false;
                    const sb = self.fs.stat(fb) orelse return false;
                    if (sa.inode != sb.inode) return false;
                }
            }
            if (a.qsa_history_rows == 0 and b.qsa_history_rows == 0) return true;
            if (b.qsa_history_rows < p or self.seg_span == 0 or p % self.seg_span != 0) return false;
            const k = p / self.seg_span;
            if (a.qsa_segs.len < k or b.qsa_segs.len < k) return false;
            for (a.qsa_segs[0..k], b.qsa_segs[0..k]) |x, y| if (x.hash != y.hash or x.bytes != y.bytes) return false;
            return true;
        }

        /// Hard-link entry `from`'s point at `pos` into entry `heir_idx` and list it there, billed to it.
        pub fn linkPointInto(self: *DiskTier, from: u64, heir_idx: usize, pos: u32, bytes: u64) !void {
            const heir = &self.entries.items[heir_idx];
            if (std.mem.indexOfScalar(u32, heir.ssm_positions, pos) != null) return error.PointAlreadyListed;
            var ab: [std.fs.max_path_bytes]u8 = undefined;
            var nb: [std.fs.max_path_bytes]u8 = undefined;
            const old_abs = try std.fmt.bufPrint(&ab, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, from, pos });
            const new_abs = try std.fmt.bufPrint(&nb, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, heir.id, pos });
            if (self.writer) |w| if (w.isPending(old_abs)) return error.PointNotLanded;
            if (self.fs.size(old_abs) != bytes) return error.PointNotLanded;
            try self.fs.hardLink(old_abs, new_abs);
            errdefer self.fs.deleteFile(new_abs);
            var at: usize = 0;
            while (at < heir.ssm_positions.len and heir.ssm_positions[at] < pos) at += 1;
            const positions = try self.allocator.alloc(u32, heir.ssm_positions.len + 1);
            errdefer self.allocator.free(positions);
            const sizes = try self.allocator.alloc(u64, heir.ssm_bytes.len + 1);
            errdefer self.allocator.free(sizes);
            @memcpy(positions[0..at], heir.ssm_positions[0..at]);
            positions[at] = pos;
            @memcpy(positions[at + 1 ..], heir.ssm_positions[at..]);
            @memcpy(sizes[0..at], heir.ssm_bytes[0..at]);
            sizes[at] = bytes;
            @memcpy(sizes[at + 1 ..], heir.ssm_bytes[at..]);
            var next = heir.*;
            next.ssm_positions = positions;
            next.ssm_positions_cap = 0;
            next.ssm_bytes = sizes;
            next.ssm_bytes_cap = 0;
            next.bytes += bytes;
            next.meta_dirty = false;
            try writeMeta(self, next);
            disk_format.freeOwned(u32, self.allocator, &heir.ssm_positions, &heir.ssm_positions_cap);
            disk_format.freeOwned(u64, self.allocator, &heir.ssm_bytes, &heir.ssm_bytes_cap);
            heir.* = next;
            self.total_bytes += bytes;
        }

    };
}
