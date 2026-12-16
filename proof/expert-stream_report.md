# Expert streaming, SSD prefetch and slab safety

**Snapshot** · `ref-sushi` origin/main `59d2d65db9caf1385e19b9e479ae4ffbe924f24d`, read-only. All source paths below are relative to `src/`. Short filenames for stream internals are relative to `src/expert_stream/`.

**Verification** · Lean 4.37.0, CPU only, standalone `import Std`. All three invocations exited 0 with zero Lean warnings or errors. Word-boundary and unrestricted substring scans for `sorry`, `axiom`, and `native_decide` each returned 1 (no matches, including comments). The sandbox denied the priority change with `nice: setpriority: Operation not permitted`. The request to run with that permission failed. Lean ran with two threads and the requested reduction in scheduling priority could not be enforced.

| Module | Public theorems | Main results |
|---|---:|---|
| [ExpertRingSlabs](expert-stream/ExpertRingSlabs.lean) | 30 | FIFO, remap bitmap, whole-slab protocol, cache inverses, victim eligibility, cleanup and ownership |
| [PrefetchGovernor](expert-stream/PrefetchGovernor.lean) | 26 | Atomic count, fill-plan payload, worker progress, join, staging and dispatch gates |
| [ExpertPlacement](expert-stream/ExpertPlacement.lean) | 24 | Row and group intervals, staging, tensor spans, saturating disk budget |
| **Total** | **80** | |

**Scope** · These are proofs of extracted Lean models. No Zig execution, device execution or compiler refinement proof was performed. Several requested universal guarantees have counterexamples. In particular, physical page lifetime, cache membership and a worker's private staging buffer have distinct ownership rules.

## Sources inspected

- `expert_stream.zig:127-158,240-242,285-321,359-383,419-423,1145-1151`, `expert_stream/{borrow.zig:166-249,bulk.zig:158-167,387-391,586-606,cache.zig:125-203,233-340,361-442,483-552,684-693,decode_overlap.zig:31-84,93-346}`.
- `expert_stream/{prefetch.zig:124-185,291-345,361-391,486-498,552-558,630-711,788-891,929-1285,prefetch_ctl.zig:147-180,283-286,326-345,prepare.zig:745-825,841-909,slabs.zig:25-26,58-142,190-202,261-333,350-382,690-723,spec.zig:122-144,376-409,store.zig:56-108,224-228,266-280,374-392,txn.zig:69-107,122-155,162-315}`. Also surveyed the metrics helper and the reference proof style in `proof/bento-pair1_report.md` and `proof/pair1/Pair1BitExtract.lean`.
- `expert_plan.zig:10-51`, `prefetch_plan.zig:4-81`, `ssd_io_governor.zig:15-95`, `disk_placement.zig:18-71`. Followed dependencies into `expert_io.zig:14-26,145-172,230-260,298-304,495-575,827-894,959-978,1042-1058,1100-1168`, `expert_quant.zig:18`, `expert_store.zig:131`, `exl3/pack.zig:19`, `dsv41/dsv41_stream.zig:849-884,958-985`, `expert_stream_test.zig:1552-1591`. Checked background acquisition call sites in `kv_offload/io_engine.zig:323` and `kv_offload/mod.zig:468,549`.

## Ownership and read ordering

**Three different storage structures.** The FIFO is 32 jobs, indexed by `(head+i)%32`. Enqueue with room cannot overwrite a live position, and advancing the head preserves the remaining order. The separate 32×32 u16 inline remap pool clears a free bit by CAS and restores it by OR. The bitmap lemmas assume a selected free mask. Decode overlap uses a cache bank and a grouped union bank, with 2–256 picks, at least one hit and miss, and a per-group capacity check (`decode_overlap.zig:111-160`). There is no alternating two-position job ring.

**Eviction.** Empty owner and missing reverse entries represent u16 sentinel 65535 and i32 −1. Installing a fresh expert or evicting preserves inverse mappings and installation clears readiness. Occupied prefetch victims must be ready and unpinned. The write path additionally requires a non-borrowed active layer and successful whole-slab acquisition. Only free or reclaimable slabs can begin filling. Borrowing waits, drains readers, synchronizes, saves ready IDs and drops the cache pool (`borrow.zig:167-198,235-249`). During private staging the worker has no cache write ownership. These statements assume stable layer metadata and exclusive backing ranges, including for caller-provided aliases.

Demand LRU uses `skip_unready=false` and has an unrestricted fallback (`cache.zig:255-257`). Also, a requested but unready mapping is explicitly evicted at `cache.zig:397,527`. `demand_has_victim` proves an unpinned slot exists before each capped admission in a full table if the pins count exactly hits plus prior admissions. The model assumes that correspondence and caller serialization. The victim helper alone cannot guarantee DMA exclusion.

**Abort and commit.** On a failed begin the begun prefix is swept. On a failed lease append, earlier leases are released and retired, the failed operand is ready, and later begun operands are filling. The second sweep leaves all reclaimable, including previously retired operands. This covers the failure shape in `expert_stream_test.zig:1552-1585`. Two sets of nine fit 18 held entries. The token model assumes unique addresses, correct epochs and IDs, one live reader per operand, sufficient capacity, and no counter overflow. Commit transfers ownership to the prepared result. Cleanup after close cannot transfer or release again. Caller release or draining deferred readers remains necessary.

The logical partition counts empty, pinned (pending or pinned hit), and cached slots. Pre-I/O rollback restores an equal-length snapshot. Post-I/O rollback invalidates unready entries and retains completed ones (`txn.zig:291-314`). Successful completion releases route pins and promotes completed admissions. This proves fixed logical capacity and accounted tokens under the stated assumptions. It does not prove arbitrary heap reclamation, staged caller compliance, or eventual draining.

**Dispatch.** Successful uncancelled submission pushes to the worker end. Cancellation with unfinished work fails join. `ready_implies_joined_worker` connects that contract to direct prefetch publication after generation and layer checks, copying and retirement. A held layer parks instead. For the first decode pass, every miss uses the first ready hit as a placeholder. The second pass follows wait, successful fill, union lease, cache copy and cache lease. The actual caller submits hits before finishing and then redoes misses or uses the updated cache (`dsv41/dsv41_stream.zig:855-880`). Spec confirmation requires a matching ready mapping. Staged callbacks require scales and either no group spans or a completed group read. A whole bank can still be filling at a valid group callback.

The proofs use stable hit lookups, faithful success flags, complete component coverage, correct slot-to-source correspondence, and the host join contract. They do not establish device fencing, generation freshness across a full u32 wrap, or every possible external caller's ordering.

## Queue and placement bounds

- Successful background CAS raises u32 depth by one without wrap and reaches **at most** the supplied limit. With a fixed cap and balanced releases this preserves the cap. P0 and expert-active counters have no analogous admission cap. The 256 KiB constant is for writes. The expert worker path uses its own queue and coalescing rules.
- For each worker, completed ≤ taken ≤ pushed, taken − completed ≤ 1, and pushed − taken ≤ queue capacity. Consequently outstanding payload is at most `(capacity+1) × effectiveBound`. Prefetch uses at most four workers and default queue capacity one, hence at most eight outstanding jobs and eight times the plan bound in payload. With a 16 MiB bound this gives 128 MiB as a conservative upper bound. This excludes page padding, other pools and retained buffers. Four parked buffers and the 32 prediction entries are separate from worker depth. Candidate arrays hold at most 16×12 entries.
- For positive runtime page size and representable intermediates, rounding covers the payload with less than one page of slack. Valid shaped rows stay inside the allocation. Trellis groups use padded starts and `(hidden/16) × (inter/16) × rate × 2` bytes per row. Even alignment preserves exact conversion through 16-bit words. Adjacent groups cannot overlap. Scale rows use the unpadded global row base. These proofs assume valid row counts, geometry, power-of-two nonzero alignments where required, and backing size. Staging checks every exclusive end against u32 max.
- `disk_placement.zig:63-71` selects capacity. Automatic budgets respect 20 GiB and saturated free-plus-held room after a 4 GiB reserve, with 2 GiB formula slack. An explicit nonzero request bypasses those limits. Actual BF16 offsets come from `expert_plan.zig:21-28`. Successful ordered experts within one tensor have disjoint half-open spans. Alignment follows when both base and stride are multiples of the requested unit. Distinct tensor or file layouts require independent catalog validation.

## Concrete hazards and counterexamples

| Source | Example and consequence |
|---|---|
| `prepare.zig:745-776,888-909`, `expert_stream.zig:1149-1151` | **Unchecked staged finalization.** For one group with a cold admission, call stageEnd with done=0, ended=false, skipping scales and group reads. If publication and leases succeed, done becomes 2 and the unwritten admission is marked ready. This is an API misuse hazard. The normal staged loop at `prepare.zig:841-850` orders the calls. Track completed required stages before publication. |
| `expert_io.zig:20-22,972-978`, `slabs.zig:81-95` | **Intermediate overflow.** Count 30,720, dimensions 13,421,773 × 22,369,621 and 2-byte elements yield 2⁶⁴ − 4096 bytes. Both checked products fit. At page size 4096, adding the page before subtracting one overflows u64 even though the result is already aligned. This is a synthetic helper input, with no claim that a served model reaches it. Use checked rounding. |
| `expert_plan.zig:21-28`, `store.zig:374-390` | **Missing end check and no universal alignment.** Base 2⁶⁴ − 1, two bytes, one expert, index zero returns a start whose exclusive end exceeds u64. Catalog checks may reject the input earlier. The actual 223-byte test header gives data offset 231 and gate stride 8, so the first span is neither 512-byte nor 4096-byte aligned. |
| `cache.zig:307-318,334-339,498-528`, `prefetch.zig:1142,1245` | **No residency promise.** A one-slot cache holding 0 can prefetch 1 then 2 in successive unpinned jobs before consumption. The second job replaces 1. Prefetch age is 1. Explicitly pinning 1 prevents this replacement. This costs a future miss, without making the displaced mapping a ready hit. |
| `ssd_io_governor.zig:47-52,67-69`, `expert_io.zig:230-235,513-517` | **Soft limits.** Depth 1 with cap 2 can become 2. A P0 arrival after the zero sample need not prevent that CAS. A 1 MiB span with KV active and a 16 MiB request raises the effective 512 KiB window to 1 MiB. One taken job and one waiting job give depth 2 at queue capacity 1. |
| `prefetch_plan.zig:73-79`, `prefetch.zig:1010-1029,1056-1086` | **Credit charged for skipped work.** Start with 32 MiB credit and slice, zero reserved, two 16 MiB experts with page-multiple components and 16 MiB bounce cap. Both debits occur before the 24 MiB staging cutoff drops the second expert. The worker has no refund on this path. A first expert of 25 MiB is admitted alone. The model covers integral balances with full coverage, excluding general f64 tolerance and rounding. |
| `slabs.zig:119-135`, `borrow.zig:240-246` | **Intentional retention.** If the import release flag stays zero through 32 retries, even a one-page owned slab stays mapped and release returns false. The caller excludes those bytes from the freed count. This prevents an unconditional physical zero-leak claim. |

## Certified optimization opportunities

1. `ring_mask` proves u64 remainder by 32 equals masking with 31 at `prefetch.zig:946,996`. The compiler may already apply this reduction.
2. `effective_fused` reduces the post-scan bound to `min(requested, max(window, largest))`. Preserve the early return at `expert_io.zig:232` to avoid scanning when unclamped.
3. `stage_guard_fused` proves the two separate u32 operand tests redundant **only with an overflow-safe sum**. Use a wider sum or checked addition at `prefetch.zig:1071`. Removing the short-circuit checks with an unchecked usize sum is unsafe.

These are equivalences, with no benchmark or speedup claim. No reference code was changed.
