# GLM-5.3: prefix cache, restore and spec state

GLM-5.3 prefix cache, restore, and spec state (`glm5_next`, `guest = false`, **legacy MLX** backend slated for cutoff/migration in Sushi 2.0), split out of [engine-prefix-cache](engine-prefix-cache.md).

<a id="glm"></a>
## GLM-5.3 (`glm5_next`)

GLM's state lives in its slot's `glm5_forward.Request` (`src/glm5/glm5_prefix.zig`): 34 FP32 KDA states, 11 MLA latents, and a pooled index ([glm5-arch](glm5-arch.md)).

### Restore Points & Grid
- **Pool boundary invariant:** every restore point is a multiple of `4` (empty IndexPool tail) storing:
  - KDA conv + recurrence across all 34 linear layers (`SSMCheckpoint` = `147,619,840 B`), copied bit-for-bit via `bitsOwnedCopy` (integer zero view — float zero flushes `-0.0` to `+0.0`);
  - MLA latent rows `[0, P)` and pooled rows `[0, P/4)` from one shared `MlaRows` per entry.
- **8192-token grid + prompt end:** chunks end on `2048`-token boundaries (`glm_checkpoint_stride`), capturing checkpoints at `8192` multiples (`glm_capture_stride`) and prompt end (backoff `30..33` for pool alignment, `glm5_generate.glmSnapshotBackoff`). One shared schedule (`glmCaptureSchedule`, `glmChunkEnd`) drives capture and billing.
- **Thought points:** thinking requests with tools capture one mid-decode point at the pool boundary `<= </think>` (assistant window stays at prefill).
- **Caps:** RAM holds up to `glm5_prefix.checkpoint_cap = 8` (bounded by `--ssm-checkpoint-max`); SSD holds up to `160` per entry (`kv_disk_cache.SSM_DISK_MAX_PER_ENTRY`, covering 1M tokens).
- **Exactness & TTFT:** grid restores are **bit-identical** to cold runs at the same chunk width (verified at 4K/28K/55K; `tests/glm5/test_glm_prefix_reuse.sh`). Off-grid prompt-end restores differ only in the partial chunk (`|Δ logprob| = 0.02–0.25` nats) and cut 8.6K/32K/60K TTFT from `11.1 / 42.4 / 79.6 s` to `0.57 / 0.41 / 0.43 s` (SSD-only restart restores 41.7K tokens in `115 ms`).

### RAM Tier & Spec Window
- Opt-in; unnamed default is `1 GiB` (`glm5_bill.PREFIX_CACHE_MEM_DEFAULT`). Admission evicts RAM entries LRU-first (sparing the restore donor) and never reserves RAM cache against advertised context.
- Commit copies `MlaRows` through the newest kept checkpoint (`HotPrefixCache.glmCommitLen`, billed `6,688 B/row` kv8 / `11,968 B/row` BF16) to avoid pinning the request's full-context reservation; restores share rows until the first append donates/copies onto MLX's page grid.
- Beside an SSD tier, hot RAM keeps only the newest `2` checkpoints (`CHECKPOINT_HOT_KEPT`); older restores read SSD.
- Assistant window rides the entry as prefill left it (`Generator.native_dflash.prefill_window`).

### SSD Tier & SSD-Only Write-Through
- Rows write as dense pseudo-cache chunks (`glm5_prefix.diskEntries`, kv8 keyed `{off, 8, 64}`), KDA checkpoints as `s{pos}` files, and the assistant window in `spec.safetensors` (stamped `d.pos`/`m.pos` = `base:step`).
- **SSD-only write-through:** when RAM retention is off (`--prefix-cache-mem off --prefix-cache-disk ...`), `glm5_prefix.writeThroughGlm` flushes chunks and checkpoints during prefill; `DiskTier.settleCheckpoints` frees settled KDA states so the request holds at most `2` states in RAM (`glm5_prefix.checkpoint_ram_held`) instead of `9`. Failed writes poison and rewrite cleanly; cancelled prefills salvage and commit.
- **Cancel ordering:** `cullDecodingWith` -> `prefix_ops.finalizeSlotOnce` commits prefix before `releaseNativeState` resets the slot (`postPrefillTerminalWith` enforces the same order on prefill cancel). `commitImpl` owns transferred checkpoints on all error paths.

### Bills
- Inference-thread admission bills checkpoints (`9` in RAM mode, `2` under SSD-only write-through) plus commit peak (`glmCommitStateBytes`). If tight, `slot_admission.fewerCheckpointsToAdmit` sheds checkpoints down to prompt-end and then none rather than refusing; prefill chunk width always takes priority over checkpoint count.
