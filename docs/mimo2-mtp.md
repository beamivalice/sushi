# MiMo-V2.6-Flash: the three MTP heads

> [!WARNING]
> **Unsupported from 1.5.1 / legacy MLX only (`cutoff in 2.0`):** `mimo_v2` has `guest = false` (`src/arch/registry.zig`), `packs.published = false`, no ongoing tests or tuning, and runs on **legacy MLX** only (`src/mimo2/arch.zig` has no `cooler` hook; slated for cutoff in Sushi 2.0).

Split out of [engine-mtp](engine-mtp.md); shared MTP controller rules stay there.

<a id="mimo"></a>
## MiMo's three heads

- **Generic vs arch-specific:** the shared controller (`MtpHeadRef`) runs round phases, verify invariants, draft rerank, acceptance, EV planner, round-cost table, and depth caps; MiMo plugs in via `src/mimo2/mimo2_drafter.zig` and `src/mimo2/mimo_mtp.zig`.
- **Semantics (SGLang multi-layer EAGLE):** head `k` computes `eh_proj(cat[enorm(embed(x_{p+k+1})), hnorm(h_p)])` at RoPE position `p`, where `h_p` is the trunk's final-normed hidden (`capture_hidden_all`), predicting `x_{p+k+2}`. Every head reads the target hidden (not the prior head's output), so a round drafts `d1..d3` from the last committed position `q` and truncates uncommitted rows (`mimo_mtp.State.truncate`) next round.
- **Head layer & caches:** each head is a 128-window sliding layer with sinks (rank-local FP8 QKV `tp = 4`, BF16 `o_proj`, FP8 SwiGLU `16384`, own `final_layernorm`, shared trunk `embed_tokens` and `lm_head`). Per-request `RowCache` holds only the 128-row window; target hiddens use a 256-row ring (`State.record`, evaluated immediately to avoid pinning prefill chunks).
- **Bound projections & warmup:** `Head.bindLinear` binds FP8 codes/scales + `RowSplit` and pre-transposed dense views once at load (`mlx_matmul` preserved for exactness). Load warms every verify width and head (`warmupMimoVerify`, `Head.warmup`).
- **Prefix-cache neutrality:** MTP head state is not persisted across prefix-cache restores (rebuilt from the forwarded tail's last window with no measurable decode loss: `56.5 vs 56.1 tok/s` warm vs cold).
- **Verification (`verify_rows`, up to `MIMO_VERIFY_ROWS_MAX = 8`):**
  - MTP heads draft up to `3`; prompt-lookup chains inside MTP rounds verify up to `7` drafts (`8` rows). Every verify row keeps exact decode arithmetic (`mimoSlidingRowsAttn` for sliding layers; `sushi_qkv_mpp_rows` on M5 `>= 4096` keys for global layers in pairs/final triple when split partitions match, saving 5–7% at 128K; row-by-row otherwise). Greedy MTP is byte-identical to serial (18/18 pairs at 256 tokens).
  - Verify hidden captures stay lazy (`settle = !ctx.arch_ctx.mimo2.verify_rows`), eliminating host stalls between trunk and `lm_head`.
  - Partial accept truncates the cache (`mtp_rollback_by_truncate = true`).
- **Coarse 2-bit readout & EV planner:**
  - Draft step takes ~0.95 ms head forward + 2-bit coarse readout (`mimo_mtp.rerankBits`, `SUSHI_MTP_DRAFT_HEAD_BITS` override; 3-draft chain `4.22 -> 3.80 ms` vs 3-bit, same accepts).
  - EV surface `MTP_EV_MIMO_EXL3_COSTS` (`draft = 0.04`, `per_pos = 0.44` flat to depth 3, `sync = 0.02`) reflects MiMo's per-row routed-expert cost (~30% slot overlap across real-text verify rows, exploited by grouped pair GEMVs).
  - Crowded concurrency (`>= mtpCrowdThresholdFor`, 3–4 slots) drops `.mtp_group` slots to plain batched decode (`mimo2_sched.tickClass`).
- **Prefill handover:** `token_sink.publishHandover` streams non-EOS `t1` before round 1 (`Slot.takeHandoverEcho` suppresses duplicate). When thinking is on, `t1` is `<think>`, so visible TTFT still waits for round 1.
- **Oracle:** `tests/mimo2/dump_mimo_v2_mtp_fixtures.py` pins HF reference parity across history, rounds, wrong drafts, and rollbacks.
