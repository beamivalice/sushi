# DeepSeek-V4.1 serving memory plan (superseded)

> [!NOTE]
> **Status: Completed and superseded.** Pieces 1–6 from this original pre-Cooler proposal shipped and have since been superseded on default **Sushi Cooler** by closed-form `static_bill` (`dsv41_bill.ledgerTerms`), D97 `ArenaHost` static arenas with `.within_wide` tail-aliasing (`dsv41_plan.zig`, `dsv41-halves-v4`), and composable `--memory-budget-gb` + `--weight-budget-gb` budgeting (`src/billing/budget.zig`).
>
> **Current reference:** [dsv41-memory](dsv41-memory.md) and [dsv41-arch](dsv41-arch.md).

Index: [AGENTS.md](../AGENTS.md#docs-index).

## Original proposal outcome

The proposal analyzed phase-aware memory allocation for `deepseek_v41` STQ packs under CED prefill against three goals: keeping a 1M-token KV reserve always admissible, speeding prefill without starving decode, and evaluating encoder/decoder expert residency policies on real top-6 routing traces.

| # | Piece | Outcome | Current state |
|---|---|---|---|
| 1 | Per-row transient refit after per-span scopes | Done | Superseded on Cooler by D97 `ArenaHost` static arenas; kept for legacy `--ds41-mlx-engine` |
| 2 | Fused gather-attention for wide spans | Done | Shipped as `dsv41_attn_fused[_fp4]` and superseded on M5 by NAX `dsv41_attn_nax[_fp4]` |
| 3 | Decode-optimal per-layer expert slot split (`O`) | Done | Shipped via pack `expert_cache_profile.json` ([pack-format](pack-format.md#expert-cache-profile)) |
| 4 | Streamed index top-k (32K key tiles), packed decode scores, 1/16 row growth | Done | Shipped (`indexStream`, `indexScoresPacked[_Nax]`, `row_store.zig`); cut 1M transient peak so 1M context fits |
| 5 | Restore points streamed directly to SSD | Done | Shipped (`dsv41_prefix.zig`, 8,192-token segments + live rollback) |
| 6 | Prefill working set borrowed from decoder pools | Done | Shipped on legacy MLX (`dsv41_borrow.zig`); replaced on Cooler by `.within_wide` arena tail-aliasing (`dsv41_plan.zig`) |
| — | Policy B: pin encoder experts (layers 0–19) resident | Dropped | Decode runs all 40 layers; pinning encoder hurts decode whenever generated tokens exceed ~1/5 of new prompt tokens, and live 32K prefill is GPU-thermal bound |
| — | Policy C: swap encoder/decoder halves per phase | Dropped | Moves ~29.5 GB/flip (~3.3 s at 9 GB/s) and increases steady-state misses on hard encoder layers (0, 1, 19); loses at every decode length |

See [dsv41-memory](dsv41-memory.md) for current resident ledgers, Engram RAM sizing, vision requantization, `RamTier` auto-budgets, SSD KV offload, and legacy MLX caps.
