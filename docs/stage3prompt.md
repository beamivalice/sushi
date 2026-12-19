# Brief: stage 3 of the static bill (archived)

> [!NOTE]
> **Status: Superseded / Historical Handoff.** This Stage 3 agent brief (Hy4-Flash narrow phases on the arena) is complete and retained only as a short pointer.

## What shipped

- **Per-model narrow arenas + shared wide arena**: `src/tensor/plan/arena_host.zig` (`ArenaHost`) manages each planned Cooler load's dedicated `NarrowArena` alongside the process-shared wide arena (with optional tail-aliasing for streamed `dsv41` STQ/CED slabs) and `Fit.takePreferCold` in `src/tensor/plan/plan_region.zig`.
- **All four static-bill Cooler architectures** (`hy4flash`, `dsv41`, `qwen4`, `step5`) run narrow and wide executions on D97 first-fit arenas under `src/billing/static_bill.zig` and cache measured envelopes as `<key_hex32>.plan.bin` beside `manifest.bin`.
- **Stage 8 complete**: flat load safety net removed, offline `sushi memory-bill <pack>` shipped (`src/memory_bill.zig`), and S6 per-GPU `machine.billMarginBytes()` active (`128 MiB` on `applegpu_g17s`/`applegpu_g17d` > 32 GiB, `256 MiB` default elsewhere).

## What remains

- Wiring `mistral5` onto `billing_traits.ledger_terms` + D97 `ArenaHost` (currently Cooler-only off-ledger via `src/mistral5/mistral5_bill.zig`).
- Measuring S6 per-GPU margins for non-`g17s`/`g17d` GPUs (currently using the conservative 256 MiB default).

## Current docs

- Architecture & D97 arena design: [bill_redesign.md](bill_redesign.md)
- Runtime memory, preflight, admission & ledger: [engine-memory-admission.md](engine-memory-admission.md#the-ledger-a-load-on-the-static-bill)
