# Brief: continue the static bill (archived)

> [!NOTE]
> **Status: Superseded / Historical Handoff.** This Stage 0–1 agent brief is complete and retained only as a short pointer.

## What shipped

- **Static-bill ledger & unified D97 arenas** across all four planned Cooler architectures: `hy4flash` (Stages 1–5), `dsv41` Cooler (Stage 6), `qwen4` STQ/BF16 Cooler (Stage 7), and `step5`.
- **Billing DAG & offline CLI (Stage 8)**: `src/billing/` 8-rank acyclic DAG (locked by `scripts/lint/bills_leaf_import.zig`), `LOAD_SAFETY_NET_BYTES` removed, offline `sushi memory-bill <pack>` (`src/memory_bill.zig`, `src/arch/memory_bill.zig`), and S6 per-GPU `machine.billMarginBytes()` (128 MiB on `applegpu_g17s`/`applegpu_g17d` > 32 GiB; 256 MiB default elsewhere).
- **D97 Everywhere**: the original exact-trace packer (`plan_frame.zig`, `plan_shape.zig`, `plan_pack.zig`, `plan_binder.zig`, `plan_book.zig`, `plan_soundness_test.zig`) and `hy4_bill.zig` were deleted and replaced by `src/tensor/plan/` (`plan_region.zig`, `plan_trace.zig`, `plan_api.zig`, `probe_driver.zig`, `arena_host.zig`, `dispatch.zig`, `cliffs.zig`, `envelope_hash.zig`, `fixed_ring.zig`, `sample_arena.zig`, `sample_binding.zig`, `encode_media.zig`) with `<key_hex32>.plan.bin` cached envelopes.

## What remains

- `mistral5` runs Cooler-only (`opt_out = null`) but is not yet wired to `billing_traits.ledger_terms` / D97 `ArenaHost` (currently billed via `src/mistral5/mistral5_bill.zig` on the Cooler pool).
- Legacy MLX paths (`glm5`, `mimo2`, and MLX opt-outs/gaps on `dsv41`/`qwen4`) remain isolated in `src/billing/legacy_mlx.zig`.
- S6 per-GPU margin calibration beyond `applegpu_g17s`/`applegpu_g17d` (> 32 GiB) retains the conservative 256 MiB default.

## Current docs

- Architecture & D97 arena design: [bill_redesign.md](bill_redesign.md)
- Runtime memory, preflight, admission & ledger: [engine-memory-admission.md](engine-memory-admission.md#the-ledger-a-load-on-the-static-bill)
