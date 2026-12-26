# Architectures: the seam, adding one, dropping one

An architecture is a folder, `src/<arch>/`, plus one `// arch:<name>` line in `src/arch/registry.zig`. The engine reaches it only through compile-time tagged unions and trait contracts built from that registry, so adding an architecture is a folder and a line, and dropping one deletes both.

All **4** registered architectures (`dsv41`, `qwen4`, `mistral5`, `hy4flash`) are in `DROPPABLE` in `tests/test_arch_drop.sh`, which deletes each folder in an isolated worktree, compiles the engine and every test binary, and runs the host tier. The type system enforces the seam: any stray import of an arch folder fails compilation.

## Registered Architectures (`src/arch/registry.zig`)

| Arch | `model_types` | `guest` | `gate_rank` | Engine side | `metallib.zig` | Static ledger (`ledger_terms`) |
|---|---|---|---:|---|---|---|
| `qwen4` | `qwen4_exp`, `qwen4_moe` | `true` | 0 | Cooler-only | yes (`loop_catalog`) | yes |
| `dsv41` | `deepseek_v41` | `true` | 1 | Cooler-only | yes (`loop_catalog`) | yes |
| `mistral5` | `mistral5`, `mistral_large5` | `true` | 2 | Cooler-only | yes (`config`) | no (per-hook `billing_traits`) |
| `hy4flash` | `hy_v4_flash` | `true` | 3 | Cooler-only | yes (`ubench`, `config`) | yes (`hy4_ledger.zig`) |

- `guest` controls whether the engine dylib's `probe` accepts the arch's model types (`registry.guest_model_types` in `gate_rank` order; `src/engine_dylib.zig`).
- `registry.zig` holds no tests (`src/arch/registry_test.zig` holds them) and exposes `mod` and `chat` as separate decls so the MLX-free host tier imports `Chat` without pulling `arch.zig` or MLX.
- `-Darchs=<a,b,...>` (default: all registered) builds `Tag`, `Spec`, and `Arch` from the selected subset; unknown names fail the build, and omitted archs are never analyzed.

## Trait Contracts & Dispatch Modules (`src/arch/`)

Every architecture's `src/<arch>/arch.zig` initializes compile-time checked trait structs via `traits.make(Contract, .{ ... })` in `src/arch/traits.zig` — mistyped hook names, wrong arities, or mismatched types fail compilation instead of silently falling back to `null`:

- **`BillingTraits`** (`Mod(t).billing_traits`, MLX-free): billing, admission, static ledger (`ledger_terms`, `ledger_wide_chunk_max`), pipeline scope (`cooler_pipeline_scope`), load warmup, and request/session/transient/checkpoint terms. Read via `traits.billingFor(config)`.
- **`KernelTraits`** (`Mod(t).kernel_traits`, MLX-free): kernel sizing and diagnostic hooks (`batched_gather_on`, `batched_gather_floor`, `score_fused_for`, `moe_standin`, `shared_fold_engaged`, `diag_armed`, `warm_env_caches`). Read via `traits.kernelsFor(config)`.
- **`RuntimeTraits`** (`Mod(t).runtime_traits`): required model lifecycle/forward ops (`init`, `deinit`, `reset_cache`, `warmup`, `forward`, `lm_head_for_draft`, `owns_module_decode_state`) plus optional host/TP/Cooler plan & sample hooks (`plan_record`, `plan_arena`, `plan_build`, `warm_dry_pipelines`, `warm_logits_dtypes`, `sample_*`, `glue_*`, `forward_ids`, `forward_macro_prefill_ids`), serve/load/ubench hooks, MoE routing hooks, adaptive-serving hooks, and live hot-reconfig hooks (`reconfig_seats`, `reconfig_loop_params`).
- **`PrefixTraits(StateT, RowsT, CacheStateT)`** (`Mod(t).prefix_traits`): RAM backing (`.snapshots` or `.seats`), restore-point/checkpoint capture, disk layout key, state digest, live rollback, disk restore, and slot-request prefill stride hooks.
- **`SpecTraits(HeadT, CacheT)`** (`Mod(t).spec_traits`): Rank-1 head/cache/cost-surface/DFlash2/drafter-round hooks, kept independent of `generate.zig` so `src/arch/drafter.zig` stays cycle-free.
- **`SpecRoundTraits`** (`Mod(t).spec_round_traits`): Rank-6 `Generator`-level round dispatch hooks (`next_drafter_round`, `drafter_resume_after_forced`, `next_dflash`, `log_native_round_stats`), dispatched by `src/arch/spec_dispatch.zig` (zero `anytype`).

Dispatch is `inline else` over `registry.Tag` / `Arch` (no vtables, no function pointers across layer loops), organized by concern in `src/arch/`:

| Module | Responsibility |
|---|---|
| `registry.zig` | Single arch list (`// arch:<name>`), `Tag`, `Spec`, `Arch`, `Mod`, `Chat`, `Metallib`, `RegisteredDecl`, `loop_catalog` |
| `traits.zig` | Compile-time checked trait contracts and `traits.make` |
| `config.zig` | `ModelConfig.arch` tag, `Facts` capability flags, `OwnConfig`, `Cooler` / `CoolerOptOut`, `packs` (`aliases`, `dflash_targets_*`), `ExpertSource`, `parseConfig`/`adopt*` |
| `handle.zig` | `Handle` (`Arch`), `State` / `Ctx` / `SlotRequest` per-arch structs, `LoadScope`, `engineHoldEnd`, `turnFor`, `restCap` (`0` for Cooler), `sampleJoinedRows`, unified `RuntimeTraits` dispatch, compile-time seam guard |
| `host.zig` | `ModelHost` typed host shell for arch-owned Cooler models (`initHost`, `deinitHost`, `resetHost`, `warmupHost`, `KvOffloadHandle`) with zero legacy `Trunk` allocations |
| `cooler_kit.zig` | Shared mechanical mixins (`CoolerArchKit`: `CatalogLoader`/`CatalogWeights`, `UbenchMarks`, `SampleAndForwardHost`, `PlanHost`, `PlanExec`, `CoolerDrafter`, `CoolerSched`) |
| `cooler_pipelines.zig` | Pipeline manifest, `MTLBinaryArchive` (`archives/`), warm markers, and `PlanEnvelope` persistence |
| `chat.zig` | Host-tier chat face (`<arch>_chat.zig`: `model_types`, `effort`, `pin`, `pretokenizer`, `lateSystemTemplate`, `fixtures`) |
| `flags.zig` | Per-arch CLI options, `--help` fragments (assembled in `src/help.zig` to match `src/fixtures/help.txt`), `--think` words, subcommands, load refusals |
| `sched.zig` | Scheduler view (`<arch>_sched.zig`), unified row-width & streamed-cap policy (`hwJoinedRowsMax`, `streamedRowsCap`, `joinedCoolerRows`, `rowCapOverride`), `sampleJoinedRows` |
| `prefix.zig` & `prefix_controller.zig` | Prefix-cache dispatch (`PrefixTraits`) and shared restore-point/seat controller ([engine-prefix-cache](engine-prefix-cache.md#arch-seam)) |
| `drafter.zig` & `spec_dispatch.zig` | Trunk-level `SpecTraits` and Generator-level `SpecRoundTraits` ([engine-mtp](engine-mtp.md#the-drafter-seam)) |
| `media.zig` | Vision tower, image processor, prompt rows, M-RoPE (`media.claims`) |
| `memory_bill.zig` & `kv_offload.zig` | Host-tier hooks for offline dry-load memory billing (`src/memory_bill.zig`) and SSD KV-offload (`src/kv_offload/`) |
| `offline.zig` | Offline tool overrides (`sushi kld`, imatrix, hidden-state capture) |
| `catalog_loader.zig`, `contract_util.zig`, `held_fixture.zig`, `slice_check.zig` | Shared catalog loader, Cooler contract/fixture helpers, and `arch-slice` checker |

## Core Seam Invariants

- **Shared code names capabilities, never architectures.** Capability predicates live in `src/arch/config.zig` `Facts` (read via `arch_config.fact(config, "<name>")`); arch-private config lives in `OwnConfig` (empty struct when dropped).
- **Cooler-only pack preflight.** Every supported architecture runs exclusively on Sushi Cooler; `src/cooler_side.zig` (`formatGap`) delegates to an arch's optional `coolerGap` hook to reject unsupported checkpoint formats before loading weights.
- **Per-arch state rides two registry-built fields.** `Trunk.arch_state` (`handle.State`) and `ForwardCtx.arch_ctx` (`handle.Ctx`) hold each enabled arch's `State` and `Ctx` (or `void`); a slot's request beside KV is `handle.SlotRequest`.
- **Compile-time seam guard (`src/arch/handle.zig`).** Fails the build if any field of `Trunk`, `ForwardCtx`, or `Slot` contains a registered arch stem or whole `_`-separated word from `registry.registered_seam_terms` (currently `qsa`, `gdn`, `ple`, `compiled_hc` on `qwen4`). The allowlist is empty.
- **Engine handle, not raw trunk.** `LoadedModel.handle` is `arch/handle.zig`'s `Handle` (`registry.Arch`); `life.init` stamps `Trunk.arch` once and `registry.handleOf` reads that tag. Modern Cooler archs use `ModelHost` (`src/arch/host.zig`) so legacy `Trunk` weight/table fields remain empty.
- **Grouped speculation is shared, not duplicated.** Drafter-round archs (`dsv41` DSpark, `mistral5`, `hy4flash` DFly2.1) share `src/drafter_rows.zig`, `src/group_spec_policy.zig`, and `src/group_sched.zig` (`Runtime(Traits)`).
- **Offline tools and microbenches via `build_roots.zon`.** `build/deps_check.zig` discovers `src/<arch>/build_roots.zon` at configure time (`.tools` built via `src/tool_root.zig` with `-D<option>=true`; `.benches` checked for the no-`test`-block rule and listed via `arch.zig` `ubench`).
- **Fixtures live in `<arch>_chat.zig`'s `fixtures` (host-tier).** Shared tests read them via `arch_config.fixtureConfig(name)` / `arch_chat.Fixtures(name)` and skip when an arch is excluded.

<a id="adding-an-architecture"></a>
## Adding an Architecture

Before coding kernels or dispatch policy, walk [engine-arch-perf-checklist](engine-arch-perf-checklist.md) (NAX and non-NAX).

1. Create `src/<arch>/` with `arch.zig` (all 6 trait structs via `traits.make`, `Config`, `Model`, `packs`, `flags`, optional `cooler`/`cooler_contract`/`ubench`/`tools`), `<arch>_chat.zig` (host-tier face + `fixtures`), `<arch>_bill.zig`, `<arch>_sched.zig`, forward/state/media/prefix modules, and (for Cooler archs) `metallib.zig`.
2. Add one `// arch:<arch>` line in `src/arch/registry.zig` (with `pub const metallib = ...` for Cooler archs; `registry_test.zig` checks required decls).
3. List folder tests in `src/<arch>/arch_tests.zig` (`pub const tests = .{ ... }` for the arch's GPU domain root `src/tests_<arch>.zig`, and optional `pub const host_tests = .{ ... }` for host-only tests, one `@import("<file>.zig"),` per line). Add `// arch:<arch>` lines in `src/tests_host_bills*.zig`, `src/tests_cooler.zig`, and `src/tests_prefix_cache.zig` as applicable.
4. Register the arch in the single build manifest `build/units.zig` (`ArchSpec` / `UnitSpec`, driving `build.zig`, `build/metallib.zig`, `build/engine_digest.zig`, and `build/test_plan.zig` under comptime lockstep checks) and add its `TestModel` enum tag and `test_domains` entry in `build/test_plan.zig` (`cooler`, `cooler-requests`, `deepseek`, `qwen`, `mistral5`, `hy4`, `kernels`, `generate`, `load`, `server`, `prefix-cache`).
5. Add pack `aliases` in `arch.zig`, tier/launch entries in [usage](usage.md) and `README.md`, `docs/<arch>-*.md` + index rows in [AGENTS.md](../AGENTS.md#docs-index), [source-map](source-map.md), [pack-format](pack-format.md), [flags](flags.md), and [envvar](envvar.md), live tests in `tests/<arch>/`, and `NOTICE` entries for any ported kernels.
6. Add `<arch>` to `DROPPABLE` in `tests/test_arch_drop.sh` in the same landing.

## Static Bill & Cooler Integration

A Cooler arch on the static bill ([bill_redesign](bill_redesign.md)) implements `billing_traits.ledger_terms` (read via `src/billing/ledger_plan.zig:ledgerArch`), static narrow/wide/encode plan arenas (`src/tensor/plan/`), `cooler_contract`, and `src/<arch>/metallib.zig`. Today `dsv41`, `qwen4`, and `hy4flash` serve on `ledgerArch`, while `mistral5` runs Cooler-only using per-hook `billing_traits` (`request_bill`, `session_bytes`, `slot_ring`, `transient_reserve`, `prefill_chunk_cap`).

## Dropping an Architecture

`tests/test_arch_drop.sh` verifies every arch in `DROPPABLE` (`dsv41 qwen4 mistral5 hy4flash`) in parallel temporary git worktrees:

1. Deletes `src/<arch>/` and `src/<arch>_*unit.zig`, strips `// arch:<arch>` lines from `src/arch/{registry,chat_registry,meta,metallib_registry}.zig`, `src/bento_unit_host_*.zig`, `src/bento_host.zig`, `src/tests_bento_host.zig`, `src/tests_host_bills*.zig`, `src/tests_cooler.zig`, and `src/tests_prefix_cache.zig`, removes `src/<arch>/` entries from `tests/guards/lint.allow`, and drops `| \`<arch>/` rows from `docs/source-map.md`.
2. Runs `zig build -Darchs=<rest>` (Debug; also checks `zig-out/bin/bento` except when dropping `qwen4`/`dsv41`), `zig build test-build -Darchs=<rest>`, `zig build test-host -Darchs=<rest>`, and `./tests/test_doc_links.sh`.
3. Runs a single-arch `zig build -Doptimize=ReleaseFast -Darchs=<arch>` for each chosen arch to catch empty-union/empty-list comptime branches.

Options: `--since <ref>` (only archs whose `src/<arch>/` changed), `--plan`, `DROP_ONLY=<arch>`, `DROP_TRY=<arch>`, `DROP_KEEP=1`. `tests/test_arch_drop_self.sh` tests the script itself with a stand-in compiler.

`zig build arch-slice -Dslice-arch=<name>` compiles `src/<name>/arch.zig` as a standalone module importing only `build_options`, `sushi_trellis`, and `arch_host` (`src/arch_host_stub.zig`, parity-checked against `src/arch_host.zig`) via `src/arch/slice_check.zig`. Production `src/<arch>/arch.zig` files still hold `../` imports (S4 not yet landed), so `arch-slice` currently fails on them; `tests/test_arch_slice.sh` pins both pass and fail outcomes on probe folders.

A permanent drop commit removes:
- `src/<arch>/`, its `// arch:<arch>` lines (`src/arch/registry.zig`, `src/tests_host_bills*.zig`, `src/tests_cooler.zig`, `src/tests_prefix_cache.zig`), its `src/tests_<arch>.zig` root, any direct test imports in `src/tests_server.zig`, and its `tests/guards/lint.allow` lines;
- its `build/units.zig` (`ArchSpec` / `UnitSpec`) and `build/test_plan.zig` (`TestModel`, `test_domains`, `AloneTest`/`TestRef`) entries and `src/fixtures/model-configs/parsed.pins` sections;
- `tests/<arch>/`, `docs/<arch>-*.md`, index/pack/flag/README/`NOTICE`/web UI references, plus a `CHANGELOG.md` line.
