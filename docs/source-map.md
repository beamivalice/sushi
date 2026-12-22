# Source map

Which file under `src/` holds what, and the doc to read before changing it. A new file adds itself to a row here; a
moved or removed one updates its row in the same landing. `tests/test_doc_links.sh` checks every File-column filename
under `src/` (resolved as written under `src/`, or beside the entry before it; `<arch>` placeholders and globs are skipped). Each
file's `//!` header carries the detail; this table only routes.

Registered archs (`arch/registry.zig`): `dsv41`, `qwen4`, `step5`, `mistral5`.
`<arch>/<arch>_x.zig` stands for each folder that follows the pattern; irregular names follow it.

## Entry, CLI and process

| File | Role | Doc |
|---|---|---|
| `main.zig` / `cli_flags.zig` / `cli_dispatch.zig` / `cli_serve.zig` / `cli_offline.zig` / `cli.zig` / `cli_test.zig` / `flag_value.zig` / `cli_error.zig` / `help.zig` / `version.zig` / `version_abi.zig` | entry and acyclic CLI DAG (`cli-layer-import` lint): flags, dispatch, serve boot, offline run, `run/pull/list` + REPL, flag rules, CLI errors, `--help`, `--version` + link-root `version_options` ABI | server-lifecycle, flags |
| `chip.zig` / `device.zig` / `io_util.zig` / `xxh3.zig` / `fd_limits.zig` / `sleep_inhibit.zig` / `wired_pin.zig` / `log.zig` | sysctl machine id; GPU profile (`withProfile`); `std.Io` helpers; NEON XXH3-64; open-file limit; idle-sleep inhibit; `mlock` weight wiring; leveled log | server-lifecycle, engine-kernels |
| `launch.zig` / `opencode_persist.zig` / `zcode_launch.zig` / `assets/codex_model_instructions.md` / `repl_tools.zig` / `repl_input.zig` / `workspace_fs.zig` | `sushi launch <agent>`, OpenCode/ZCode config, Codex instructions; `sushi run` tools and tty input; confined workspace FS (std-only) | server-http-apis |
| `mcp/stdio.zig` / `board.zig` / `worker_pool.zig` / `native_worker.zig` / `worker_tools.zig` / `http_server.zig` / `mcp/*.zig` | `sushi mcp`: stdio JSON-RPC server, message board, native worker pool & 6-tool agent, compactor, SSE/HTTP clients, optional `--mcp-port` listener | flags |
| `update.zig` / `hf_pull.zig` / `pull_chunks.zig` / `downloads.zig` / `download_progress.zig` / `loop_download.zig` | self-update; `sushi pull` resume & parallel ranged chunks (`.partial.state`); `/v1/downloads`; loop-adapter download | server-lifecycle, usage-loop |
| `sushibar_main.zig` / `sushibar/` | `sushibar` menu bar app (AppKit via `objc.zig`; pure decisions in `sushibar_logic.zig`, no MLX) | server-lifecycle |
| `engine_dylib.zig` / `engine_abi.zig` | `libsushi_engine.dylib` (`zig build engine-dylib`): engine table v1 over in-process serve; pinned ABI layouts | server-lifecycle |
| `bench.zig` / `bench_box.zig` / `energy.zig` / `gpu_clock.zig` / `gpu_clock_live.zig` / `timeline_trace.zig` | `sushi bench` client; fan/thermal/power box control; CPU/GPU energy; live GPU clock; opt-in timeline tracer (`SUSHI_TIMELINE_TRACE`) | process-measurement |
| `ubench_main.zig` / `ubench_report.zig` / `ubench_shared.zig` / `trellis_ubench/root.zig` / `trellis_ubench/*.zig` / `<arch>/ubench*.zig` | `sushi-ubench` (`zig build ubench`): registry, CLI, report, cross-family & Trellis benches, each arch's `ubench` decl | process-ubench |
| `litegpu_main.zig` / `litegpu/main.zig` / `harness.zig` / `registry.zig` / `canary.zig` / `memo.zig` / `litegpu/*.zig` | `litegpu-test` (`zig build test-litegpu`): zero-MLX pure-Metal shader correctness runner, OOB canaries, memo, per-arch suites | process-test-optimization |
| `unit_split.zig` / `unit_call.zig` / `shared_cells_unit.zig` / `host_unit.zig` / `engine_unit.zig` / `engine_exports.zig` / `engine_call.zig` / `engine_backend.zig` / `cooler_unit.zig` / `cooler_call.zig` / `trellis/unit.zig` / `trellis/client.zig` / `trellis/exports.zig` / `trellis/sigs.zig` / `trellis/types.zig` / `trellis_unit_host.zig` / `metallib_resolve_unit.zig` / `metallib_resolve_abi.zig` / `<arch>_unit.zig` / `cross_unit_abi_test.zig` | `-Dunits=true` parallel build (20 `.o` units: `shared_cells`, `host`, `server_api`, `engine`, `engram`, `media`, `cooler`, `trellis`, 4 per-arch, 7 `bento*`, `metallib_resolve`): cross-unit C-ABI dispatch seams & ABI tests | process-test-optimization |

## HTTP server and request path

| File | Role | Doc |
|---|---|---|
| `server.zig` / `server_state.zig` / `server_test.zig` / `boot_gate.zig` / `http.zig` / `http_routes.zig` / `http_conn.zig` / `http_conn_test.zig` / `http_head.zig` / `ws.zig` / `byte_budget.zig` / `default_port.zig` | listener & lifecycle, globals, boot gate; HTTP primitives, single route/CORS table, connection I/O & auth, strict head parser, WebSocket framing, byte budget (`server-ingress-layer` lint) | server-lifecycle, server-http-apis |
| `request_fields.zig` / `request_model.zig` / `request_parse.zig` / `request_policy.zig` / `request_media.zig` / `request_admission.zig` / `request_ingress.zig` / `request_arm.zig` / `stop_sequences.zig` | request-field table; `"model"` extraction; body read; policy; multimodal ingress; memory/MTP/batching precheck; validate-render-admit tail; decode arming (`ThinkBound`/`CallForce`); stop sequences | server-http-apis |
| `chat_completions.zig` / `anthropic.zig` / `completions.zig` / `responses_api.zig` / `responses.zig` / `gemini_api.zig` / `gemini.zig` / `models_api.zig` / `settings_api.zig` / `web_tools.zig` / `generation_stream.zig` / `stream_pump.zig` | API surfaces (`/v1/chat/completions`, `/v1/messages`, `/v1/completions`, `/v1/responses` + WS, Gemini `/v1beta/models/...`, `/v1/models` + `/props`, `/v1/settings`, `/v1/web-tools`) & SSE stream helpers | server-http-apis |
| `server_api_unit.zig` / `server_api_exports.zig` / `server_api_call.zig` / `server_api_types.zig` / `server_api_backend.zig` / `host_call.zig` / `host_exports.zig` / `host_backend.zig` | `server_api.o` parallel compile unit & host-callback C-ABI seam (`-Dunits=true`) | server-http-apis, server-lifecycle |
| `internal_mode.zig` / `internal_mode_test.zig` / `cache_transfer.zig` / `cache_transfer_test.zig` / `cache_rdma.zig` / `adaptive_serving.zig` / `adaptive_config.zig` / `adaptive_host_test.zig` | `/v1/internal/*` layout switches (`drain`/`form`/`tp4`/`join`/`tp1`); session cache HTTP & RDMA (`uc_ring_v1`) transfer; adaptive TP serving runtime & config | server-http-apis, dsv41-arch |
| `ablation.zig` / `fast_model.zig` | per-request directional ablation (`--ablation-profiles`); optional server-level fast-model resolution (MLX-free) | flags, server-http-apis |
| `metrics.zig` / `metrics_history.zig` / `request_log.zig` / `status.zig` / `cache_stats.zig` / `spec_stats.zig` / `expert_stats.zig` / `disk_write_stats.zig` | Prometheus/JSON metrics, dashboard time series, finished-request ring, status line; cache, spec, streaming & SSD counters | server-http-apis |
| `webui.zig` / `webui/` | build-time single-page Web UI (`build/webui_gen.zig`, `webui-gen` built in `Debug`) from `webui/manifest.json`, HTML, CSS, `webui/js/` & DOMPurify | server-webui |

## Chat, templates, tool calls and text

| File | Role | Doc |
|---|---|---|
| `chat.zig` / `chat_test.zig` / `chat_json_test.zig` / `reply.zig` / `reply_stream.zig` / `reply_tags.zig` / `think_tags.zig` / `think_tags_test.zig` / `tool_progress.zig` / `effort.zig` | chat templates & typed context; reply settlement & MLX-free streaming state machine; tag markers; think-tag split; tool progress; effort words (`chat-parse-layer` lint) | server-tool-calling |
| `tool_calls.zig` / `tool_calls_test.zig` / `tool_calls/json_repair.zig` / `xml_hermes.zig` / `tag_dispatch.zig` / `tool_syntax.zig` / `tool_reading.zig` / `tool_schema.zig` | tool-call facade & `tool_choice`; JSON repair; Hermes/XML/DSML/invoke parsers; dialect dispatch & syntax; span reader; schema coercion | server-tool-calling |
| `template/template.zig` / `template/*.zig` / `template_oracle_test.zig` | Jinja2 chat-template engine in Zig (`lexer`, `parser`, `ast`, `value`, `render`, `builtins`, `tojson`, `facts`) + corpus oracle | server-tool-calling |
| `arch/chat.zig` / `<arch>/<arch>_chat.zig` | per-arch chat face: effort table, pinned template, image atom, pre-tokenizer (`registry.Chat`) | engine-arch-seam |
| `text/tokenizer.zig` / `tokenizer_deepseek.zig` / `tokenizer_tekken.zig` / `tokenizer_unicode.zig` / `tokenizer_nfc.zig` / `utf8_seq.zig` / `prompt_tok_cache.zig` / `tokenize_cache.zig` / `json_text.zig` / `text/*.zig` | `src/text/` (`text-layer-import` lint): BPE & special tokens; DeepSeek/Step-5 & Tekken v15 (Mistral 5) pre-tokenizers; Unicode/NFC; UTF-8; segment/prompt caches; `JsonWriter` | server-tool-calling, server-http-apis |
| `reasoning_protocol.zig` / `text/regex.zig` / `json_schema.zig` / `json_grammar.zig` / `token_mask.zig` / `row_grammar.zig` / `decode_constraints.zig` / `script_ban.zig` | constrained decoding: regex, JSON schema/grammar, token masks, per-row grammars (`CallForce`/`ThinkBound`), script suppression, reasoning protocol | server-http-apis |
| `format_corpus_test.zig` / `tool_traffic_replay_test.zig` | cross-family format corpus & hermetic captured agent-traffic replay | server-tool-calling |

## Scheduler, generation and speculation

| File | Role | Doc |
|---|---|---|
| `scheduler.zig` / `scheduler_test.zig` / `scheduler/services.zig` / `slot.zig` / `prefill_driver.zig` / `token_sink.zig` / `control_plane.zig` / `prefix_ops.zig` / `slot_exit.zig` / `model_lifecycle.zig` / `queue_ops.zig` / `inference_loop.zig` / `decode_tick.zig` / `test_harness.zig` | inference-thread coordinator: injected `Services`, `Slot`/`ExecPhase`, prefill driver, token sink, admin queue, prefix ops, 3-stage slot exit, `ModelRuntime` lifecycle, queues, main loop & decode ticks | server-lifecycle |
| `sched_policy.zig` / `slot_admission.zig` / `slot_outcome.zig` / `load_clock.zig` / `vision_queue.zig` / `forward_refusal.zig` / `prefill_rows.zig` | tick caps & admission rules (host tier); slot admission/outcomes; `[load]` clock; vision queue; mid-request memory refusal; short-prompt burst drain | server-lifecycle |
| `arch/sched.zig` / `<arch>/<arch>_sched.zig` / `dsv41/dsv41_thought_point.zig` | scheduler dispatch per arch & row-width / streamed-cap policy (`hwJoinedRowsMax`, `streamedRowsCap`) | server-lifecycle, engine-arch-seam |
| `generate.zig` / `prefill_job.zig` / `prefill_plan.zig` / `degenerate.zig` / `sampler.zig` / `sampler_test.zig` / `sampler_draw.zig` / `seen_penalty.zig` | generation, resumable `PrefillJob`, prefill plan, stop/degenerate guard; sampler, one-kernel draw & repeat penalty | server-lifecycle, engine-kernels |
| `spec/types.zig` / `cost_model.zig` / `planner.zig` / `commit.zig` / `decode_state.zig` / `logprobs.zig` / `spec_types.zig` / `spec_kind.zig` / `spec_commit.zig` / `spec_cost_gate.zig` / `round_cost.zig` / `round_meter.zig` | unified `src/spec/` core (MLX-free ranks): types, cost model & gates, width pickers/calibration, commit, `SpecState`, top-k logprobs; compat re-exports; round-cost table & meter | engine-mtp |
| `mtp.zig` / `mtp_plan.zig` / `mtp_policy.zig` / `mtp_round.zig` / `mtp_tick.zig` / `mtp_acceptance.zig` / `mtp_depth_bounds.zig` / `mtp_group_cost.zig` / `mtp_group_planner.zig` / `mtp_lookup.zig` / `mtp_dense_rows.zig` / `mtp_qmv.zig` | MTP: depth bounds, chip caps, draft rerank, plan/policy/round/tick, grouped cost/planner, prompt-lookup drafts, multi-row GEMV & QMV kernels | engine-mtp |
| `drafter_round.zig` / `drafter_rows.zig` / `group_sched.zig` / `group_spec_policy.zig` / `arch/spec_dispatch.zig` / `arch/drafter.zig` | block drafters: shared drafter rounds & verify widths, grouped-speculation runtime, lifecycle dispatch seam & head drafters | engine-mtp |

## Models, settings, load and arch seam

| File | Role | Doc |
|---|---|---|
| `model.zig` / `model_parse.zig` / `model_weights.zig` / `model_test.zig` / `model_settings.zig` / `model_discovery.zig` / `model_registry.zig` / `model_registry_test.zig` / `checkpoint_catalog.zig` / `folder_identity.zig` / `model_handle.zig` | model config/parse/weights (`model-layer-import` lint), per-model settings, discovery, registry, single-pass shard catalog, `FolderId`; `ForwardCtx` & loaded-model ops | server-lifecycle |
| `setting_source.zig` / `settings_schema.zig` / `settings_resolve.zig` | setting provenance, comptime settings/flag schema, single resolver (flag > `model-settings.json` > default) | server-lifecycle, flags |
| `model_load.zig` / `model_load/settings.zig` / `streaming.zig` / `weights.zig` / `prefix_attach.zig` / `cooler_lifecycle.zig` / `warmup.zig` | load coordinator (`model-load-leaf-import` lint): settings/preflight, streaming budget, weight/drafter/vision init, prefix attach, Cooler ledger & `LoadTransaction`, warmup | server-lifecycle, engine-memory-admission |
| `arch/registry.zig` / `registry_test.zig` / `traits.zig` / `config.zig` / `handle.zig` / `host.zig` / `cooler_kit.zig` / `catalog_loader.zig` / `flags.zig` / `offline.zig` / `slice_check.zig` / `arch_host.zig` / `arch_host_stub.zig` / `tool_root.zig` / `<arch>/arch.zig` | sole arch names outside a folder; trait contracts; config/handle/host seams; Cooler mixins; catalog loader; arch flags; offline hooks; `arch-slice` root; host services & offline tool root | engine-arch-seam |
| `<arch>/<arch>_flags.zig` / `<arch>/<arch>_state.zig` | per-arch launch flags/refusals and extra state beyond trunk (load, `deinit`, cache reset) | engine-arch-seam |
| `cooler_side.zig` / `cooler_warm.zig` / `owned_weights.zig` / `weights_where.zig` / `safetensors.zig` / `pair1_slots.zig` | Cooler pack-format preflight (`formatGap`); served warm sweep; owned-region weights; predicate shard loader; native safetensors to Metal buffers; PAIR1 geometry | engine-own-forward |
| `cooler_contract_test.zig` / `cooler_*_test.zig` / `arch/contract_util.zig` / `held_fixture.zig` / `<arch>/<arch>_contract.zig` | Sushi Cooler contract on tiny fixtures (`load`, faults, `manifest`, `pool`, `prefill_bill`, `requests`, `restore`, `held_*`, `late`) | testsuite, engine-own-forward |

## Memory bill

| File | Role | Doc |
|---|---|---|
| `billing/root.zig` / `ledger.zig` / `ledger_plan.zig` / `static_bill.zig` / `residency.zig` / `machine.zig` / `refusal.zig` / `policy.zig` / `budget.zig` / `billing/*_test.zig` | `src/billing/` (MLX-free, `bills-leaf-import` lint): admission/preflight; `Ledger` & static-bill sizing/runtime; multi-model residency & donor cede; machine limits; refusals; cache/context policy; streaming budget | engine-memory-admission, bill_redesign |
| `memory_bill.zig` / `memory_bill_test.zig` / `arch/memory_bill.zig` / `gpu_mem.zig` | offline `sushi memory-bill <pack>` dry-load breakdown (arch-free via `arch/memory_bill.zig`); live GPU memory readers | engine-memory-admission |
| `<arch>/<arch>_bill.zig` | per-arch closed-form bill terms (`qwen4`/`dsv41`/`step5` wired to static-bill ledger; `mistral5` Cooler off-ledger) | engine-memory-admission, bill_redesign |
| `tensor/plan/plan_api.zig` / `plan_trace.zig` / `plan_region.zig` / `probe_driver.zig` / `arena_host.zig` / `fixed_ring.zig` / `encode_media.zig` / `sample_arena.zig` / `sample_binding.zig` / `envelope_hash.zig` / `cliffs.zig` / `dispatch.zig` | D97 static plan: surface, trace recorder, first-fit regions, dry-probe driver, narrow+wide arenas, fixed rings, vision encode & sample arenas, binding generator, envelope hash, probe cliffs, narrow-vs-wide gate | bill_redesign |
| `<arch>/<arch>_plan.zig` / `<arch>/<arch>_sample_plan.zig` / `<arch>/<arch>_encode_plan.zig` | each static-bill arch's forward, sample and vision encode plans | bill_redesign |
| `fill_marks.zig` / `transient_peak.zig` | host fill-hazard marks checked at pass commit; `[transient-peak]` meter | engine-own-forward |

## Sushi Cooler engine and Metal

| File | Role | Doc |
|---|---|---|
| `tensor/api.zig` / `types.zig` / `core.zig` / `core_test.zig` / `storage.zig` / `pass.zig` / `pool.zig` / `pool_class.zig` / `arena.zig` / `route.zig` / `route_test.zig` / `ops.zig` / `chains.zig` / `kernel.zig` / `dtype_rule.zig` / `loop_ops.zig` / `packed_copy.zig` | Sushi Cooler: zero-MLX API (`cooler-no-mlx-import` lint); zero-import C-ABI tensor types leaf; engine core over storage, passes/fences, pools, arenas; tensor route hook; views, elementwise & fused chains; precompiled kernel launch; dtype rules; loop ops | engine-own-forward |
| `tensor/stock.zig` / `stock_test.zig` / `matmul.zig` / `gather_mm.zig` / `quantized.zig` / `attention.zig` / `reduce.zig` / `sort.zig` / `scan.zig` / `random.zig` / `tensor/metallib/*.metal` / `tensor/mlx_bf16_math.metal` | Cooler stock kernels compiled into `sushi.metallib` (norms, softmax, RoPE, quantize, matmul, gather/quantized MM, attention, reduce, sort, scan, random) | engine-own-forward |
| `metallib_path.zig` / `metallib_gen_main.zig` / `metallib_catalog.zig` / `tensor/metallib_spec.zig` / `metallib_custom.zig` / `metallib_shared.zig` / `metallib_trellis.zig` / `tensor/metallib_trellis_*.zig` / `<arch>/metallib.zig` / `kernels/*.metal` / `kernels/msl/*.zig` / `kernels/sushi_fc.h` / `kernels/dsv41/*.metal` | `sushi.metallib` discovery, build-time codegen (`gen-metallib`; `build/metallib.zig` defers 17 stock `.metal` compiles behind `gen_run` for Wave-1 scheduling), custom-kernel catalog, 22 domain MSL leaf files (`kernels/msl/*.zig`), FC-native shaders (incl. `dsv41_markov_row_{only,masked}.metal`), typed Trellis resolvers over zero-host `sushi_trellis_sources` (`trellis-layer-import` lint), per-arch kernel specs | engine-own-forward |
| `pipeline_manifest.zig` / `tensor/pipeline_registry.zig` / `pipeline_cache.zig` / `arch/cooler_pipelines.zig` / `dsv41/dsv41_pipelines.zig` | pipeline manifest & `MTLBinaryArchive`; recorded recipes; worker-thread pipeline creation; shared Cooler load plan | engine-own-forward |
| `metal.zig` / `metal_def.zig` / `metal_keys.zig` / `metal_minify.zig` / `tensor.zig` / `tensor_pages.zig` / `tensor_util.zig` / `tensor_ops.zig` | Metal from Zig (device, queue, pipelines, buffers, fences); custom kernel defs, sort keys, minifier; transitional tensor-shim/ops helpers | engine-own-forward |
| `tp.zig` / `tp/jaccl.zig` / `jaccl_test.zig` / `jaccl_wide_test.zig` / `rpc.zig` / `slice_plan.zig` / `ibv_shim.c` / `ibv_shim.h` / `tp_c.h` / `tp/jaccl/*.zig` | Cooler-native tensor parallel over TB5 RDMA: fence buffers & RDMA worker; JACCL collectives (ring, mesh, wide, side channel, SIMD reduce); leader->follower RPC; load-time TP slicing | engine-own-forward, dsv41-arch |
| `arm_trial.zig` / `nax_gate.zig` / `attn_kernels.zig` / `sdpa_split.zig` / `verify_qmm.zig` / `verify_moe.zig` / `moe_router.zig` / `moe_gqmv.zig` / `moe_stream_compute.zig` / `hc_kernels.zig` / `hc_prefill.zig` / `sparse_select.zig` | kernel arm trial verdict; NAX/OS gates; shared attention & hd-256 SDPA split planner; verify QMM/MoE; router; gather-QMV; streamed-expert compute; HC stages & fused prefill; sparse-select indexer | engine-kernels |
| `fp8_int8_nax.zig` / `affine_int8_nax.zig` / `fp8_block.zig` / `fast8_dense.zig` / `fast6_dense.zig` / `fast6_g1_tables.zig` / `linear.zig` | int8 NAX prefill for FP8 (`fp8_block`/`mxfp8`) & affine weights; FP8 linears; FAST8 & FAST6-G1 dense linears; bound `Linear` tag | engine-kernels, pack-format |
| `trunk.zig` / `trunk_kernels.zig` / `trunk_ops.zig` / `trunk_moe.zig` / `trunk_test.zig` / `trunk_helpers_test.zig` / `trunk_stq.zig` / `moe_shared_fold.zig` / `layer_weights.zig` / `forward_diag.zig` / `test_support.zig` | `Trunk`: embeddings, lm head, RoPE, forward ops, MoE; STQ trunk bank binding; folded gated shared expert; layer weights; `diagEnvOn`; shared test helpers | engine-own-forward, engine-trellis-experts |
| `vision.zig` / `vision_common.zig` / `vision_common_types.zig` / `mrope.zig` / `media_unit.zig` / `media_exports.zig` / `media_call.zig` / `media_types.zig` / `media_state.zig` / `media_backend.zig` / `arch/media.zig` / `<arch>/<arch>_media.zig` / `<arch>/<arch>_vision.zig` / `qwen4/qwen_vision.zig` / `webp/root.zig` / `webp/unit.zig` / `webp/*.zig` | media input (`media.o` parallel unit): tower holder, preprocessing, M-RoPE, per-arch processor & vision tower; pure-Zig WebP decoder (`webp/unit.zig`, `webp.o`, `test-host-webp`) | server-lifecycle, server-http-apis |

## Trellis/STQ experts, streaming and packs

| File | Role | Doc |
|---|---|---|
| `trellis/root.zig` / `trellis/client.zig` / `trellis/types.zig` / `trellis/sigs.zig` / `trellis/call.zig` / `trellis/exports.zig` / `trellis/pack.zig` / `trellis/side_cache.zig` / `trellis/trunk.zig` / `trellis/stq_bank.zig` / `trellis/stq_embed.zig` / `trellis/sources/` / `trellis/sources/policy.zig` / `trellis/*.zig` | `sushi_trellis` module & zero-host `sushi_trellis_sources` (arch-free, `trellis-layer-import` lint): type-only `-Dunits=true` client ABI, codebooks, rate groups, multi-row projections (`project_rows_*`), INT8 MoE NAX GEMMs, shared-expert fusion, STQ banks & embedding gather, dispatch policy, pack reader | engine-trellis-experts |
| `trellis_bn64_test.zig` / `trellis_flat_layout_test.zig` / `tests_trellis_host.zig` | Trellis kernel/layout tests & `test-trellis-*` host root | engine-trellis-experts |
| `expert_store.zig` / `expert_quant.zig` / `expert_drop.zig` / `expert_usage.zig` / `expert_bf16_kernels.zig` / `imatrix.zig` | expert layouts & `QuantStore`; `--drop-expert` & `expert_usage.json` ranking; BF16 expert kernels; imatrix capture | engine-expert-streaming |
| `expert_plan.zig` / `expert_stream.zig` / `expert_stream_test.zig` / `expert_stream_fixtures_test.zig` / `expert_stream/` / `expert_stream/bias_auto.zig` / `expert_stream/*.zig` / `expert_io.zig` / `prefetch_plan.zig` / `ssd_io_governor.zig` / `uncached_read.zig` | SSD expert streaming: cache plan & budgets; `Engine` facade over layered submodules (`cache`, `store`, `slabs`, `txn`, `prefetch`, `borrow`, `spec`, `decode_overlap`, `bias_auto`); I/O, prefetch budget, NVMe queue governor, `F_NOCACHE` reads | engine-expert-streaming |
| `engram.zig` / `engram_store.zig` / `engram_unit.zig` / `engram_exports.zig` / `engram_call.zig` / `engram_store_call.zig` / `engram_types.zig` / `engram_store_types.zig` / `engram_backend.zig` / `ngram_store.zig` / `ngram_header.zig` / `loop_bundle.zig` / `loop_spec.zig` | Engram n-gram hash & tables and small-row SSD offload (`EngramStore`, split into parallel `engram.o` unit); BF16 n-gram store & header validation; looped-decoder bundle loader & launch options | dsv41-arch, usage-loop |
| `pack_index.zig` / `pack_state.zig` / `pack_stamp.zig` / `pack_update.zig` / `repack.zig` / `repack_stamp.zig` / `repack_stamp_test.zig` | pack safetensors index & Trellis bank checks; folder state; revision stamp & HF update check; `sushi repack` to pair-major | pack-format |
| `bento_main.zig` / `bento_host.zig` / `bento_unit_host_*.zig` / `bento/` / `bento/root.zig` / `bento/unit.zig` / `bento/tune_unit.zig` / `bento/codecs_unit.zig` / `bento/arch_*_unit.zig` / `bento/core/safetensors_dir.zig` / `bento/codecs/encode_common.zig` / `bento/codecs/fast_dense.zig` / `bento/codecs/mxfp8.zig` / `bento/pipeline/stq_driver.zig` / `bento/tune/tune_trainer.zig` / `bento/tune/tune_nax_test.zig` | standalone zero-MLX `bento` converter (`pack`, `quant`, `dequant`, `verify`, `fold`, `vision`, `tune`) split into 7 parallel `bento*.o` units (`bento`, `bento_tune`, `bento_codecs`, 4 per-arch) with scoped `bento_unit_host_*.zig` hosts; acyclic 5-layer DAG under `bento/` (`core/`, `codecs/`, `pipeline/`, `arch/`, `tune/`; `scripts/bento_dag.py --bento-dag`): SPEC1/PAIR1 search, GPTQ/affine, FAST6/8 dense, leaf `sushi_mxfp8` (`test-host-mxfp8`), Hessians, per-arch writers (Qwen4, DeepSeek, Step-5, Mistral 5), loop folds, E2E KL tuner | encoder, engine-trellis-encoder |

## KV cache, prefix cache and SSD tier

| File | Role | Doc |
|---|---|---|
| `kv_cache.zig` / `kv_cache_test.zig` / `ssm_cache.zig` / `kv_quant.zig` / `kv_quant_config.zig` / `row_store.zig` / `live_points.zig` | KV & SSM caches; KV-quant config & packed geometry; growing row stores; live restore points against SSD tier | engine-kv-cache, engine-prefix-cache |
| `kv_offload/mod.zig` / `types.zig` / `pool.zig` / `store.zig` / `io_engine.zig` / `window.zig` / `warmup.zig` / `arch/kv_offload.zig` / `<arch>/<arch>_offload.zig` / `<arch>/<arch>_slab_layout.zig` / `kv_offload_gpu_test.zig` | SSD KV offload (`--kv-offload`): slab pool, SSD page store, I/O engine, encode-ahead window ring, tail warm-up; arch hooks & slab layouts | engine-kv-cache |
| `prefix_cache.zig` / `prefix_cache_types.zig` / `prefix_cache_index.zig` / `prefix_cache_evict.zig` / `prefix_cache_commit.zig` / `prefix_cache_admin.zig` / `prefix_policy.zig` / `prefix_cache_*_test.zig` | hot prefix cache: types, lookup/restore, eviction, commit & SSD-first flush, `/v1/prefix-cache` admin; thinning/winner/victim rules | engine-prefix-cache |
| `kv_disk_cache.zig` / `kv_disk_types.zig` / `kv_disk_index.zig` / `kv_disk_restore.zig` / `kv_disk_persist.zig` / `kv_disk_writer.zig` / `kv_disk_fs.zig` / `disk_format.zig` / `disk_placement.zig` / `disk_placement_test.zig` / `kv_disk_*_test.zig` | SSD tier: index/GC, restore, persist & donor share, background writer, CAS facade, wire format, budget & roots | engine-prefix-cache |
| `prefix/store.zig` / `store_test.zig` / `prefix_vfs.zig` / `prefix_vfs_tensors.zig` / `prefix_vfs_tensors_test.zig` / `restore_dump.zig` / `restore_tape.zig` / `restore_tape_emit.zig` | flat CAS blob store (`prefix_vfs.zig` shim); tensor files as CAS blocks; restore dumps & tapes | engine-prefix-cache |
| `arch/prefix.zig` / `arch/prefix_controller.zig` / `<arch>/<arch>_prefix.zig` | prefix dispatch over the arch seam; shared restore-point & seat controller | engine-prefix-cache |

## Offline tools

| File | Role | Doc |
|---|---|---|
| `kld.zig` / `kld_fixture.zig` / `kld_capture_util.zig` / `kld_calib.zig` / `kld_layer_major.zig` / `hidden_capture.zig` / `<arch>/<arch>_kld_capture.zig` / `<arch>/<arch>_layer_major.zig` / `dsv41/kld_capture.zig` | `sushi kld capture` / `compare`, fixtures & scoring; layer-major calibration rows; residual writer (`SUSHI_HIDDEN_OUT`); per-arch capture hooks | quality-kld |

## Architectures

| File | Role | Doc |
|---|---|---|
| `dsv41/dsv41_model.zig` / `dsv41_weights.zig` / `dsv41_mla.zig` / `dsv41_moe.zig` / `dsv41_forward.zig` / `dsv41_snapshot.zig` / `dsv41_warm.zig` / `dsv41/dsv41_*.zig` | DeepSeek-V4.1: model coordinator over weights, MLA, MoE, forward, snapshot, warm (`arch-model-leaf-import` lint); config, QAT, Engram, DSpark, loop/LoRA, stream, TP rows, transfer, adaptive mode, offload, plans | dsv41-arch, dsv41-memory |
| `qwen4/qwen4_forward.zig` / `qwen4_common.zig` / `qwen4_attn.zig` / `qwen4_attn_kernels.zig` / `qwen4_moe.zig` / `qwen4_mtp.zig` / `qwen4_plan_exec.zig` / `qwen4_plan.zig` / `qwen4/qwen4_*.zig` / `qwen4/gdn_decode.zig` / `qwen4/qwen4_exp.zig` | Flash-Next (`qwen4_exp`) & `qwen4_moe`: forward/plan DAG (`qwen4-forward-leaf-import` lint), GDN recurrence & decode, MTP, HC, loop, offload, prefix, bill | qwen4-arch, engine-mtp |
| `qwen4/qwen4_qsa.zig` / `qwen4_qsa_state.zig` / `qwen4_qsa_select.zig` / `qwen4_qsa_gather.zig` / `qwen4_qsa_attn.zig` / `qwen4_qsa_test.zig` / `qwen4_disk_qsa.zig` | QSA sparse long-context attention: state, block select, gather, split-K attention, orchestrator, SSD side | qwen4-qsa-long-context |
| `step5/arch.zig` / `step5/step5_model.zig` / `step5_forward.zig` / `step5_store.zig` / `step5/*.zig` | Step-5 (Cooler-only, pair-major STQ, static bill): model, forward, KV+DSA stores, kernels, plans, MTP drafter, offload, vision | step5-arch |
| `mistral5/arch.zig` / `mistral5_model.zig` / `mistral5_forward.zig` / `mistral5_attn.zig` / `mistral5_index.zig` / `mistral5_gdp.zig` / `mistral5_moe.zig` / `mistral5_mtp.zig` / `mistral5_stream.zig` / `mistral5_offload.zig` / `mistral5_pack_load_test.zig` / `mistral5/mistral5_*.zig` | Mistral 5 (`mistral5`/`mistral_large5`, Nano-95B & Flash-422B): hybrid GDP + NoPE MQA with FP8 DSA index, MXFP4/PAIR1 MoE, shared MTP head, Pixtral vision, SSD streaming, KV offload & lossless-pack load tests | mistral5-arch |
| `<arch>/fixtures/` / `<arch>/<arch>_fixtures.zig` / `fixtures/` | release configs, tensor lists & templates read by tests | testsuite |

## Tests

| File | Role | Doc |
|---|---|---|
| `tests.zig` / `tests_*.zig` / `<arch>/arch_tests.zig` / `*_test.zig` / `<arch>/*_test.zig` | per-domain test roots (`tests_host_{text,bills,core}.zig`, `tests_cooler*.zig`, per-arch, `tests_server.zig`, ...) planned by `build/test_plan.zig`, run by `scripts/test_runner.zig` | testsuite |
| `test_env.zig` / `test_expect.zig` / `test_models.zig` / `test_note.zig` / `test_rest.zig` / `test_wait.zig` | shared harnesses: env readback, cheap assertions, pack lookup (`$SUSHI_MODELS_DIR`), skip notes, per-test reset, bounded waits | testsuite |
| `arch_fixtures_test.zig` / `launch_fixtures_test.zig` / `mrope_fixtures_test.zig` / `request_media_fixtures_test.zig` / `ubench_report_fixtures_test.zig` | arch data read by shared tests so no shared file declares it | engine-arch-seam, testsuite |
