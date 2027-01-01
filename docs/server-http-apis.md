# Server: HTTP APIs, streaming, sampling and constrained output

HTTP route contracts, generation surfaces (OpenAI Chat/Completions/Responses, Anthropic Messages, Gemini), streaming/usage parity, sampling and effort tables, constrained JSON, observability, admin/board/download APIs, agent launchers, and research tools. Read this before touching `src/server.zig`, `src/http.zig`, `src/http_routes.zig`, `src/http_conn.zig`, `src/http_head.zig`, `src/request_fields.zig`, `src/request_parse.zig`, `src/request_policy.zig`, `src/request_ingress.zig`, `src/request_arm.zig`, `src/request_admission.zig`, `src/chat_completions.zig`, `src/completions.zig`, `src/anthropic.zig`, `src/responses_api.zig`, `src/gemini.zig`, `src/gemini_api.zig`, `src/models_api.zig`, `src/settings_api.zig`, `src/prefix_cache_admin.zig`, `src/downloads.zig`, `src/web_tools.zig`, or `src/launch.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [server-tool-calling](server-tool-calling.md), [server-lifecycle](server-lifecycle.md), [server-webui](server-webui.md), [engine-mtp](engine-mtp.md).

## Routes, auth, and error envelopes (`src/http_routes.zig`, `src/http_conn.zig`)

`src/http_routes.zig` is the single route table (exact paths match before prefixes). Unknown paths return 404 **before** any model resolution or cold load; known paths with unsupported methods return 405 with `Allow` (`http_routes.allowedMethods`); `HEAD` mirrors `GET` without a body (`Conn.head_only`).

| Group | Routes | Methods | Auth & CORS |
|---|---|---|---|
| Web UI pages | `/`, `/chat`, `/dashboard`, `/downloads`, `/models`, `/settings`, `/board` | `GET, HEAD` | Open without `--api-key` |
| Health & telemetry | `/health` (open), `/metrics`, `/metrics.json`, `/props` | `GET, HEAD` | `--api-key` (loopback exempt unless `--api-key-strict`) |
| Tokenizer | `/tokenize`, `/detokenize` | `POST` | Standard API auth |
| OpenAI generation | `/v1/chat/completions`, `/v1/completions` | `POST` | Standard API auth; CORS-open |
| Anthropic | `/v1/messages`, `/v1/messages/count_tokens` | `POST` | Standard API auth; CORS-open |
| OpenAI Responses | `/v1/responses` (`GET` = WS upgrade, `POST` = HTTP), `/v1/responses/compact` (`POST`), `/v1/responses/{id}` (`GET, HEAD, DELETE`) | See left | `compact` & `{id}` enforce same-origin & omit wildcard CORS; `DELETE {id}` is admin-gated (`--admin-key`), reads stay open; WS upgrade enforces same-origin |
| Gemini | `/v1beta/models/{model}:{generateContent,streamGenerateContent,countTokens}` | `POST` | Accepts `x-goog-api-key`, `Authorization: Bearer`, `x-api-key`, Basic, `?key=`/`?api_key=` (duplicate credential headers or query params fail closed); CORS-open |
| Models (read) | `/v1/models`, `/v1/models/load-preview`, `/v1/models/{id}` | `GET, HEAD` | Standard API auth |
| Admin / mutating | `/metrics/enable`, `/v1/load-model`, `/v1/unload-model`, `/v1/models/rescan`, `/v1/models/delete`, `/v1/models/loop/download`, `/v1/models/loop/check`, `/v1/settings` (`GET, HEAD, POST`), `/v1/prefix-cache` (`GET, HEAD`), `/v1/prefix-cache/clear`, `/v1/downloads` (`GET, HEAD, POST`), `/v1/downloads/cancel`, `/v1/downloads/settings`, `/v1/slots/cancel` | `POST` unless noted | Admin-gated (`--admin-key` enforced on all peers including loopback; else `--api-key`), same-origin (`CrossOriginGuard.always`), no wildcard CORS |
| MCP Board & workers | `/api/board/{messages,wait,post,clear,namer/suggest}`, `/api/board/workers` + `/{spawn,compact,pause,resume,abort,abort-all,delete,max-turns}`, `/api/board/workers/{id}/log`, `/api/board/workers/external/{register,<id>,<id>/heartbeat}` | Per route table | Admin-gated, same-origin, no wildcard CORS; remote peers refused without `--api-key` or `--admin-key` (`boardRemoteRefused`) |
| Loopback privileged | `/v1/tools`, `/v1/update` | `POST` | Admin-gated, loopback bind + loopback peer + own `Origin`, no wildcard CORS |
| Adaptive / internal | `/v1/cache/*`, `/v1/internal/*` | Per handler | Dedicated bearer keys; no wildcard CORS; 404 when disabled |

- **Same-origin rule (`crossOriginRefusedForPeer`)**: requests with no `Origin` (curl, SDKs) pass; requests with a foreign `Origin` return 403. Explicit binds match the bind host; wildcard binds match `Host` only if it is an IP literal (never a DNS name), else loopback.
- **Error envelopes (`http.apiOfPath`, `http.ErrorEnvelope`)**: set from the request path before any body is read — `/v1/messages*` uses Anthropic's `{"type":"error",...}`, `/v1beta/models*` uses Gemini's `{"error":{"code":N,"message":...,"status":"<GRPC_STATUS>"}}`, all others use OpenAI's envelope (except `GET /metrics` 503 plain text). Lint `error-body-literal` forbids hand-rolled error JSON outside `http.zig`. Every refusal message allocates dynamically (`mapGenerationError`, `loadRefusalMessage`, `memoryContextRefusalMessage`) and all user/model strings pass through `json_text` escaping.

## Generation surfaces

- **Model routing (`routeRequestModel`, `request_model.parseBodyObject`)**:
  - Extracts top-level `"model"` only via `std.json.Scanner` (decoding JSON escapes, skipping nested objects, rejecting duplicate top-level `"model"` keys with 400).
  - Omitted `model` (`""`) or `"sushi"` selects the default model; exact registered IDs or filesystem paths (`/…`, `~/…`) route to that entry; any unknown ID returns `404 model_not_found` (Anthropic `not_found_error`, Gemini `NOT_FOUND`) — never falls back to default.
  - `--alias <name>` replaces the launch model's default ID in `/v1/models`, `/props`, `X-Sushi-Model`, and response `"model"` / Gemini `"modelVersion"` (refusing conflicts or reserved `"sushi"` at startup). Every 2xx model response sets `X-Sushi-Model` (with `Access-Control-Expose-Headers: X-Sushi-Model`) and echoes `request_policy.servedModelId`.
- **Canonical prompt rendering**: all surfaces parse body once (`.parse_numbers = false`), join text/thinking parts via `chat.TextJoin` (`\n`), drop empty messages (`Message.carriesNothing`), map `developer` → `system` and `function` → `tool` (`canonicalRole`), and refuse unknown roles with 400 (`ChatRoleUnknown`). Zero-token prompts return 400 `invalid_request_error` (`error.EmptyPrompt`).
- **DeepSeek-V4.1 controls**: `latest_reminder` role (rendered as `<｜latest_reminder｜>` after assistant header via `arch_chat.reminderRole`; 400 `ChatRoleUnknown` on other archs) and message `task` (`action`, `query`, `authority`, `domain`, `title`, `read_url`; 400 `ChatTaskUnsupported` on other archs or on `tool` messages).
- **`max_tokens` resolution (`request_policy.filledMaxTokens`)**: positive client `max_tokens`/`max_completion_tokens`/`max_output_tokens` (0/null = omitted) > `--max-tokens` > model setting > arch default (DeepSeek-V4.1: 256,000) > `ENGINE_DEFAULT_MAX_TOKENS` (32,768; Responses with JSON format and no budget defaults to `DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS` = 2,048). Values exceeding remaining context are clamped rather than rejected, emitting `X-Sushi-Max-Tokens-Cut: <requested> -> <granted>` when the client explicitly asked.
- **OpenAI `/v1/chat/completions` & `/v1/completions`**:
  - Usage always includes `prompt_tokens_details.cached_tokens` (`generation_stream.formatChatUsage`). `n > 1` returns 400. IDs are opaque and process-unique; all SSE chunks share one ID.
  - Non-streaming `/v1/completions` includes `timings` (`prompt_n`, `cached_n`, `prompt_ms`, `predicted_ms`). Raw text prompts prepend `ModelConfig.text_prompt_bos` (DeepSeek BOS).
  - `continue_final_message` is explicit on Chat and inferred on `/v1/messages`.
  - OpenAI Predicted Outputs (`prediction: {"type": "content", "content": string | [{"type": "text", "text": ...}]}`) is accepted on `/v1/chat/completions`, capped at 256 KiB on a UTF-8 boundary (65,536 tokens via `encodeRequest`), and passed strictly to the lossless lookup/BurstEdit draft index without modifying prompt tokens, KV state, or prefix-cache keys.
- **OpenAI `/v1/responses` & WebSocket**:
  - Stateful via `ResponseStore` (128-bit hex `resp_<32 hex>`, bounded LRU: 256 entries / 64 MiB, refcounted via `acquire`/`release`) and per-WS `WsLocalCache` (64 entries / 16 MiB; `store:false` chains stay connection-local, lint `response-store-field`).
  - `GET /v1/responses` without `Upgrade: websocket` returns `426 Upgrade Required` before model load; missing, malformed, or duplicate `Sec-WebSocket-Key` returns 400. Each WS turn holds its model only for that turn (`holdTurnModel`). WS errors emit `{"type":"error","status":N,...}` frames; binary frames return 400 + close 1003; close codes route through `wsEndOf` (1000 client, 1001 shutdown, 1002 protocol, 1003 binary, 1008 read timeout, 1009 over size cap, 1011 internal).
  - `input` capped at 8,192 items (`request_parse.MAX_INPUT_ITEMS`). Consecutive assistant items (`reasoning`, message, `function_call`s) merge into one turn (`responses.joinAssistantTurn`); replayed plaintext `reasoning` items populate `reasoning_content` (encrypted/empty items dropped). `max_output_tokens` cuts end in `response.incomplete` (`incomplete_details.reason: "max_output_tokens"`).
  - Tools (`request_parse.toolsFault`, max 512 per request): supports `function` and `namespace` (flattening member functions via `responsesFunctions`, echoing `"namespace"` on calls via `responses.appendFunctionCallItem`; duplicate names or hosted tools like `web_search` return 400).
  - `/v1/responses/compact` reads `model`, `input`, `instructions`, and `previous_response_id` without generating.
- **Anthropic `/v1/messages` & `/v1/messages/count_tokens`**:
  - Maps typed content blocks, `input_schema` → `parameters`, `stop_reason`/`stop_sequence`, and strict sequential SSE block lifecycle (`closeAnthropicBlock`). `usage.input_tokens` excludes `cache_read_input_tokens` (both restated in `message_delta`). Tool types other than `custom` return 400. Empty text blocks are omitted when only thinking is emitted.
  - `/v1/messages/count_tokens` returns `{"input_tokens": N}` (= `usage.input_tokens + cache_read_input_tokens`) via `renderAnthropicPrompt` + media expansion without scheduling, caching, or failing on context overflow.
- **Gemini `/v1beta/models/{model}:{action}` (`src/gemini.zig`, `src/gemini_api.zig`)**:
  - Actions: `:generateContent`, `:streamGenerateContent` (`?alt=sse` for SSE, omitted/`?alt=json` for JSON array), `:countTokens` (`{"totalTokens": N}`). Model IDs with `/` pass verbatim or `%2F`-encoded; unknown actions 404 before load.
  - Expands `functionResponse` parts into `tool` messages under both `"model"` (`agy`) and `"user"` roles; ignores `thoughtSignature`. Accepts both `parametersJsonSchema` and legacy uppercase/nullable Gemini `parameters`.
  - `generationConfig.thinkingConfig`: `thinkingBudget` (`0` = off, `>0` = cap, `-1` = uncapped), `thinkingLevel` (case-insensitive effort word), `includeThoughts: false` (hides `thought: true` parts while keeping `thoughtsTokenCount`). `usageMetadata` reports `promptTokenCount`, `cachedContentTokenCount`, `candidatesTokenCount`, `thoughtsTokenCount`, and `totalTokenCount`. `responseMimeType: "application/json"` with `responseJsonSchema`/`responseSchema` arms constrained JSON via `request_ingress.admitAndArm`.
- **Media across all surfaces**: base64 data URLs only (remote URLs refused, never fetched) across all roles/tool results (`image_url`/`video_url`, Anthropic `image`, Responses `input_image`, Gemini `inlineData`). Limits: 1,024 images (`chat.MAX_REQUEST_IMAGES`), named 400 on decode failure or unsupported `input_audio`, 500 on encode failure. Stored Responses history keeps text only.
- **`/v1/models`, `/props`, & `GET /v1/models/load-preview`**:
  - Rows expose top-level `context_length` and `max_model_len`, `bytes_on_disk` (billed `*.safetensors`, excluding SSD Engram tables), `bytes_linked` (external symlinks), `bytes_total` (all pack files up to 3 levels deep), streaming metadata (`streaming`, optional `streaming_required`, `memory_budget_gb`, `weight_budget_gb`, and legacy `ssd_budget_gb` when neither canonical budget is set on ready rows), `reasoning_efforts`, `default_reasoning_effort`, `reasoning_effort_budgets`, `reasoning_effort_values`, top-level `vision` on ready rows, and `meta.{quantization,default_max_tokens,default_temperature,default_top_p,default_top_k,pack_update,loop}`. Unloaded rows list `chat` capability when `chat_template.jinja` exists or `Facts.renders_own_chat_template` is true.
  - Both `/props` (`settings.vision`) and ready `/v1/models` rows (top-level `vision`) report `mode` (`"off"|"resident"|"dynamic"`), `dynamic`, lock-free `attached`, `tower_bytes` (`0` in dynamic mode), and `attach_bytes` (`B_attach` in dynamic mode, else `0`); `/props` also exposes `loaded`, `source`, and `encode_bytes`.
  - `GET /v1/models/load-preview[?model=<id>]` runs a read-only `ModelRegistry.previewLoadLocked` dry run reporting `fits`, `already_loaded`, `cede` donors, `unload` victims, refusal `reason` (`count_cap`/`memory_cap`), `pinned` blockers, `bounds`, and `caps` (404 for unknown `model`).

<a id="during-the-load"></a>
## During the launch model's load

- `/health` (`boot_gate.healthFor`): `503 {"status":"loading"}` during startup load, `200 {"status":"ok"}` once ready (headless boots return 200 immediately), `503 {"status":"error"}` on boot failure, or `503 {"status":"error","reason":"metal_queue_stalled"}` during a stalled Metal queue.
- Immediate routes during load: Web UI pages, `/v1/models` (launch row `"state":"loading"`), `/props` (no-model body + live memory), `/metrics*`, `/v1/settings`, `/v1/prefix-cache`, `/v1/models/load-preview`, `/v1/models/rescan`, and stored Responses routes.
- Waiting routes: generation, `/tokenize`, `/detokenize`, `count_tokens`, and `POST /v1/load-model` for the launch model wait in `ensureLoaded` and `boot_gate` until context is pinned (returning the load's named error on failure). Prefix-cache clear waits for the inference thread; `/v1/update` returns 409 `update_busy`. Guard: `tests/test_early_listener.sh`.

## Streaming

- **Stream == non-stream bytes**: streams withhold only leading content whitespace (`ContentStream`), trailing whitespace until more text arrives, and partial stop-sequence/UTF-8 tails (`stop_sequences.Gate`); no-tool content tails also hold tabs and carriage returns until part join or stream end, trimmed at closed thoughts and cut tool markup like the non-stream reply.
- **`reasoning_tokens`**: `completion_tokens_details.reasoning_tokens` / `output_tokens_details.reasoning_tokens` counts generated tokens backing delivered thought bodies (`think_tags.reasoningTokenCount`), never re-encoding via `tok.encode` (Chat streams include it under `stream_options.include_usage`).
- **Stop sequences (`stop_sequences.earliest` / `Gate`)**: cuts at the earliest match (shortest on tie) ahead of reasoning/tool paths, owning UTF-8 carry. Non-stream uses `EarlyStop` to cancel within one token, quiesces the slot (`Scheduler.quiesce`), and counts only delivered tokens (`finalizeStopped`).
- **Declined cut calls & terminators**: generation ending mid-tool-call emits `finish_details`/`stop_details: {"type":"tool_call_cut","name":"<tool>"}` ([server-tool-calling](server-tool-calling.md#the-pipeline)). Cancelled slots report `cancelled` (Chat/Completions), `end_turn` (Anthropic), or `completed` (Responses).
- **`stream_options.include_usage`**: emits one trailing chunk with `"choices": []` (`sendSSEUsageChunk`) carrying `usage` and server `timings`.
- **`return_progress: true`** (streaming Chat, Completions and Responses; 400 on Messages): emits `prompt_progress: {total, cache, processed, time_ms}` at 0%, per prefill chunk (at most every 250 ms), and 100%. On `/v1/responses` the object is a top-level field on `response.in_progress` events before the first output. Chat models advertise this extension as `responses_prompt_progress` in `/v1/models` capabilities.
- **TCP_NODELAY**: accepted HTTP connections disable Nagle, so small SSE/JSON frames are written immediately instead of waiting for ACKs.
- **Keepalives & stall timeout**: `beatStreamKeepalive` emits every 5 s of byte silence (`Conn.STREAM_KEEPALIVE_MS`): queue-wait comments (`: queued behind N request(s); running G of M tokens (~S s at R tok/s)`), SSE comments / Anthropic `ping`, or zero-delta tool-progress events while buffering a named call. `--timeout` enforces token-progress stall detection (`degenerate.StallClock`), ending with `finish_reason: "length"` and `finish_details`/`stop_details: {"type":"timeout"}`.
- **UTF-8 & clean EOF (`Conn.close`)**: all model bytes sanitize inside JSON escapers (`utf8_seq.utf8Next`). For close-delimited streams, `Conn.close` half-closes the write side and holds the socket (up to 5 min, peer close, or shutdown) to prevent macOS `FIN_WAIT_2` resets while slow clients drain (`tests/test_responses_streaming.sh`).

<a id="sampling-fields"></a>
## Sampling, seeds, and request fields

- **Single request-field table (`src/request_fields.zig`)**: `check` validates every field's type, range, and surface applicability before returning `Checked`, the sole reader of request bodies (null = absent; unknown keys ignored; booleans strictly `true`/`false`, lint `request-bool-read`).
- **Sampling order & ranges** (body > launch flag > model setting > `generation_config.json` > hardcoded):

  | Field | Surfaces | Range / contract |
  |---|---|---|
  | `temperature` | all | `0..2` (step 1: scales logits) |
  | `top_k` | all | `0..1000`, `0` = off (step 2, rank filter) |
  | `top_p` | all | `0..1`, `0` = greedy (step 3, f32 cumsum strictly above rank) |
  | `min_p` | chat, completions, responses | `0..1`, `0` = off (step 4, value ratio `>= min_p * top_p`; 400 on Messages) |
  | `repeat_penalty` / `repetition_penalty` | chat, completions, responses | `0..10`, `0` = off (`repeat_penalty` wins if both set) |
  | `presence_penalty`, `frequency_penalty` | chat, completions, responses | `-2..2` (subtracted once per seen ID / per occurrence in `seen_penalty`) |
  | `seed` | all | 64-bit integer (negative = unseeded; fresh key per draw via `sampler.seedKey`) |
  | `ignore_eos` | all | bool; `true` clears `eos_slice` to decode to `max_tokens` (stops & loop guard stay active; Completions skips `special: true` tokens) |
  | `logprobs`, `top_logprobs` | `logprobs`: completions (`0..20`); `top_logprobs`: none | `logprobs` refused on Chat unless `false`/null (not read on Messages/Responses); `top_logprobs` refused on Chat/Responses unless `0`/null (not read on Completions/Messages); Responses also refuses `include: ["message.output_text.logprobs"]` |
  | `typical_p`, `tfs_z` | all | Accepted only at `1` (not run) |
  | `top_a`, `mirostat`, `dry_multiplier`, `xtc_probability` | all | Accepted only at `0` (not run) |
  | `think_penalty` | all | Removed; accepted only at `0`/null, else 400 |
  | `logit_bias` | chat, completions | Removed; accepted only at `{}`/`[]`/null on Chat/Completions, else 400 (not read on Messages/Responses) |
  | `suffix`, `best_of`, `echo` | completions | `suffix` `""`/null only; `best_of` `1` only; `echo` `false` only |
  | `functions`, `function_call`, `grammar`, `guided_*` | none | Refused with 400 on every surface |
  | `store`, `service_tier`, `safety_identifier`, `metadata`, `prompt_cache_key` | carried / Responses | Type-checked; `service_tier` echoed on Responses |
  | `keep_tool_prefix` | Chat | Optional boolean, defaults to false. Retains [tool definitions](server-tool-calling.md#tool_choice) in the prompt with `tool_choice: "none"`. |
  | `cache_prompt` | all + Gemini | bool (`false` forces prefix-cache `.bypass`; combined with `X-Sushi-Prefix-Cache: read-write\|default\|on\|true\|read-only\|no-store\|bypass\|off\|false`, which is advertised in CORS and returns 400 on invalid or duplicate headers; inherited across Responses WebSocket turns) |

- <a id="sampled-draw"></a>**Cooler GPU draw (`src/sampler_draw.zig`)**: serial, DSpark, and MTP verify rows sample on GPU (`logit / temperature` → descending rank with lowest-ID tie-break → top-k → nucleus → min-p → argmax `value + Gumbel(key, id)` using per-request root + position; masked specials/padding and `--ban-script cjk` IDs sit at `-inf`) — in one kernel for batched or small-vocab draws, and an equivalent fixed 5-kernel 64-TG parallel `SD1` pipeline when `rows == 1 && vocab >= 4096`. Joined multi-request draws pass per-row keys (`sampler.sampleRowsLazy`).
- **Penalties & timing**: active penalties run on the synchronous serial path (`samplesSync`: disables DFlash/drafter/batched ticks; MTP verify rows carry penalties). `timings.prompt_ms` measures prefill compute only (excluding interleaved decode ticks and prefix-cache restore `Slot.restore_ns`); `PrefillJob.finish` syncs tail logits before decode when needed.

## Reasoning effort and budgets

- **Vocabulary**: `off`, `on`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` (`none` = `off`). Request thinking opt-ins: `reasoning_effort` (Chat top-level, `reasoning.effort`, or `chat_template_kwargs.reasoning_effort`; refused on Messages/Responses in favor of `output_config.effort`/`reasoning.effort`), `enable_thinking` (Chat/Responses top-level or `chat_template_kwargs.enable_thinking`), `thinking` (Anthropic `{type, budget_tokens}` on Messages; `bool`, `"enabled"|"disabled"|"adaptive"`, or `{type?, enabled?, budget_tokens?}` on Chat/Responses), `reasoning` (`{effort?, enabled?, summary?}` on Chat/Responses), or `reasoning_budget_tokens` / `thinking.budget_tokens`. Non-word effort values return 400 (`request_policy.nonWordEffort`).
- **Built-in effort tables (`src/<arch>/<arch>_chat.zig`, `src/effort.zig`)**:

  | Family (`effort:<family>`) | Offered words (built-in) | Default | Template `sends` | Caps / folds / notes |
  |---|---|---|---|---|
  | `qwen4_exp` (Qwen3.8FN) | `off`, `low`, `medium`, `xhigh` | `medium` | `low\|medium\|xhigh` | Caps: `low` 2048, `medium` 8192; folds: `high`/`max` → `xhigh`. Under an `off` default (`--think off` or file), silent requests and bare `enable_thinking: true` stay off unless an effort word or budget is passed (`holdOffDefault`). |
  | `qwen4_moe` (Qwen4) | `off`, `low`, `high`, `xhigh` | `high` | `low\|high\|xhigh` | Uncapped; folds: `medium` → `high`, `max` → `xhigh`. |
  | `deepseek_v41` (DeepSeek) | `off`, `low`, `medium`, `high`, `xhigh`, `max` | `high` | Scale `1..100` (`50,62,75,87,100`) | Uncapped; 50/75/100 map to encoder words (`chat.scaleEffortFor`). |
  | `mistral5` (Mistral 5) | `low`, `high`, `max` | `high` | `low\|high\|max` | Uncapped; `off` cannot be offered (400); no built-in folds (`medium`/`xhigh` refused unless configured with `offered: true` + valid `sends`). |

- **Folds**: built-in folds serve at their target, log `[effort]`, and return `X-Sushi-Effort-Notice` + `effort_notice` (unless an operator sets `offered` explicitly on that row). Unoffered `off` refuses all disable spellings (`thinkingOffRefused`). Effort resolves statelessly per turn; `TokenizeCache` keys on both `enable_thinking` and `reasoning_effort`.
- **Decode-time reasoning budget (`request_arm.armThinkBound`, `scheduler.thinkBoundTick`)**: precedence is explicit request budget > served effort arm cap (omitted effort takes default word's cap; `--think` > file default > built-in). At the budget, commits early-stop line + atomic closer + `chat.answerSeparator` in one forward (`commitForcedTokens`), checked on plain batched ticks too (`tests/test_reasoning_budget_stream.sh`).
- **`preserve_thinking`** (Qwen): `chat_template_kwargs.preserve_thinking` > `--preserve-thinking` > `model-settings.json` > template default.

<a id="effort-tables"></a>
### Effort tables API (`model-settings.json` & `/v1/settings`)

- Stored under `"effort:<family>"` (`qwen4_exp`, `qwen4_moe`, `deepseek_v41`, `mistral5`) holding `default` and per-word diffs `{offered, sends, cap}` (`effort.normalize` strips defaults). `off` refuses `sends`/`cap`; unofferable `off` refuses `offered: true`; `default` must stay offered; under `--think`, the flag's word cannot be unoffered.
- Saves validate atomically under `model_settings.lockWrites` (400 on error) and publish live via spinlocked `effort.publish` (no reload needed; startup parses leniently, logging skipped invalid fields).
- `GET /v1/settings` exposes `effort: {applies, families}` with `sends` spec, `off_offerable`, `default`, and six `rows` (`builtin`, `file`, `value`). `POST /v1/settings` accepts `{"effort":{"<family>": null | {"default": word|null, "<word>": row|null}}}` (unknown family returns 400 `unknown_setting`; `tests/test_effort_table.sh`).

## Constrained JSON

- Code: `src/text/json_schema.zig`, `src/text/json_grammar.zig`, `src/text/token_mask.zig`, `src/text/regex.zig`, `src/reasoning_protocol.zig`, `src/text/row_grammar.zig`.
- `reasoning_protocol.Delivery` owns the payload offset across all surfaces; `schemaMasksThinking` unifies thinking policy; tools present (unless `tool_choice: "none"`) disable grammar enforcement (explicit `strict: true` beside tools returns 400).
- `json_schema.parseExplained` rejects unsatisfiable schemas (root `false`, contradictory bounds, etc.) and flags relaxed constructs (unresolved `$ref`) in `Schema.relaxed` — `strict: true` (and Anthropic `output_config.format`) returns 400 on either, while non-strict falls back to prompt instructions (`[grammar]`). Schema nesting caps at `json_schema.max_schema_depth` (64); regex `pattern` caps at 1,000 repeats and 32,768 NFA states.
- `token_mask.buildMask` avoids full-vocab scans; grammar allows `MAX_FREE_WS` (16) inside values and none outside the root. DSpark verifies rows under per-row masks (`row_grammar.zig`).

## Security limits and observability

- **HTTP & JSON limits**:
  - Request head cap: `MAX_HEAD_BYTES` = 16 KiB (431 in route envelope).
  - Request body & WS message cap: `server.max_request_mb` (1–1024 MiB, default 128 MiB; live-updated without restart; 413 / WS 1009 naming the setting). `ByteBudget` caps zero-payload framing (chunk extensions, trailers, empty fragments) at 8 KiB.
  - Strict RFC 9112 head parsing (`http_head.check`): rejects bare CR/LF, folded headers, whitespace before `:`, conflicting `Content-Length`, `Transfer-Encoding` + `Content-Length`, or non-chunked TE (400/501). Answers `Expect: 100-continue` (other expectations 417). One request per connection (`Connection: close`, 250 ms linger).
  - Timeouts: `REQUEST_READ_LIMIT_MS` = 30 s (head, body, and in-progress WS frames), `SEND_LIMIT_MS` = 30 s (`SocketWriter`), `UNLOAD_DRAIN_MS` = 30 s (`POST /v1/unload-model` → 409 `model_busy`).
  - JSON nesting cap: `chat.max_json_nesting` = 256 (HTTP & WS).
- **Metrics (`/metrics`, `/metrics.json`, `POST /metrics/enable`)**:
  - Enabled by default (`--no-metrics` opts out; `POST /metrics/enable` turns on at runtime idempotently with 200 `{"metrics":true,"already_enabled":bool}`; feeds return 503 while off).
  - Sampler thread ticks every 2 s while active (+ 10 s cooldown) or scraped within 15 s, parking at 0 wakeups/s when idle; stale scrapes refresh synchronously.
  - **History ring (`metrics_history.process`)**: 1,800 samples (1 h, 64 B each). `GET /metrics.json?since=<ms>` appends `"history":{interval_ms,capacity,started_ms,fields,samples}` (`fields`: `t_ms`, `gen_tokens`, `prefill_tokens`, `running`, `waiting`, `prefilling`, `batched`, `gpu_pct`, `memory_mb`, `gpu_active`, `gpu_cache`, `gpu_mhz`, `eff_bw_mbps`, `ssd_read_mbps`) and `"requests":[...]` (fixed 128-row ring in `request_log.zig`: `request_id`, `model`, `t_ms`, `prompt_tokens`, `cached_tokens`, `prefill_seconds`, `generated_tokens`, `decode_seconds`, `outcome`, optional `spec`).
  - **Effective memory bandwidth (`src/metrics.zig`, `src/scheduler/decode_tick.zig`, `src/mtp_tick.zig`, `src/server.zig`)**: per-forward estimated active weights + KV read (accumulating each serial and joined/speculative forward's effective rows once against its own model, calibrating mixed-rate STQ/EXL3 and `pair1_w12` experts to `bytes_on_disk`/`bytes_resident`, not hardware DRAM counters). Exposes counters `decode_steps_total`, `decode_step_bytes_total`, `decode_step_ns_total` and gauges `decode_eff_bw_mbps` (live window `Δbytes / Δns` in SI MB/s, `0` when idle), `soc_peak_mem_bw_gbps` (Apple Silicon M1–M5 peak lookup, `0` if unknown), and `ssd_read_mbps` (`SsdRateTracker`, suppressing load/reload spikes); Prometheus exports `sushi:decode_steps_total`, `sushi:decode_step_bytes_total`, `sushi:decode_step_ns_total`, `sushi:decode_eff_bw_mbps`, `sushi:soc_peak_mem_bw_gbps`, `sushi:ssd_read_mbps`.
  - <a id="gpu-clock"></a>**GPU clock (`gpu_clock_live.zig`, no sudo)**: IOReport P-state residency deltas weighted by `pmgr` `voltage-states9` frequencies → `gpu_clock_mhz` / `gpu_clock_max_mhz` (Prometheus `sushi:gpu_clock_*`).
  - **Request outcomes**: counted exactly once per slot (`Slot.metrics_recorded`, `recordSlotEnd`/`recordSlotCleanup`; continued thoughts merge into head's row). Histograms cover latencies up to 300 s and token counts up to 1,048,576.

<a id="single-truth-gauges"></a>
- **Queue gauges**: read in one `queue_mu` hold (`Scheduler.phaseCounts` → `Metrics.setPhases`): `requests_waiting`, `requests_prefilling`, `requests_decoding`, and `requests_running = prefilling + decoding`. `batched_group_size` publishes the widest joined forward per decode tick (`noteJoinedForward`).
- **Sessions**: `/metrics.json` `sessions` lists up to 32 live (`prefill`/`decode`) rows (`model`, `request_id`, `phase`, `prefill` progress object, `context_tokens`, `context_length`, `cached_tokens`, `generated_tokens`, `max_tokens`, `elapsed_seconds`, `state_bytes`) followed by up to 32 `cached` hot-cache rows (deduplicated against live restores).

<a id="speculative-and-tier-counters"></a>
- **Write, tier, token-cache, and speculative counters** (collected from process start; 503 while metrics off):
  - `prefix_cache_writes`: `{written_bytes, stored_bytes, failed_bytes}` by kind (`kv|ssm|qsa|spec|ring|meta`).
  - `prefix_cache_tiers`: `{hits:{hot,held,ssd}, evictions, evicted_bytes, hot_bytes}`.
  - `token_cache`: `{bytes, hits, misses, evictions}` across loaded models' `segment_cache`s.
  - `speculative`: `{mtp, dflash, dspark, dfly2}` with `requests`, `rounds`, `drafted`, `accepted`, `plain_rounds`, and `rows` (DSpark/DFly2).

<a id="expert-stream-counters"></a>
- **Expert-stream counters (`src/expert_stats.zig`)**: `/metrics.json` `expert_stream`: `{engines, cache_bytes, forwards, forward_ns, routes, hits, fill_bytes, fill_ns, ssd_read_bytes}` (Prometheus `sushi:expert_stream_*`).
- **`/props`**:
  - `memory`: `total_bytes` (`hw.memsize`), `active_bytes`, `peak_bytes` (`Ledger.peak` on ledger loads), `kv_cache_bytes`, `process_active_bytes`, `process_peak_bytes`, `process_metal_bytes`, `ledger`, `max_safe_context` (same builder with or without a model).
  - `settings`: `engine` (`sushi-cooler`), `drafter` (`dspark|none`), `mtp`, `loop` (`supported`, `exit_supported`, `baked_available`, `active`, `depth`, `trained_passes`, `cd_omega`, `cd_ref`, `exit_cos`, `source`), `prefix_cache` (`ram_enabled`, `mem_bytes`, `disk_bytes`, `disk_used_bytes`, `disk_entries`, `disk_written_bytes`, `volume`), `prefill_decode_share`, `max_concurrent` (1..64), `max_kv_tokens`, `reserved_tokens`, and optional `memory_budget_gb` / `weight_budget_gb` when active.
  - Also exposes `total_slots`, `template_fallbacks`, `update`, and adaptive peer metadata (`server_version`, `pack_identity`, `settings_key`, `cache_transfer`).

<a id="ssd-prefix-cache-and-settings-v1prefix-cache-v1settings"></a>
## Admin, settings, prefix cache, downloads, and board APIs

All routes below enforce `--admin-key` (unconditionally, including loopback) or `--api-key` (when `--admin-key` is unset) and same-origin (`CrossOriginGuard.always`).

- **`GET /v1/prefix-cache` & `POST /v1/prefix-cache/clear` (`src/prefix_cache_admin.zig`)**:
  - `GET` lists `{root, volume, total_bytes, total_logical_bytes, total_kvp_bytes, namespaces:[{id, bytes, logical_bytes, kvp_bytes, entries, newest_mtime, model, stale, held_by_other_process, tier}]}` under `SUSHI_PREFIX_CACHE_DIR` / `~/.sushi/kv-cache` (`bytes`/`total_bytes` report physical footprint — matching `tier.used_bytes` for loaded models — while `logical_bytes`/`total_logical_bytes` retain the logical entry sum).
  - `POST /v1/prefix-cache/clear` accepts `scope: "model"` (requires `"model": id`; clears SSD tier, RAM `HotPrefixCache`, arch-owned parked seats, and `VisionEmbCache` on the inference thread, trims the engine pool when clearing RAM, and syncs `Line.parked`/`Line.parked_host`; 409 `model_busy` while requests or pinned `.kvp` restores hold it), `"namespace"` (requires 16-hex `id`; 409 `namespace_in_use` if owned), `"stale"`, `"kvp"`, or `"all"` (clears all loaded models with SSD, RAM, parked-seat, or vision caches plus stale namespaces unless `tier: "ram"`). Optional `"tier": "all" | "ram" | "ssd"` (default `"all"`; non-string/unknown or `"ram"` on SSD-only scopes `namespace`/`stale`/`kvp` returns 400) targets RAM+parked+vision, SSD, or both independently. Response includes `"tier"` and additive `ram_freed_bytes`/`vision_freed_bytes` alongside `freed_bytes`/`model_freed_bytes`. Never follows symlinks outside root (`tests/test_prefix_cache_admin.sh`).
- **`GET` / `POST /v1/settings` (`src/settings_api.zig`, `src/settings_schema.zig`)**:
  - `GET` returns `server` (all `settings_schema.server_keys` + `board` keys with `file`, `flag`, `source`, `locked`, `applies`, plus `gpu_limit` sysctl inspector), `model_keys` metadata (including `memory_budget_gb` and `weight_budget_gb`, both `0.1..512.0` with 1 decimal place, plus legacy whole-GiB alias `ssd_budget_gb`), per-model rows (`keys`, `settings`, `limits`, `defaults`, `loaded_with`, `rope`, `loop`, `kv_offload`, `streaming_plan`), and `effort` tables.
  - `models[].streaming_plan` (`StreamingPlanView`, `null` for unloaded or non-streamed models): `{resident, slots_per_layer, total_experts, weights_cache_bytes, expert_cache_bytes, serving_bytes, total_budget_bytes, prefill_chunk, context_tokens}`. On tail-aliasing sole-owner static ledgers (`open_sole_arena`), `weights_cache_bytes` credits `expert_cache_bytes -| snap.of(.slots)` so aliased expert slabs are shown with weights/cache rather than serving headroom.
  - `POST` accepts `{"server":{...}}`, `{"model":id,"set":{...}}`, and/or `{"effort":{...}}` (`null` removes key). Validates all keys before atomic temp+rename write: rejects combining `weight_budget_gb` with `ssd_budget_gb`, and rejects `weight_budget_gb` (or `ssd_budget_gb`) `> memory_budget_gb` across both file edits and active launch locks before touching disk. Live-applied without reload: `effort`, `max_request_mb`, `download_connections` (new/queued downloads), `wired_margin_gib`, `update_check`, `pack_update_check`, `continue_after_thought`, `server.board.*`, `hf_cache` (rescans), `models_dir` (rescans), `skip_mem_preflight` (next load), positive `prefix_cache_disk_gb` resizes on running tiers (and re-arms declined tiers), and `prefix_cache_mem_gb` (syncs trunk `prefix_cache` state via `prefix_attach.syncTrunkRam` while keeping RAM snapshots inactive under SSD-only KV offload `kvp_required`). Unknown/invalid keys return 400 `unknown_setting`/`invalid_setting`.
- **`/v1/downloads`, `/v1/downloads/cancel`, `/v1/downloads/settings` (`src/downloads.zig`, `src/download_progress.zig`)**:
  - `GET /v1/downloads[?refresh=1|?background=1]` returns `{ram_bytes, ram_gb, update_check, dest, catalog, refreshing, packs, jobs}` combining `cli.aliases` and public `beamster/*-Sushi-*` repos (background refresh every 10 min, 1 min offline).
  - `POST /v1/downloads {"repo":"beamster/<repo>"}` queues one download at a time (`202`; remote peers refused 403 without `--api-key`/`--admin-key`; 409 `model_loaded` if updating a loaded pack; 409 `pack_downloading` if loading a downloading/incomplete pack; 507 `insufficient_storage` if free space would drop below 5% / 4 GiB reserve). `POST /v1/downloads/cancel {"repo":...}` SIGTERMs active `curl` while keeping partials (409 `download_finishing` if already registering). `POST /v1/downloads/settings` updates `download_connections` (1–16). Guards: `tests/test_downloads.sh`, `tests/test_webui_downloads.cjs`.
- **Model delete, loop adapters, and slot cancel**:
  - `POST /v1/models/delete {"model": id}`: loopback/key-gated; enforces origin/HF-cache/models-root guards before unloading and deleting a downloaded pack.
  - `POST /v1/models/loop/download` & `POST /v1/models/loop/check` (`src/loop_download.zig`): downloads/verifies/updates official `<model-dir>/loop/` adapters atomically (blocked for read-only HF cache packs).
  - `POST /v1/slots/cancel {"id": <request_id>}`: cancels a pending/prefilling/decoding slot at the next chunk/token boundary (200 `{"ok":true}`, 400 invalid payload, 404 not found).
- **MCP Board & worker fleet (`/api/board/*`)**: loopback-only unless `--api-key`/`--admin-key` is configured (`boardRemoteRefused`), serving message board operations (`messages`, `wait`, `post`, `clear`, `namer/suggest`) and native/external worker lifecycle (`workers`, `spawn`, `compact`, `pause`, `resume`, `abort`, `abort-all`, `delete`, `max-turns`, `{id}/log`, `external/{register,<id>,<id>/heartbeat}`).

<a id="chat-page-get--get-chat-get-dashboard-get-models-get-settings-get-downloads"></a>
## Web UI (`GET /`, `/chat`, `/dashboard`, `/models`, `/settings`, `/downloads`, `/board`)

Design tokens, tooltip rules, settings cards, and chart config mode live in [server-webui](server-webui.md).

- **Single self-contained HTML page** (`src/webui/` → `build/webui_gen.zig` → `src/webui.zig`, `< 5 MiB`, `tests/test_webui.sh`), open without `--api-key` on `GET`/`HEAD` (405 on other methods before model resolution). The UI sends same-origin cookies for forwarding proxies and uses `Authorization: Bearer` for Sushi keys. Requests marked `X-Requested-With: XMLHttpRequest` receive a Bearer instead of Basic challenge on 401 so the UI can prompt for the key itself.
- **5-view shell**: `/` lands on **Dashboard**; top bar navigates **Dashboard | Chat | Models | Settings | Board** via `history.pushState` without detaching Chat (preserving active streams and scroll). `modelStore` is the single `/v1/models` poller (paused when tab is hidden).
- **Dashboard**: polls `/metrics.json?since=<ms>`, `/v1/models`, and `/props` (≥2 s cadence; offers **Turn on live statistics** → `POST /metrics/enable` on 503; detects restarts via `history.started_ms`). **Compact** vs **Advanced** toggle (`localStorage` `sushi-ui-mode`) shows 4 vs 11 charts across 4 domains (`prefill`, `decode`, `gpu`, `memory`, `bandwidth`, `requests`, `latency`, `cachereuse`, `length`, `specaccept`, `experts`), with live Sessions table and **Cancel** (`POST /v1/slots/cancel`).
- **Chat**: talks strictly to `/v1/models`, streamed `/v1/chat/completions` (`include_usage: true`), and `/props?model=<id>` (SSD cache meter). Conversations persist in `localStorage` (images stay in memory only). Interrupted replies retain partial output with **Retry**. SVG code blocks render on explicit click through bundled DOMPurify 3.4.16 (`src/webui/DOMPurify.LICENSE`) into an isolated `<img>`.
- **Web UI research tools (`POST /v1/tools`, `src/web_tools.zig`)**: loopback bind + loopback peer + own `Origin` + admin auth. Supports listing (`{"vision":bool}`), folder browsing (`{"browse":true}`, up to 1,000 non-secret subfolders), and single-call execution (`name`, `arguments`, `vision`, `directory`, `write`). Browser gates every call behind **Allow / Allow always (session) / Deny** (8 rounds max); **Edit** chip enables `write_file`/`edit_file` per chat; outbound `fetch_url`/`view_image` to non-allowlisted hosts after local file reads always prompt per call. Markdown image previews route through public-address-checked `view_image` (2 MiB limit, 32-entry cache).
- Guards: `tests/test_webui.sh`, `tests/test_webui_*.cjs` (including `tests/test_webui_render.cjs` for browser Markdown/SVG checks).

## Self-update (`POST /v1/update`, `/props.update`)

- `/props.update`: `{current, latest, available, checked_at, url, error, command}` (`command` is `"brew upgrade sushi"` on Homebrew installs, else `null`).
- `update.guard` checks in order: non-loopback bind (403) → non-loopback peer (403) → missing key even on loopback when `--api-key`/`--admin-key` is set (401) → missing/foreign `Origin` (403) → active request or load in flight (409 `update_busy`) → non-replaceable install such as Homebrew/source/app bundle/unwritable (409) → no newer release (409). Accepted requests return `202 {"status":"updating","from","to"}` and trigger [in-place restart](server-lifecycle.md#self-update).

## Agent launcher (`sushi launch <agent>`)

`src/launch.zig` queries `/v1/models`, writes isolated configs under `~/.sushi/<agent>/` (leaving users' global configs untouched unless `--persist` is passed on OpenCode), and launches with `resolveLaunchKey` (explicit > server key > `SUSHI_API_KEY` > placeholder `"sushi"`). All IDs/URLs are shell/JSON/TOML/YAML-escaped. Context floors warn below 64k (`claude`), 32k (`opencode`), or 16k (others).

| Agent | Key integration details |
|---|---|
| `claude` | Sets `ANTHROPIC_BASE_URL`, `ANTHROPIC_DEFAULT_*_MODEL=sushi`, raised stream watchdogs & 10-min timeout, disables non-stream fallback. |
| `pi` | Writes `settings.json` (`budgetForContext`: output `ctx/2`, compaction reserve `min(ctx/4, 20000)`) and per-model `thinkingLevelMap` (`piEffortFor` → `reasoning_effort`). |
| `omp` | Maps `off` via `enable_thinking: false`, `whenThinking` → `reasoning_effort`, `requiresEffort: false`, `compat.streamIdleTimeoutMs: 0`. |
| `opencode` | Picks newest `opencode` on `PATH`, probes `--standalone`, emits `variants` per graded effort word, validates `--think <word>`, supports `--persist` backup/merge (`src/opencode_persist.zig`, `tests/test_opencode_settings.py`). |
| `codex` / `chatgpt` | Keyless; sets `web_search = "disabled"` and writes `~/.sushi/codex/model-instructions.md` from `src/assets/codex_model_instructions.md` matching declared tools. |
| `dsh` | Writes `~/.sushi/dsh/patch.yml` (`openai-completions`, `maxTokens` = `min(ctx/2, 256000)`) and runs `dsh --profile web --patch ...` (`tests/test_dsh_launch.py`). |
| `zcode` | Writes `~/.sushi/zcode/provider_config.json` (`src/zcode_launch.zig`, output `clamp(ctx/2, 1024, 65536)`, `tests/test_zcode_launch.py`). |
| `grok` | Writes `~/.sushi/grok/config.toml` (`GROK_HOME`, `chat_completions`, `auto_compact_threshold_percent` ≥ 50). |
| `agy` | Writes `~/.sushi/agy/settings.json` (`modelProvider: "gemini"`) and launches `agy` with `GOOGLE_GEMINI_BASE_URL` (no `/v1`) and `GEMINI_API_KEY` (`--think` → `--effort`). |
| `hermes` | Writes isolated Hermes config targeting `/v1`. |

## `sushi run` research tools (client-side)

- Off by default (`--tool on|off`, `/tool on|off`, `/edit on|off` for writes). Loop runs up to 8 tool rounds (`cli.runToolTurn`), then nudges and makes one final tool-free request (`src/repl_tools.zig`).
- Tools: `web_search` (DuckDuckGo HTML, top 8), `fetch_url` (GET, ≤5 redirects, 10 s, 2 MiB, HTML → ≤20k chars), `read_file` (≤256 KiB), `list_dir`, `search_files` (≤100 hits), `view_image` (vision models only), plus `write_file`/`edit_file` (atomic temp+rename via `replaceFileBytes`, preserving permissions, ≤256 KiB, gated by `/edit on`).
- Security: realpath confinement to start folder or `/cd <folder>` (rejecting `..`, escaping symlinks, hidden/secret names like `.env*`, `*.pem`, `*.key`, `id_*`, `.ssh`, `.aws`, `.gnupg`; user `/image <path>` permits absolute/`~` paths while blocking secrets/hidden files); SSRF public-IP validation on every resolved IP and `getpeername` across redirects; once any file tool runs, outbound `fetch_url`/`view_image` to non-allowlisted hosts prompts `y/N`; all terminal output strips ANSI/C0/C1 via `TermFilter`; raw tty line editor (`src/repl_input.zig`) bypasses macOS's 1024-byte `ICANON` cap; SSE reader scales up to 16 MiB and forwards `--api-key`/`SUSHI_API_KEY`.

## Adaptive Cooler, internal mode, and ablation endpoints

- **Cache transfer (`src/cache_transfer.zig`, `src/cache_rdma.zig`)**: behind a dedicated transfer bearer key (404 when disabled). Routers inspect `server_version`, `pack_identity`, `settings_key`, and `cache_transfer` on `GET /props` and correlate sessions with `X-Session-Key`. `POST /v1/cache/import` accepts length-framed `SUSHICACHE01` binary payloads; `POST /v1/cache/export` accepts `{"session_key":...}`; `/v1/cache/rdma/*` implements `uc_ring_v1` (`info`, `offer`, `accept`, `pull`, offer cleanup, quiesce). Unloading/evicting the default adaptive model archives parked Cooler sessions to an unlinked SSD temp file (up to 4 GiB) while keeping `pack_identity: null` on `/props` until reloaded.
- **Internal mode (`src/internal_mode.zig`)**: behind a dedicated internal bearer key (404 when disabled). `GET /v1/internal/mode` and `/v1/internal/health` report state (`idle`, `draining`, `forming`, `formed`, `releasing`, `released`, `aborting`, `aborted`); `POST /v1/internal/{drain,form,tp4,join,tp1,abort}` drives layout transitions. Generation returns 503 while admission is closed.
- **Directional ablation (`src/ablation.zig`)**: on DeepSeek-V4.1, Chat and Completions accept `"ablation":{"profile":"<name>","strength":<f>}` with `X-Ablation-Key` (`--ablation-profiles`, `--ablation-key-file`). Responses echo profile, strength, and hash in `X-Ablation`; strength `0` shares plain KV state. Passing `ablation` to Responses, Anthropic, or Ollama routes returns 400.
