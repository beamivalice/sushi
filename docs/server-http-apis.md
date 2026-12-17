# Server: HTTP APIs, streaming, sampling and constrained output

What each HTTP surface promises its clients: the OpenAI chat/completions/Responses, Anthropic Messages, and Gemini contracts,
streaming and usage chunks, seeds and sampling, reasoning budgets and constrained JSON, plus the agent
launcher. Read this before touching `src/server.zig`, `src/http.zig`, `src/http_conn.zig`, `src/request_fields.zig`, `src/request_parse.zig`, `src/request_arm.zig`, `src/request_policy.zig`, `src/request_media.zig`, `src/request_admission.zig`, `src/web_tools.zig`, `src/chat_completions.zig`, `src/anthropic.zig`, `src/responses_api.zig`, `src/completions.zig`, `src/gemini.zig`, `src/gemini_api.zig`, `src/generation_stream.zig`, `src/responses.zig`, `src/launch.zig` or the sampler.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [server-tool-calling](server-tool-calling.md),
[server-lifecycle](server-lifecycle.md), [engine-mtp](engine-mtp.md).

## Surfaces

- OpenAI completion and Anthropic message IDs are opaque and process-unique even when the wall clock repeats or
  moves backwards; all OpenAI SSE chunks of one response keep the same ID.
- **OpenAI chat/completions + Responses**: usage ALWAYS carries `prompt_tokens_details.cached_tokens`; on `/v1/chat/completions`
  and `/v1/completions`, stream and non-stream alike, the object is `generation_stream.formatChatUsage`'s, never written
  by hand in a surface; thinking
  opt-ins = `reasoning_effort` (top-level, else `chat_template_kwargs.reasoning_effort` on `/v1/chat/completions`;
  refused on `/v1/messages` and `/v1/responses` pointing to `output_config.effort` / `reasoning.effort`) OR
  `enable_thinking` (top-level, else vLLM's `chat_template_kwargs.enable_thinking`;
  `reasoning_budget_tokens` outranks); a request naming neither takes the arch default (`defaultEnableThinking`);
  on Responses a `reasoning` object decides alone, and without one the same rule applies; `n>1` 400s.
- **Effort vocabulary** `off on minimal low medium high xhigh max` (`none` = off; `minimal` keeps the legacy 1024
  budget on inherited arches). Qwen, DeepSeek, GLM and Hy4-Flash each serve a **thinking-effort table** (`effort.Table`): one row
  per word (`off low medium high xhigh max`) with `offered`, `sends` (what the template's `reasoning_effort`
  receives) and `cap` (thinking tokens; null = no cap), plus a default word. The built-in tables
  (`effort.builtin`) are the engine's own; `model-settings.json` holds only the fields an operator changed and the
  merge is field by field (`effort.merge`; [Effort tables](#effort-tables)). Every request resolves its word against
  the served table once (`effort.servedArms` → `effort.resolve`; a request reads every family's table in one
  `effort.snapshot` and resolves word, default, cap and refusal text against it) on chat, Responses, Anthropic, `--think` and the
  REPL's `/think` alike; the arm's `sends` is what the render passes (`ReasoningEffort.sends`,
  `model.defaultTemplateEffort`), its cap the decode-time bound. Because effort resolves statelessly per request
  (including mid-conversation turns and `/v1/responses` `previous_response_id` chains) and `TokenizeCache` keys on
  both `enable_thinking` and `reasoning_effort`, switching effort on a later turn renders the new leading system-turn
  effort header and safely re-prefills without stale prefix-cache reuse; steady-effort turns reuse the prefix cache at
  every effort level (except `thinking = off` under armed `LoopCD-Hidden` on Qwen4/DeepSeek, which isolates non-thinking
  slots from LoopCD-extrapolated KV). A word the table does not offer is refused with the
  accepted list, and so is an effort field that holds no word (a number such as 40, on `reasoning_effort`,
  `chat_template_kwargs.reasoning_effort`, `reasoning.effort` or `output_config.effort`; `request_policy.nonWordEffort`); null reads as absent. An unoffered `off` refuses every way a request turns thinking off (`enable_thinking: false`,
  `chat_template_kwargs`, Anthropic `thinking: disabled`) with the same 400, as GLM's off always is
  (`request_policy.thinkingOffRefused`); a model that thinks off by its own default still serves a silent request. **Folds** are a row state of the built-in tables only: Qwen `high` and `max` → `xhigh`, GLM `medium`
  → `high` and `xhigh` → `max` (each word the family has no level for uses the nearest one). A fold is served at its
  target, logs `[effort]` and rides back as `X-Sushi-Effort-Notice` plus `effort_notice` (not in the answer text); a
  fold whose target is not offered is refused. A row the file sets `offered` on is no longer a fold: true serves the
  word as itself (its own `sends` and `cap`, no notice: a mapping, not a re-route), false refuses it. No other word
  folds. MiMo's silent on-fold is unchanged (it has no table).
- Each built-in table below is its arch's (`effort` in `src/<arch>/<arch>_chat.zig`); `effort.zig` holds the machinery
  (merge, parse, resolve, the served store) and the section names (`effort.Family`) the settings file keys them by.
- qwen4_exp (built-in): off, low (2048), medium (8192), xhigh (uncapped); the template reads the word (`sends` takes
  low|medium|xhigh, which the template accepts); `high` and `max` fold to `xhigh`; `minimal` still 400.
- deepseek_v41 (built-in): off, low 50, medium 62, high 75, xhigh 87, max 100 on the encoder's 1-100 scale (`sends`
  takes any whole number 1-100; 50, 75 and 100 reach the encoder as its own words, `chat.scaleEffortFor`); no caps.
- glm5_next (built-in): low, high, max (uncapped, a prompt instruction; `sends` takes low|high|max); `medium` folds to
  `high` and `xhigh` to `max`; off can never be offered (the template has no thinking-off switch).
- hy_v4_flash (built-in): off (the template's `no_think`), low and medium at `high`
  under 2048 and 16384, high, and xhigh and max at `max` (`default = .high`; aliases `minimal` → `low` and `on` → `high`). The template reads the word; a row that sends it another
  level's word (low and medium) keeps its cap where a template-read word otherwise drops it, since the cap is all that
  tells those levels from high (`reasoningEffortFromWord`). The template's literal `no_think` makes `chat.templateSettings`
  pass the arm's word through (`asks.noThinkWord`). Its preserve switch is spelled `preserved_thinking`; the same
  `--preserve-thinking` / `preserve_thinking` setting reaches it under that name (`Settings.preserved_thinking`), and
  unset leaves the template's own default (preserve when the request has tools).
- mimo_v2 advertises off, on: its template has only on/off, so every thinking word (`minimal` through `max`) is on,
  uncapped, and off/none is off.
- `/v1/models` rows, loaded or not, are read from the served table on every call: `reasoning_efforts` (the offered
  words; folds are not listed), `default_reasoning_effort`, the word a request naming none runs at
  (`model.defaultReasoningEffort`: `--think`, else the table's default word, else off/on per `defaultEnableThinking`),
  `reasoning_effort_budgets`, the thinking-token cap of each capped word (built-in: Qwen `low` 2048, `medium` 8192;
  Hy4-Flash `low` 2048, `medium` 16384; `{}` for MiMo, GLM and DeepSeek), and `reasoning_effort_values`, the template value of each offered thinking word
  (a word for Qwen, GLM and Hy4-Flash, a number for DeepSeek: `{"low":50,"medium":62,...}`; `{}` for MiMo).
- CLI `--think X` requires an explicit effort word and is checked against the `--model` model only; a model loaded on demand takes X by the same rule (MiMo:
  any X but off is on) or, lacking it, keeps its own default. It never fails a load.
- **Qwen thinks at medium by default** (owner decision): a request naming no thinking field (no `enable_thinking`,
  `reasoning_effort`, Anthropic `thinking` or Responses `reasoning`, as `sushi run` sends none) runs with thinking on
  at the table's default word, built-in `medium` and its 8192-token cap (`model.tableDefaultArm`, read by
  `defaultEnableThinking`, `defaultEffortWord`, `defaultTemplateEffort` and `defaultThinkBudget`). Precedence: the
  request's own fields, then `--think`, then the
  table's default word (the file's, else the built-in one); a checkpoint whose `generation_config.json` declares
  `enable_thinking` false stays off unless the file names a default word (the operator outranks the checkpoint, as a
  flag does). A file default of `off` makes a silent request think off. Qwen under an `off` default (`--think off` or
  the table's) stays off for a request naming no effort word, its `enable_thinking: true` or Anthropic `enabled`
  included; an effort word, or a budget (`reasoning_budget_tokens`, `budget_tokens`), still turns it on, a budget alone
  at low (`request_policy.holdOffDefault`, on chat, Anthropic and Responses alike). Explicit thinking off stays off. MiMo and GLM keep their defaults. A thinking
  request on another arch that names NO effort gets no server budget: Qwen3.8's template renders an absent word as
  low (`chat.ladderEffortFor`), whose preamble shortens the thought without truncating it. `/v1/responses`:
  `sequence_number` on every event, stateful via
  `ResponseStore` (128-bit CSPRNG hex IDs `resp_<32 hex>`, bounded LRU by both 256 entries and 64 MiB resident bytes;
  per-WebSocket `WsLocalCache` bounded by 64 entries and 16 MiB), WS via Upgrade (`GET /v1/responses` without
  `Upgrade: websocket` is rejected with `426 Upgrade Required` before any model route/load). `/v1/responses/{id}` and
  `/v1/responses/compact` enforce same-origin checks for browser `Origin` headers (`403` on foreign origin) and omit
  wildcard `Access-Control-Allow-Origin: *`. `input` arrays are capped at 8,192 items (`request_parse.MAX_INPUT_ITEMS`;
  over-cap is a 400). Consecutive assistant input items (a `reasoning` item, a message, `function_call`s)
  are ONE assistant turn accumulated in linear O(N) memory, with or without the reasoning item (`responses.joinAssistantTurn`; two texts in a row stay
  two turns). A replayed `reasoning` input item (`content[].reasoning_text`, else `summary[].summary_text`) is that
  turn's `reasoning_content`, and the
  store keeps it in the same field, so an input replay and a `previous_response_id` chain render the same prompt;
  an encrypted, empty or malformed item is dropped, never a 400. A stored response is read only while held
  (`ResponseStore.acquire`/`release`): a delete or an eviction mid-request frees it at the last release; a WS
  `store:false` chain stays on its connection, never in the shared store (lint `response-store-field`), and its
  response says `"store":false`, as asked (the turn reaches `handleResponses` forced to store, `turn.kept` set). A reply cut by `max_output_tokens` ends in
  `response.incomplete` (status `incomplete`, `incomplete_details.reason` `max_output_tokens`), stream, WebSocket and not alike. On the
  WebSocket every refusal is the turn's terminal `{"type":"error","status":N,...}` frame, sent by the one error sender
  (`http_conn.sendErrorResponse`, wired through `responses_api.handleResponsesWebSocket`), never an HTTP body. A message is JSON in a text frame: a binary one is answered by a 400
  error frame and a 1003 close. Every end of the socket sends its close frame from one sender (`wsEndOf`): 1000 to the
  client's close, 1001 at a shutdown, 1002 a protocol error, 1003 a binary message, 1009 a message over the cap, 1011
  anything else; an upgrade without `Sec-WebSocket-Key` is a 400. Each turn routes and holds its own `model` as
  `POST /v1/responses` does (`holdTurnModel`) until the turn ends: a socket between turns holds no model, so an unload
  or an eviction takes it. Continuing a partial reply: `continue_final_message` explicit on chat, INFERRED on
  `/v1/messages`.
- **Anthropic `/v1/messages`** (Claude Code): typed blocks, `input_schema`→`parameters`, stop-reason map incl.
  `stop_sequence` echo, full SSE block lifecycle (a block opens only once the open one is stopped, so each owns its
  index: `closeAnthropicBlock`); `usage.input_tokens` excludes `cache_read_input_tokens`, which clients add back, and
  `message_delta` restates both since the cache hit is known only after prefill; a `system`-role message past index 0
  (Claude Code's hook output, Codex's mid-input `developer` turn on Responses) renders where it was sent, folded only
  for a template that cannot place it ([server-tool-calling](server-tool-calling.md#templates)); `developer` reads as
  `system` and OpenAI's older `function` result as `tool` (`canonicalRole`): every role in `chat.request_roles`
  reaches every served template's prompt, never a fallback. A role outside system, user, assistant and tool is a 400
  naming it (`request_fields.fault` / `conversationFault` on chat and Responses; Messages carries `user`, `assistant` and `system` turns), and
  `renderChatSpans` refuses it too (`ChatRoleUnknown`), so no reader can reach the ChatML fallback with one.
- **DeepSeek-V4.1's own controls** are two more chat keys, and each is refused by name where the arch does not render
  it: the `latest_reminder` role (a standing reminder rendered as `<｜latest_reminder｜>` after the turn's assistant
  header, so in thinking mode the reminder stands inside the thought the model is generating from) is admitted by
  `chat.chat_roles` and rendered only by the arch whose chat face declares `reminder_role` (`arch_chat.reminderRole`;
  every other arch answers `ChatRoleUnknown`), and a message's `task` (`action`, `query`, `authority`, `domain`,
  `title`, `read_url`) turns that message's tail into the instruction's own token instead of an assistant turn. A name
  outside the six is a `messages[].task` 400 at the request boundary, a `task` on a model whose template writes no
  such token is a 400 naming it (`ChatTaskUnsupported`), and a `task` on a `tool` message is refused rather than
  dropped, as the encoder never reads one there. The reminder and the six tokens are pinned to the release's
  `encoding/encoding.py` by `tests/dsv41/dump_dsv41_template_cases.py`.
- **`/v1/messages/count_tokens`** takes a `/v1/messages` body (`max_tokens` optional, ignored) and answers
  `{"input_tokens": N}`: the prompt `/v1/messages` prefills for it, through the same `renderAnthropicPrompt`.
  Image and video rows count as `placeMedia` expands them, without the tower (`placeRequestMedia`); a body
  `/v1/messages` refuses for its shape is refused with the same Anthropic error, and the model routes as there.
  Nothing generates or queues, the prefix cache and the tokenize LRU are untouched, and a prompt past the context
  is still counted (only `/v1/messages` 400s it). The effort word counts as the word it is served at (the template
  renders it), and a rerouted one carries the effort notice, header and field, as on `/v1/messages`. The count equals
  `usage.input_tokens + cache_read_input_tokens`.
- **Gemini `/v1beta/models/{model}:{action}`** (`src/gemini.zig` L4 host leaf + `src/gemini_api.zig` L8 surface; used by
  Antigravity CLI `agy` and `google-genai` SDKs): serves `:generateContent`, `:streamGenerateContent` (`?alt=sse` for
  SSE `data: {...}\n\n` chunks, omitted or `?alt=json` for a JSON array `[...]`), and `:countTokens` (`{"totalTokens": N}`
  through the same prompt renderer and media expansion without scheduling). `<model>` is everything between
  `/v1beta/models/` and the final `:`, so slash-containing model IDs (`org/repo`) pass verbatim or `%2F`-encoded;
  unknown `:action` paths 404 before any model load. Auth accepts `x-goog-api-key` alongside `Authorization: Bearer`,
  `x-api-key`, HTTP Basic, and `?key=` / `?api_key=`. Every error on `/v1beta/models/` rides Gemini's canonical JSON
  envelope (`{"error":{"code":N,"message":...,"status":"<GRPC_STATUS>"}}`, via `http.Api.gemini` in `http_conn.sendError`).
  `functionResponse` parts expand into individual `tool` messages regardless of whether their enclosing `Content.role`
  is `"model"` (what `agy` sends for parallel tool results) or `"user"` (standard Gemini SDKs); incoming
  `thoughtSignature` fields are ignored. Tool declarations accept both `parametersJsonSchema` verbatim and legacy
  Gemini `parameters` (normalizing uppercase `"OBJECT"`/`"STRING"`/... types and `"nullable": true` recursively within
  the shared schema depth/visit budget). `generationConfig.thinkingConfig` maps `thinkingBudget` (`0` = off, `> 0` =
  cap, `-1` = uncapped on), `thinkingLevel` (case-insensitive effort word against the served effort table), and
  `includeThoughts: false` (suppressing `thought: true` parts while keeping `thoughtsTokenCount`). `usageMetadata`
  reports `promptTokenCount`, `cachedContentTokenCount` (subset of prompt tokens when > 0), `candidatesTokenCount`
  (non-thought output tokens), `thoughtsTokenCount` (when > 0), and `totalTokenCount`. `responseMimeType:
  "application/json"` with optional `responseJsonSchema` / legacy `responseSchema` enforces constrained JSON through
  `request_ingress.admitAndArm`. `sushi launch agy` writes `~/.sushi/agy/settings.json` (`modelProvider: "gemini"`,
  `customModelsConfig.customModels`) and launches `agy --settings "$HOME/.sushi/agy/settings.json" --model <id>` with
  `GOOGLE_GEMINI_BASE_URL` (no `/v1`) and `GEMINI_API_KEY` (forwarding `--think <word>` to `--effort <word>`).
- **`preserve_thinking`** (templates that read it: Qwen3.8, Hy4-Flash), resolved per request as `chat_template_kwargs.preserve_thinking`
  (bool, all three surfaces) > `--preserve-thinking on|off` > `preserve_thinking` in model-settings.json > the template
  default (undefined: every turn's thinking kept). Off renders only the latest user turn's thinking.
- `tool_choice` reads every surface's wire shape; `required`/`any` and a named function are enforced at decode, a
  named function the request does not declare is a 400 ([server-tool-calling](server-tool-calling.md#tool_choice)).
- `/v1/models` `bytes_on_disk` is the bytes the pack reads, symlinked shards included, less a shard holding only tables
  its arch reads from the SSD (the Engram tables of Hy4-Flash and DeepSeek, `Facts.ssd_tables`; found by the index, or by each shard's header when the pack has no usable index); `bytes_linked` (0 when none) is the part
  that comes through symlinks to files outside the pack folder (a symlink inside it counts as the pack's own), so disk use is
  `bytes_on_disk - bytes_linked`. The Models tab details show it as "linked from elsewhere".
- `/v1/models` `bytes_total` (absent when the folder holds nothing readable) is the sum of every regular file in the pack's
  folder, subfolders to three levels, the n-gram table included, a symlink at its target's size. `bytes_on_disk` stays the
  `*.safetensors` the engine loads and bills (the shards `model.safetensors.index.json` names, whichever way the pack was listed or refreshed); the Models tab shows them as "in-memory size" and "full weight size".
- An unloaded `/v1/models` row lists `chat` when the pack ships a `chat_template.jinja` or its arch renders its own (`Facts.renders_own_chat_template`, DeepSeek-V4.1), so the chat page offers the model before it is loaded.
- `/v1/models` rows carry `context_length` + `max_model_len` at TOP level. Context-overflow 400s name BOTH counts.
- A prompt that tokenizes to zero tokens is a 400 `invalid_request_error` and never reaches generate: completions
  refuse it after tokenizing, `Scheduler.submit` refuses it for every surface (`error.EmptyPrompt`), and
  `Generator.initWithOptions` returns that error rather than index the prompt's last token.
- `/v1/models` `meta.default_max_tokens`, `default_temperature`, `default_top_p` and `default_top_k` on a loaded model's row are what a request that omits the field gets (`max_tokens` as the next bullet resolves it, never 0; the sampling fields a launch flag > `generation_config.json` > the hardcoded value, `request_policy.sampling*`); the chat page's placeholders read them.
- **An omitted `max_tokens` is always a concrete number** (`request_policy.filledMaxTokens`, read by chat, completions,
  Messages, Responses, `/v1/models` and the load line): the client's positive `max_tokens` (or alias), else
  `--max-tokens`, else the model's default (its `max_tokens` setting, else the architecture's: DeepSeek-V4.1 256,000),
  else the engine default 32,768 (`ENGINE_DEFAULT_MAX_TOKENS`). Absent, null and 0 are an omission, on Messages too,
  where the field is required; Responses with a JSON format and no budget takes `DEFAULT_STRUCTURED_OUTPUT_MAX_TOKENS`.
  The request log names the source (`max_tokens=32768 (engine default)`); the window cut below still applies.
- `/v1/models` `meta.pack_update` (`{"current":"1.0","latest":"2.0","command":"sushi pull deepseek-v4.1-flash","repo":"beamster/..."}`) is present on a loaded model's row only while Hugging Face publishes a higher `pack_revision` of its pack ([usage](usage.md#sushi-pull-and-sushi-list)); absent otherwise, offline, or under `--no-update-check`. The check (`pack_update.zig`) runs on its own thread after the load and then daily, never on the inference thread; `sushibar` and the Models tab show it. A finished download records its pack as current without taking a row, so a later update of any folder gets one. The tab never offers `sushi pull` for an update (it writes a second copy): its callout opens the Models tab's Available list at the row of `repo`, which updates in place.
- `/props` `settings.engine` is the side a loaded model's forwards run on (`sushi-cooler` or `mlx`); an unloaded model's
  row names none, as its load decides.
- `/v1/models` `meta.quantization` names the expert format, its configured rate and the trunk, from the pack's config, for loaded and unloaded packs: `EXL3 3bpw experts, 8-bit dense`, `STQ experts up to 5bpw, 6-bit STQ trunk` (an STQ `k` is the highest rate its rate-grouped layers hold); affine labels remain `{bits}-bit`, and `/props` numeric quantization fields retain their dense-trunk meaning.
- `GET /v1/models/load-preview` (and `GET /v1/models/load-preview?model=<id>`) is a read-only dry run of `residency_policy.planLoad` / `ModelRegistry.previewLoadLocked` that predicts, without mutating registry or ledger state, whether loading a model fits alongside current residents (`fits`), whether it is already resident (`already_loaded`), which resident ledgers would cede spare headroom (`cede`: `id`, `bytes`, `idle_bytes`, `parked_bytes`, `flushes_parked`, `budget_before`, `budget_after`, `floor_bytes`), which idle resident models would be unloaded (`unload`: `id`, `bytes_resident`, `is_ledger`), and if refused, why (`reason`: `count_cap` or `memory_cap`, plus `pinned` active-request blockers, `bounds`, and `caps`). Omitting `model` returns a batch `{"object":"list","caps":{...},"data":[...]}` across all registered entries; an unknown `model` id returns 404 `model_not_found`.
- Endpoint EXISTENCE never depends on model state and the 404 is answered BEFORE the model resolves (`ROUTE_PATHS`);
  a status route never reaches `ensureLoaded` (`handlePropsNoModel`). Removed upstream routes answer named 404s.
- **Strict model routing & honest served-model reporting:** Only an omitted `model` (`""`) or the literal `"sushi"`
  selects the default model; an exact registered `/v1/models` id routes to that entry; a PATH (`/…`, `~/…`, never
  `org/repo`) resolves by folder identity (`routeRequestModel` → `registry.peekByPath`); any other unknown or
  non-matching `model` name is rejected with `404` `model_not_found` (`"Unknown model id"`, shaped as Anthropic
  `not_found_error` / Gemini `NOT_FOUND` on their routes), consistent with `/v1/load-model` — never silently served by
  the default pack. Launching with `--alias <name>` (with `--model <dir>` or `sushi run <model>` in serve mode)
  replaces the launch model's default folder/discovery ID with `<name>` in `/v1/models`, `/v1/models/{id}`, `/props`
  (`default_generation_settings.model`), `X-Sushi-Model`, and response `"model"` / Gemini `"modelVersion"` fields
  (conflicts with another discovered model ID, invalid/path-pitfall characters, and reserved names like `"sushi"` are
  refused at startup; omitting `model`, sending `"sushi"`, or passing the model's path still routes to the aliased
  entry, while the replaced default folder ID returns 404). Every model-backed `2xx` response reports the actual served
  pack id (`request_policy.servedModelId`) in both the response `model` field and the `X-Sushi-Model` header (with
  `Access-Control-Expose-Headers: X-Sushi-Model`).
- **A request routes by its top-level `model` key only** (`request_model.extractTopLevelModel` / `request_model.parseBodyObject` via `std.json.Scanner`): decodes JSON-escaped keys (e.g. `"\u006dodel"`) and escaped values (e.g. Swift's `\/`, `\u002f`, surrogate pairs), skips every nested value so a `metadata`, tool schema, `input`, or message that spells `"model"` never picks a model, and rejects duplicate top-level `"model"` keys with 400 (`request_model.duplicate_model_message`) in the route's own error envelope before any model load.
- **One conversation renders one prompt on every surface** (the `one conversation renders the same prompt` test in
  `anthropic.zig`): text parts, Anthropic text and thinking blocks and Responses reasoning parts join by one rule
  (`chat.TextJoin`: an empty part drops, the rest join with `\n`), and its media parts render at the offset they sat
  at; a message that carries nothing is dropped by every reader (`Message.carriesNothing`, `WireMessages.push`); the
  messages and tools are read from the single `.parse_numbers = false` body parse (`request_model.parseBodyObject` /
  `request_ingress.parseBodyObject`) and
  written by one writer, so `1.0` and `1e22` reach the template as the client sent them without a second full-body JSON parse. Chat's `tools` is the body's
  own top-level field (`request_parse.chatToolsJson`), never a text scan.
- A Responses `text.format` (or the `response_format` alias) carries a schema only as `json_schema`: a schema beside type `text`, as on chat, is plain text. `/v1/responses/compact` generates nothing, so it reads only `model`, `input`, `instructions` and `previous_response_id` and accepts the rest of a Responses request (Codex's) unchecked.
- **A Responses `tools` entry is served or refused by name** (`request_parse.toolsFault`): a `function` is served, and a `namespace` tool (Codex's `multi_agent_v1`) serves its member functions to the model under their own names (`request_parse.responsesFunctions`, one iterator for the prompt, the echo and the call check), so a member's name must not repeat any other function's. A call to a member comes back as a `function_call` item with `"namespace":"<name>"` beside `name` (Codex routes by that pair), built by the one `responses.appendFunctionCallItem` for the envelope, `output_item.added` and `output_item.done`, so stream and non-stream agree; history items carry the bare name. A namespace with no name, no non-empty `tools` array, or a member that is not a function is a 400 naming it. A hosted `web_search` (or any other type) is a 400 naming the tool; for Codex the setting is `web_search = "disabled"` in `config.toml`, which `sushi launch codex` writes.
- A Responses `text.format` JSON instruction is added to the prompt's copy of the conversation
  (`withJsonInstruction`); the stored conversation a `previous_response_id` chain replays holds none.
- **One table of request fields** (`request_fields.zig`): each surface's key, type and readers are one row. `check` refuses, by name, a field of the wrong type or range and a field some surface reads that this one does not (`messages` on completions, a penalty on Messages), and only the `Checked` it returns reads a body, so a field is read as it was checked; null is absent. A key no surface reads is ignored: a client still sending the removed `kv_attn_mode` is served as if it were absent. `store`, `service_tier`, `safety_identifier` and `metadata` are carried: type-checked and unread outside Responses, and Responses carries `stream_options` the same way. OpenAI's legacy `functions` and `function_call` and the `grammar` and `guided_*` constraint fields are refused on every surface, and a Messages tool whose `type` is not `custom` (a server tool, or bash, text editor, computer) is refused naming it: the tool reader keeps only a name, a description and an input_schema, so none of them is served. A message is an object with a string `role` and `content` that is text, parts or absent (`request_fields.contentOf`, the one content reader, so a wrong-typed one is a 400, never a dropped turn); `stop` has one reader (`stop_sequences.append`). `model` is a row like
  any other: only a string is a name, while a number, object or array is a 400 naming it, never the default's answer;
  null or absence is an omission, and the surface's own rule (the default model, or a required field) applies.
- **Media is read from EVERY message** on all three surfaces: chat `image_url`/`video_url` parts in any role
  (`tool` included), Anthropic `image` blocks beside the text or inside a `tool_result`, Responses `input_image` in
  a message or a `function_call_output` array. Only base64 data URLs decode (remote URLs are refused, not fetched);
  a failure is a 400 naming the message index and the reason, an `input_audio` part a 400 on a model without an
  audio encoder, more than 1024 images a 400 with both counts, an encode failure a 500 (Anthropic: `api_error`).
  Stored Responses history keeps text only.

<a id="during-the-load"></a>
## During the launch model's load

A `--model` boot listens once the load has passed its refusals ([server-lifecycle](server-lifecycle.md#startup)), and
answers while the weights load:
- **`/health` reports the boot** (`boot_gate.healthFor`): 503 `{"status":"loading"}` during the load, 200
  `{"status":"ok"}` once the model is ready and its boot is done, 503 `{"status":"error"}` while a failed boot exits.
  A stalled Metal queue overrides readiness with 503 `{"status":"error","reason":"metal_queue_stalled"}` until recovery.
  If both replacement probes fail, the process stays unhealthy until restart.
  A readiness poll (the `run` REPL, `tests/lib/boot.sh`, scripts, load balancers) thus waits for the model as it did
  when the port opened only after the load; a liveness probe reads any answer. Headless boots answer 200 at once.
- The page (`/`, `/chat`, `/dashboard`, `/models`, `/settings`, `/downloads`), `/v1/models` (the launch model's row has
  `"state":"loading"`), `/props` (the no-model body with the live memory counters), `/metrics`, `/metrics.json`,
  `GET`/`POST /v1/settings`, `GET /v1/prefix-cache`, `GET /v1/models/load-preview`, the stored Responses routes and `/v1/models/rescan` answer at once.
- A generation request (and `/tokenize`, `/detokenize`, `count_tokens`, `POST /v1/load-model` for the launch model)
  waits in `ensureLoaded` for the load, as for a cold load, then at the boot gate until the context is pinned; a
  failed load answers it with the load's named error (`sendLoadFailedResponse`, `sendNamedLoadRefusal`). A
  prefix-cache clear waits for the inference thread, so for the load; `/v1/update` is refused as busy.
- Guard: `tests/test_early_listener.sh`; the `boot gate:` and `ModelRegistry: a launch model claimed …` unit tests.

## Streaming

- Chat and Responses usage report `reasoning_tokens` (`completion_tokens_details.reasoning_tokens` / `output_tokens_details.reasoning_tokens`) as the generated tokens backing the delivered thought bodies (`think_tags.reasoningTokenCount`, exported as `generation_stream.reasoningTokens`), never re-encoding via `tok.encode`: delivered reasoning not matched byte for byte in the generated decode returns `0`. Chat streaming includes it only with `stream_options.include_usage`.

- **A stream and a non-stream answer are the SAME BYTES**; whitespace is the one thing a stream may withhold: a
  leading run of a content part, inside its first token too (`streamContentLead`, `ContentStream`), and a token's trailing whitespace until text follows (`ContentStream`). The held
  tail ships at the end of the reply unless the non-stream reply trims it: after a closed thought, or before tool
  markup (`ContentStream.finish`). The format corpus pins it for any token split. A spent reasoning budget WITHHOLDS the rest of the thought (and an exhausted zero budget emits no empty thinking block or `reasoning_content`, streamed or not); a thought cut to a token budget after the fact ends on a whole character (`think_tags.reasoningWithinBudget` drops the half a token cut); a tool-call reply, streamed or not,
  carries the pre-markup text (`visibleToolPreamble`; Responses lists it as a message item ahead of its `function_call`s,
  and stores it, so an input replay and a `previous_response_id` chain render the same prompt); a Responses stream's
  `usage` and `timings` come from `StreamingTokenStream.result`, the one place a stream's stats become a result; its
  `response.created` and `response.in_progress` say `"usage":null` (not measured yet), and only the terminal event writes
  the counts; a non-stream disconnect reports `client_disconnect`, never
  `length`, and is noticed after every decoded token as well as during prefill, so a client's timed-out retry never
  leaves a ghost decoding to `max_tokens`; a request integer outside the range its field takes is a 400, never narrowed
  (`request_fields.fault`).
- **A stop sequence cuts at the EARLIEST occurrence in the text** (shortest stop at the same start, never the first one
  listed): `stop_sequences.earliest` on every non-stream surface, `stop_sequences.Gate` on every stream, ahead of the
  reasoning/content/tool paths. The gate HOLDS back a tail that could still complete a stop (or an earlier match) and
  flushes it at the end; the `format corpus` stop test pins stream == non-stream for any token split and stop order.
  The gate also owns the UTF-8 carry (a token ending mid-character), and the end of the generation releases carry and
  held tail together, so a stream cut off inside a character ends with the same bytes the escaper sanitizes in a
  non-stream answer.
  A non-stream surface also feeds the gate per token (`EarlyStop`) and cancels the slot when a stop completes, only if
  the whole decoded text holds it too, so the answer bytes stay `earliest`'s and generation ends within one token.
  The cancelled slot is quiesced (`Scheduler.quiesce`, waits out `in_pass`) BEFORE its statistics are read, and usage
  counts the tokens returned, not the ones a speculative block decoded past the stop (a stream: `finalizeStopped`).
- **Every end names a tool call it declined**: a generation that ends inside a tool call (a stop sequence, `length`,
  a cancel, the model's own end) ships no call for it, and the finish carries `{"type":"tool_call_cut","name":"<tool>"}`
  beside the finish reason: `finish_details` on chat (the final chunk of a stream; legacy completions take no tools),
  `stop_details` on `/v1/messages` (the `message_delta` of a stream), `finish_details` on the Responses object, the
  same bytes streamed or not ([server-tool-calling](server-tool-calling.md#the-pipeline)).
- **A terminal envelope comes from the terminator the reader got, never from slot fields only some end paths set**:
  a slot the cancel API ended answers `.cancelled` (`Slot.waitNext`), and every surface quiesces it, says cancelled
  (chat and completions `cancelled`, Messages `end_turn`, Responses `completed`) and counts the tokens it returned.
- **`stream_options.include_usage` chunk ships `"choices": []`** (`sendSSEUsageChunk`); the ending appears on exactly
  ONE chunk; a client cannot time our stream — use the final chunk's server `timings`.
- **`"return_progress": true`** on a streaming `/v1/chat/completions` or `/v1/completions` request (llama.cpp's
  field; Messages and Responses refuse it by name): while the prompt reads, chunks with the usual empty delta carry a
  top-level `prompt_progress` {`total`, `cache`, `processed`, `time_ms`}: a 0% one at once, one as each prefill chunk
  finishes (the reader is woken at the chunk's store, at most once per 250 ms), and a 100% one before the first token.
- Liveness is a property of the SOCKET: `beatStreamKeepalive` at the bottom of every streaming loop, emit on 5 s
  byte-silence. SSE comments keep the transport alive but are no event to a client that counts parsed events.
  While a stream waits in the queue behind another request, the comment reads `: queued behind N
  request(s); running G of M tokens (~S s at R tok/s)` (G/M: the running request's generated tokens and max); an
  Anthropic stream gets it before each `ping`.
  A stream buffering a named tool call beats with an event that adds no bytes to its arguments instead (a chat
  `tool_calls` fragment, an Anthropic `input_json_delta`, a Responses `function_call_arguments.delta`), one per 5 s of
  silence ([server-tool-calling](server-tool-calling.md#the-pipeline)).
  `sushi launch omp` sets the Sushi provider's `compat.streamIdleTimeoutMs: 0` so buffered calls can finish;
  explicit omp timeout settings, environment overrides and per-call options still take precedence (verified with
  omp 18.3.0). Non-loopback `--url` targets also have a separate first-event deadline: omp's
  `compat.streamFirstEventTimeoutMs` (and per-call `streamFirstEventTimeoutMs`) controls it, with zero allowing unlimited initial buffering.
  `--timeout` remains a token-progress STALL timeout (`degenerate.StallClock`); when it fires, generation keeps
  `finish_reason: "length"` for SDK compatibility and emits `finish_details: {"type":"timeout"}` (`stop_details` on
  `/v1/messages`).
- **NO string built from model bytes is guaranteed UTF-8**: sanitizing lives INSIDE the escaper (`utf8_seq.utf8Next`
  under every `jsonEscape`/`json_text.appendJsonString`); Hand-written error text is
  escaped at the SINK.
- **A refusal's text reaches the client whole, on every surface and the WebSocket**: `mapGenerationError`,
  `loadRefusalMessage` and `memoryContextRefusalMessage` allocate their message, never a caller's fixed buffer with a
  fallback; a fixed store (forward, media, load, template refusal) logs a text past it.
- **A name the server did not write enters a JSON body through `json_text`** (`Str` in a `{f}` slot, `innerAlloc` for a slot inside quotes): a model id or error name in `/v1/models`, `/props` and the load/unload answers, the echoed request `model` of the chat, completion and Anthropic answers, and the flag text of a `/props` setting. A folder named with a quote or a backslash lists as valid JSON.

### Closing a streamed response

`Conn.close` half-closes the write side of a close-delimited response, then holds the socket until the peer
hangs up, server shutdown starts, or five minutes pass. This prevents macOS's orphaned FIN_WAIT_2 timeout from
resetting a client that is still reading after the final SSE event. The request has already released its model
slot; only the connection thread waits. Responses with `Content-Length` close immediately.

Ported from [mlx-serve #673](https://github.com/ddalcu/mlx-serve/pull/673). Socket-pair tests cover peer closure,
length-framed responses and shutdown; `tests/test_responses_streaming.sh` also waits past the TCP FIN timeout
before reading a completed stream and requires clean EOF.

## Seeds, sampling

- **A `GenerationResult` owns its text and token ids together**: every receiver frees it with `deinit`, never a field at a time (lint `result-field-free`).
- **A `seed` binds EVERY sampler with a fresh key PER DRAW** (`sampler.seedKey`).
- <a id="sampled-draw"></a>**On Sushi Cooler a sampled token is one kernel's draw** (`sampler_draw.zig`,
  `sampler.engineDraws`), a serial step's, a DSpark row's and an MTP verify row's alike. Its rule, which `hostDraw`
  states on the host:
  a value is `logit / temperature`; values order high to low, equal values by the lower id; top-k keeps the first k;
  the nucleus keeps, of those, each id whose mass strictly above it is under `top_p` of their mass (the top one
  always); min-p keeps, of those, each id whose value less the top value is at least `ln(min_p)`; the draw is the kept id with the largest `value + Gumbel(key, id)`, the key a host mix of the request's
  root and the position. A suppressed id sits at -inf and is never drawn. A row draws the same alone and beside other
  rows, so a seed gives one text; it is another text than the MLX route's, and than a Cooler load's before this
  kernel. A call two float orders can make differently (a nucleus threshold within 1e-5 of the kept mass) is not part
  of the rule.
  Joined rows of several requests under one sampler draw in one call, each row under its own request's root and draw
  index (`sampler.sampleRowsLazy`): a draw on the engine never takes a shared or absent key, which it refuses (#106).
- **Logprobs**: `/v1/completions` serves whole integer `logprobs` in `0..20` (`request_fields.MAX_COMPLETION_LOGPROBS`,
  matching the OpenAI spec; higher values are a 400 naming `'logprobs'`). On chat and Responses, `logprobs`, `top_logprobs`
  and Responses' `include` of `message.output_text.logprobs` are refused (the sampling-fields table below), and a chat reply's
  `logprobs` is `null`. A stream's chat chunks carry no `logprobs` key; legacy completions chunks carry `"logprobs":null` when
  logprobs are not requested.
- Sampling defaults for omitted fields: body > launch flags > model `generation_config.json` > hardcoded.
- <a id="sampling-fields"></a>**The sampling fields, in the order they apply** (llama.cpp's default chain, with
  temperature first as vLLM does, so min-p reads probabilities after temperature). A field another server reads that
  this one does not run is accepted only at the value that turns it off; any other value is a 400 that names it.

  | field | surfaces | status | order |
  |---|---|---|---|
  | `temperature` | all | served, 0..2 | 1: scales the logits |
  | `top_k` | all | served, 0..1000, 0 off | 2 |
  | `top_p` | all | served, 0..1 | 3 |
  | `min_p` | chat, completions, Responses (a Messages request carrying it is a 400: Anthropic has no such field) | served, 0..1, 0 or omitted off; no launch flag or model default | 4: keeps p ≥ `min_p` × the top p |
  | `typical_p`, `tfs_z` | all | accepted only at 1 | not run |
  | `top_a`, `mirostat`, `dry_multiplier`, `xtc_probability` | all | accepted only at 0 | not run |
  | `logprobs`, `top_logprobs`, Responses `include: ["message.output_text.logprobs"]` | chat, completions, Responses | `/v1/completions` serves integer `logprobs` `0..20` (`> 20` is a 400); chat `logprobs` false, `top_logprobs` 0, or null are off and any other value is a 400 naming the field | served on `/v1/completions` only (`0..20`) |
  | `suffix` | completions | null or `""` only; fill-in-the-middle is a 400 | |
  | `best_of` | completions | 1 only | |
  | `service_tier` | all | accepted and ignored: a billing hint with no meaning on a local server (Responses echoes it, escaped like every request string its hand-built envelope carries) | |

  Min-p after top-k and the nucleus is the same set as before them: an id's ratio to the top id survives
  renormalization, and the top id survives every filter. Every sampler applies the chain alike (`sampler.filterRows`
  on MLX, `sampler_draw` on Sushi Cooler, whose MTP verify rows draw through it as the serial step does).
- A conversation the template says has no user turn (Qwen: system-only or assistant-only) is a 400, never rendered
  through the generic ChatML fallback (`ChatNeedsUserTurn`). A reply echoes `model` as the request named it, else the id
  it is served under (`servedModelId`). `/detokenize` takes only token ids of the vocabulary (a 400 names the entry).
  A `/v1/messages` reply with a thinking block and no answer text carries no empty text block.
- **Routing**: a known path asked with a method it does not answer is a 405 with `Allow` (`http_conn.allowedMethods`,
  one gate ahead of every route); HEAD is the GET without its body (`Conn.head_only`); `GET /v1/models/{id}` retrieves a
  row; the auth scheme word is any case, and `/v1/messages` refuses a key in Anthropic's `{"type":"error",...}` envelope.
- **An error's envelope is the connection's, never the call site's**: the request reader sets `Conn.api` from the
  head before it can send anything, by one predicate (`http_conn.apiOfPath`: every path under `/v1/messages`), and
  `http.sendError` shapes every error by it (the reader's 413, 501, 417 and bad chunk, the 401 with its Basic
  challenge and no body on HEAD, a load refusal, a 404, 405 or 400 on `/v1/messages` is Anthropic's, typed by status,
  with the status' standard reason phrase; `/metrics.json`'s 503 too). `GET /metrics`' 503 alone is plain text, by
  decision: a Prometheus scraper reads only its status. Only `http.ErrorEnvelope` spells an error body, in every
  frame (a body, a WebSocket turn's frame, each surface's stream event: chat's `delta`, completions' `text`); lint
  `error-body-literal` refuses an envelope spelled in any other file however the literal is spaced, split, formatted,
  built for a JSON writer or declared as a struct, and an `ErrorEnvelope` made by hand (`ErrorEnvelope{`, `: ErrorEnvelope = .{`); a reader declares its `error` field optional.
- **A field the server reads is used or refused by name, never read as absent** (`request_fields.fault` / `request_fields.check` over `request_fields.rows`,
  one table for chat, completions, Messages, Responses and `/v1/responses/compact`: adding roles via `conversationFault`, `response_format.type` / `text.format.type`, `tools` via `request_parse.toolsFault`,
  `tool_choice` via `chatToolChoiceFault` / `responsesToolChoiceShape` / `anthropicToolChoiceFault` (an object is a mode `tool_calls.parseToolChoice` honours, none, auto, any or required, or a function or tool it names; `allowed_tools` is refused by name), `logprobs` (served `0..20` on `/v1/completions`, refused on chat unless false), the Responses
  strings (`instructions`, `previous_response_id`, `safety_identifier`, `prompt_cache_key`), `truncation` (auto or
  disabled) and `max_tool_calls` (on `/v1/responses` only, not `/v1/responses/compact`; the envelope echoes the whole number accepted, `3.0` as 3)): `max_tokens`/`max_completion_tokens` (Responses: `max_output_tokens`; the first positive one wins, a null or 0 leaves the next in force) and `seed` take an integer or a whole
  float (`7.0`); `temperature`, `top_p`, `top_k`, the penalties take a number; `stop` a string or
  strings; `kv_quant` `off|0|4|6|8|16` (a load on the static bill serves only the width it loaded with and refuses another
  by name, saying which width it serves); every bool (`.flag` rows read via `Checked.flag`, `stream_options.include_usage`, the `chat_template_kwargs` bools) takes true or false (and lint `request-bool-read` in `scripts/lint/request_bool_read.zig` still forbids raw `== .bool` / `!= .bool` comparisons), `service_tier` a string; null is absent. A wrong type is a 400 naming the field, and so is a number out of
  its range, with the range in the message (`tests/test_api_edges.sh`): `temperature` 0..2, `top_p` 0..1, `top_k` 0..1000
  (0 = off), the penalties -2..2, `repeat_penalty`/`repetition_penalty` 0..10 (0 = off), `max_tokens` 0..4294967295 where 0 is an omission (the app's Auto sends 0)
  and a negative is refused, `seed` any 64-bit integer (a negative one means unseeded, a wider one is refused),
  `reasoning_budget_tokens` and `thinking.budget_tokens` 32-bit integers. A `max_tokens` past what
  the window leaves after the prompt is the one value that is cut, not refused (clients such as Claude Code send 64000 on
  small windows): it is served at what the window leaves, ends with `finish_reason: length` when the model uses it all,
  logs `max_tokens clamped` at debug, and rides back as `X-Sushi-Max-Tokens-Cut: <requested> -> <granted>` on every
  generation surface, stream and not (`request_policy.clampMaxTokensFor`); a filled `max_tokens` is cut the same way,
  logs at debug only and adds no header. A tool name the call markup cannot carry (whitespace, quote, angle bracket) or a
  repeated one is a 400 (checked in O(N) via `std.StringHashMap`, capped at 512 total tools per request across top-level and namespace members, `request_parse.MAX_TOOLS`), since the model's call to it would parse to nothing. `response_format` `strict: true` with a
  schema the grammar cannot enforce is a 400 naming the construct, on chat, Responses `text.format` and Anthropic
  `output_config.format` alike (`request_parse.strictSchemaFault`; Anthropic's format has no `strict` and counts as
  strict); without `strict` it falls back to the prompt, logged `[grammar]`. While tools are declared (and `tool_choice`
  is not `none`) the grammar is off so a tool call stays reachable: the schema is then NOT enforced, and an explicit
  `strict: true` beside tools is a 400 saying so.
- Top-k and top-p are ONE pass (`sampler.filterTopKTopP`); a filter cuts by RANK, never by value (bf16 ties at the top
  constantly; `sampler.ranksDescending` ties by lowest id); the nucleus is the mass STRICTLY above each rank, cumsum in f32;
  `top_p` 0 is GREEDY (`sampler.applyTopP` floors at `floatMin(f32)`).
- Min-p is the one filter that cuts by VALUE (`sampler.applyMinP`, compared in f32): its definition keeps every id
  tied with the threshold, so `min_p` 1 keeps every id tied at the top.
- A sampler never draws a RESERVED special or PADDING row (`Tokenizer.bindTemplate` derives the set, `sampler.installSuppressMask` applies it); `--ban-script cjk` / `server.ban_script` extends that same `[vocab] bool` mask at load with script-banned regular vocab IDs (`text/script_ban.zig`, skipping added/EOS tokens) without changing input tokenization.
- **A non-streaming `/v1/completions` reply carries the chat reply's `timings`** (`prompt_n`, `cached_n`, `prompt_ms`, `predicted_ms`); `sushi bench` reads it.
- **`timings.prompt_ms` is the prefill's compute**: the decode ticks it hosted and its prefix-cache lookup and restore are not in it, so `prompt_per_second` is the new tokens over the time that computed them. The restore is timed apart (`Slot.restore_ns`, the `lookup and restore X ms` of the request's `reused` line).
- **A prefill's last unit returns only once its GPU passes have run**: `PrefillJob.finish` waits for the tail logits (`waitWritten`) when the first token may not read them (a grammar constraint masks them later, a forced call token skips them), so on Sushi Cooler, which submits passes asynchronously, the last chunk's work is not billed to the first decode tick.
- **A text `/v1/completions` prompt is encoded raw, plus the model's own opening id** (`ModelConfig.text_prompt_bos` via `withTextPromptBos`: DeepSeek's BOS, which its chat template writes literally; its base model answers EOS at once without it). Other families add none, and Qwen's config "BOS" is `<|endoftext|>`.
- **`ignore_eos: true`** (vLLM's field) decodes a `/v1/completions` request past EOS to `max_tokens`
  (`requestEosSlice`); stop sequences and the loop stops still end it, and its text skips `special: true` tokens
  (`completionShowsToken`, vLLM's default `skip_special_tokens`). Chat refuses it with a named 400
  (`ignore_eos`'s `.unread` message in `request_fields.zig`): past its end of turn the model writes another turn, and that turn's think block is
  merged into the reasoning by the non-stream reply (`normalizeEmbeddedThinkBlocks`) but not by the live stream.
- **A repeat/presence/frequency penalty samples on the synchronous serial path** (`samplesSync`): no DFlash or
  drafter path (`mtp_plan.draftsRefused`), no batched tick (`.penalty`), never the lazy pipeline, which never applied it.
  MTP does run: each verify row carries the penalty ([engine-mtp](engine-mtp.md#spec-verify-invariant)).
  A penalty-mask allocation failure fails the request instead of sampling without its penalty. Chat and
  completions parse it alike (`Checked.repeatPenalty`); a repeat penalty of 0 or below is off. OpenAI's `presence_penalty` and
  `frequency_penalty` (-2 to 2, `Checked.additivePenalty`) are subtracted from the logit once per seen id and once per
  occurrence; `frequency_penalty` is never read as `repeat_penalty` 1 + x, which halved every seen logit at 1.0.
- **Think penalty & logit bias (removed):** `think_penalty` and `logit_bias` are no longer served. Off/empty values
  (`think_penalty: 0` or `null`; `logit_bias: {}`, `[]` or `null` on chat/completions) are accepted; any non-zero
  `think_penalty` or non-empty `logit_bias` returns a named 400 (`request_fields.zig`). `tool_choice: "none"` ends the
  turn at the template's single-token call opener (`request_policy.noneEnd`).
- Chat and legacy completions accept `repetition_penalty` as an alias for `repeat_penalty`. A positive
  `repeat_penalty` takes precedence when both are supplied; invalid or nonpositive values retain the existing fallback.

## Reasoning budget

Enforced at DECODE (`request_arm.armThinkBound` → `SamplingParams.think_bound`, `scheduler.thinkBoundTick`): at the budget
the early-stop line + the atomic closer + the separator the template writes before an answer (`chat.answerSeparator`:
`\n\n` on Qwen, none on GLM, so the turn reads back as the template writes it) commit as ONE multi-token forward (`commitForcedTokens`); the whole closed
thought is delivered. Every decode tick checks it with the loop stop (`loopGuardTick`), the plain batched tick too
(`batchedTickRows`): skipped there, a budget under `--max-concurrent` overran by up to ~2.5k tokens while its slot
batched plain. Guard: `tests/test_reasoning_budget_stream.sh`. Effort budgets = pi's ladder
(the served effort table for served arches, `responses.effortBudget` for the rest).
Every surface arms it with one precedence: explicit budget (`reasoning_budget_tokens`, Anthropic `budget_tokens`) > the
request effort word's cap in the served table (`request_policy.requestThinkBudget`). When the request omits effort,
the default word's cap applies (`--think`'s, else the table's). A word with no cap has none; the `--reasoning-budget`
launch flag is gone ([flags](flags.md#removed)). Built-in GLM and DeepSeek words impose no caps.

<a id="effort-tables"></a>
## Effort tables

- **Storage**: one section per family in `model-settings.json`, `"effort:qwen4_exp"`, `"effort:deepseek_v41"`,
  `"effort:glm5_next"`, `"effort:hy_v4_flash"` (a model's key is an absolute path, so the two never meet; `effort.sectionName`). Keys: `default`
  (a word) and each row word, whose object holds only the changed fields: `offered` (bool), `sends` (Qwen
  low|medium|xhigh, GLM low|high|max, Hy4-Flash high|max, DeepSeek an integer 1-100), `cap` (integer ≥ 1, or null = no cap). A row's
  `sends` or `cap` on `off` is refused (off sends nothing and has nothing to cap); `offered: true` on GLM's off is
  refused. The default word must be offered as itself. Under `--think`, a save that would unoffer the word `--think`
  serves on that family is refused: the flag would stop binding and the next start with it would exit.
  A save reads the file, checks, writes every family it names in one rewrite and publishes them, all under the
  settings write lock (`model_settings.lockWrites`): two saves at once never drop each other's rows, and a failed
  write publishes nothing.
- **Validation** (`effort.parseRow`, `checkSends`, `checkCap`, `checkTable`): a save is refused with a 400 naming the
  field (`effort qwen4_exp.high.sends: Qwen takes low, medium or xhigh`) and writes nothing; a start reads the file
  leniently (`model_settings.publishEffortTables`): each bad field is skipped with one `[effort] model-settings.json
  effort:<family>.<word>.<field>: ...; ignored` line, and a default left unoffered drops the file's default first, then
  its `offered: false` on the default row. A hand-edit never breaks a render.
- **Takes effect on the next request, no reload**: a save writes the file (only fields that differ from built-in,
  `effort.normalize`; an emptied section goes) and publishes the family's edits to a spinlocked store
  (`effort.publish`); request handlers on connection threads copy the merged table once per request
  (`effort.servedArms`), so the inference thread and MLX never see it. Hand-edits reach a running server at its
  next start.
- `GET /v1/settings` `effort`: `applies` ("applies at once") and `families` (MiMo has none: only on/off), each with `sends` (`{"kind":"word",
  "choices":[...]}` or `{"kind":"scale","min":1,"max":100,"presets":{"low":50,"high":75,"max":100}}`),
  `off_offerable`, `default` (`builtin`, `file`, `value`, `flag`, `locked`, `source`; `--think <word>` pins the default
  of each family it binds, reported as `flag: "--think <word>"`) and six `rows` with `builtin`, `file` (the stored
  fields, or null) and `value` (the served row), each `{offered, sends, cap, fold_to}`.
- `POST /v1/settings` `{"effort":{"<family>": null | {"default": word|null, "<word>": row|null}}}`: null resets the
  family (or the row, or the default) to built-in; a named row replaces the stored row whole, rows not named keep
  theirs. The answer's `applied.effort` is "applies at once, from the next request" (with a note while `--think` pins
  the default). `mimo_v2` or any other family is a 400 `unknown_setting`.
- Guards: the `effort table` tests (effort.zig, request_policy.zig incl. the characterization test that built-in =
  before the table, model.zig, settings_api.zig, chat.zig), `node tests/test_webui_effort_table.cjs`, live
  `tests/test_effort_table.sh`.

## Constrained JSON


- The payload offset is AUTHORITATIVE (`reasoning_protocol.Delivery`, all surfaces, stream + non-stream).
- The grammar mask never walks the whole vocabulary (`token_mask.buildMask`); every grammar state has a legal byte;
  no whitespace OUTSIDE the root value, the model's OWN layout inside (`MAX_FREE_WS` 16).
- A root number ends only at EOS, so it is complete once terminable; the empty-mask disable in `Generator.nextConstrained`
  is the logged last resort (a new dead end gets a schema in the `no reachable grammar state is a dead end` test).
- DeepSeek's DSpark verifies each row under that row's mask (`row_grammar.zig`), before and after the reasoning close; forced calls still disable spec.
- Every schema-mask surface uses ONE thinking policy (`schemaMasksThinking`); tools present = no mask. Per-model
  grammar table lives on `LoadedModel`.
- The parser owns what the grammar enforces (`json_schema.parseExplained`): it refuses by name a schema no value can
  meet (root `false`, a required `false` property, min above max, a required name `additionalProperties: false`
  forbids) and a count past u32, and names in `Schema.relaxed` what it relaxed to any value (an unresolved `$ref`); the
  strict gate answers both with a 400. anyOf/oneOf, `pattern` and numeric bounds stay best-effort, never refused.
- The grammar has no size limit: enum members, properties (seen bits on a stack beside the frames) and key length are
  unbounded. `minLength`/`maxLength` count code points (a surrogate pair is one), and a key or enum string is matched by
  decoded value, so an escape spells the same name; every other enum member matches its canonical JSON text.
- Code: `src/text/json_schema.zig` / `src/text/json_grammar.zig` / `src/text/token_mask.zig` / `src/text/regex.zig` (schema IR →
  streaming grammar → per-token mask), `src/reasoning_protocol.zig`.

- `/props.settings.prefix_cache` = `{ram_enabled, mem_bytes, disk_bytes, disk_used_bytes, disk_entries, volume}`: `disk_bytes` is
  the SSD budget the model was given at load (0 = tier off), `disk_used_bytes` and `disk_entries` what the tier holds,
  published by the inference thread after each commit (the web page's meter reads them; the same numbers log as
  `[disk-cache] usage <used> / <budget> GB, <n> entries` once per finished turn). They are the REQUESTED model's own
  tier (`/props?model=X`), the four numbers from one publish. `GB` is binary (1 GB = 1 GiB), as the flags read it.
  `volume` = `{name, path, free_bytes, total_bytes}` of the cache root, read per request; `name`, `free_bytes` and
  `total_bytes` are null when it is unavailable ([engine-prefix-cache](engine-prefix-cache.md#listing-and-clearing-from-the-admin-api)).
- `/props.settings.prefill_decode_share` reports the effective process-wide share, including zero under the interleave kill switch.
- `/props.settings.max_concurrent`, `max_kv_tokens` (0 = no cap) and `reserved_tokens` are the answering model's:
  its resolved concurrency (1 by default), its token cap, and the tokens its live requests reserve (prompt plus `max_tokens`) plus its
  RAM hot cache's retained entries. The cap holds the model's context, so a request past it is a context limit: a
  `max_tokens` past it is clamped, and a prompt past it is the context's 400, which names `max_kv_tokens`, the same
  bytes streamed or not.

## Security and observability

- `--api-key`: loopback exempt, `/health` + OPTIONS + `GET` of the chat page open, `constTimeEql`.
- A JSON request nests at most `chat.max_json_nesting` (256) levels, checked on the raw body before any route parses it (HTTP and each WebSocket message); an assistant history `tool_calls[].arguments` nested deeper is sent to the template as a string. A schema nests at most `json_schema.max_schema_depth` (64).
- A request head (its line and headers) is capped at 16 KB (`http_conn.MAX_HEAD_BYTES`); one over it is answered 431 in its route's envelope, never closed bare. HTTP requests are capped at 128 MiB by default, including headers and the decoded chunked body; `server.max_request_mb` (1-1024 MiB, Settings → Server → HTTP requests) changes the cap for new requests without a restart. An upload keeps the limit read after its headers; raising it permits larger base64 image histories but increases possible memory use. The 413 names the limit and the setting (`over the N MB limit (server.max_request_mb)` for a chunked body, whose size is unknown when it stops). A `/v1/responses` WebSocket message follows the same limit, read when the message starts (a fragmented one keeps it across its frames); one over it closes the socket with 1009 and the same `over the N MB limit (server.max_request_mb)` reason.
- Framing: the server answers one request per connection, every response says `Connection: close`, and the close lingers up to 250 ms for the client to close first (a reused socket then ends in EOF, not a reset). A `Transfer-Encoding: chunked` body is decoded (`ChunkDecoder`, capped at the request limit); any other coding is a 501. `Expect: 100-continue` is answered with `100 Continue` before the body is read; any other expectation is a 417.
- The request line is read before the reader can answer, even cut short by the 16 KB head limit: its route picks the error envelope and a HEAD gets every refusal (431, 413, 501, 417, 400, the shutdown 503) without a body. Empty lines before it are skipped (RFC 9112 §2.2); a line that is not `method SP target SP HTTP/1.x` is a 400.
- A chunked body or a WebSocket message is read up to the limit in pieces of any size: a piece's minimal framing (size line and CRLFs, frame head) is free with the bytes it carries; framing that carries nothing (chunk extensions, padding zeros, the last chunk and trailers, empty fragments) may add 8 KiB, past which it is refused naming its framing (413; WebSocket 1009).
- A request head is parsed by one parser (`http_head`), strict and checked whole before anything reads it (`http_head.check`, RFC 9112 §2.2, §3, §5): a bare CR or LF, a folded line, a line without a colon, whitespace before the colon, a control byte in a value or two Host fields is a 400 and the connection closes. A field name is matched whole and case-insensitively, its value with any spaces or tabs trimmed; a list field (`Connection`) is read across its lines; a Content-Length or chunk size is its digits alone (`http_head.digits`: no sign, no `_`). Its body framing is read once (RFC 9112 §6.3): a Content-Length that is not one number (`Content-Length:16` is one), two that differ, Transfer-Encoding twice, beside Content-Length, on HTTP/1.0, or whose last coding is not `chunked` (`chunked, gzip`, a bare `gzip`) is a 400 and the connection closes (RFC 9112 §6.1, §6.3); `chunked` last after a coding the server does not implement (`gzip, chunked`) is a 501.
- A request is routed only whole (`http_conn.ReadOutcome`: only `.request` carries one): a body the client's EOF cuts short, by length or chunked, is dropped (RFC 9112 §6.3).
- A head ends at its first CRLF CRLF: a head ending in bare LFs waits for the head deadline. A client that half-closes (sends FIN) mid-stream is read as gone and its stream ends. At a shutdown the close skips its linger, so a client on another OS may lose the 503 to the TCP reset that follows (a macOS client gets it).
- A byte the request read takes past the request is never dropped: `RawRequest` keeps it after `end` and the connection reads it first (`Conn.early`), so a WebSocket frame sent in the same write as the upgrade is answered.
- A WebSocket frame, once its first byte came, waits at most `REQUEST_READ_LIMIT_MS` (30 s) for each of the rest, as a request body does; past it the socket closes with 1008. A socket idle between messages has no limit.
- A request reader waits at most `REQUEST_READ_LIMIT_MS` (30 s) between bytes and for its whole head (every read, a body the head read took past the reader's buffer too: `Conn.read` never reads past what is held without that wait), then drops the connection without a reply, so a silent or dripping client never holds its thread; a `Content-Length` sums into the size check with saturating arithmetic, so a wrapping value is a 413 instead of a small allocation.
- A write waits at most `SEND_LIMIT_MS` (30 s) for the client to take a byte (`http_conn.SocketWriter`, non-blocking
  sends behind a poll), then fails as a gone client: a client that stops reading with its socket open never holds its
  thread, its slot or its model. `POST /v1/unload-model` waits at most `UNLOAD_DRAIN_MS` (30 s) for the requests that
  hold the model, new requests to it waiting behind it meanwhile, then answers 409 `model_busy` and the model serves on.
- A schema `pattern` repeat count is at most 1000 and its NFA at most 32768 states (`regex.zig`); past either, `compile` fails with `InvalidPattern`.
- Metrics are ON by default (`--no-metrics` is the opt-out; `--metrics` is accepted and does nothing); TTFT at prefill completion; live tok/s via ONE atomic per tick; `/metrics(.json)`. Cost with metrics on: per request a handful of relaxed atomic adds at `finishSlot`; per decode tick one atomic store (`generation_tokens_live`, advanced by the inference thread only, by each slot's tokens since its last publish, so a request's end, counted on whichever thread, never moves it: it never counts a token twice or falls; the cleanup drain publishes the drained slots' last tokens; the tokens of a cancelled or failed request go to `generation_tokens_unfinished_total` (Prometheus `sushi:generation_tokens_unfinished_total`), and at rest live equals `generation_tokens_total` plus that counter) and the live-session rows (`publishLiveKvResidency`: one clock read and a ~200 B row copy per decoding slot, under the `queue_mu` hold the cull already takes); per prefill chunk one atomic store and the same row publish; the sampler thread ticks every 2 s while work is active (+ 10 s cooldown) or a `/metrics*` scrape arrived within 15 s (cached `AGXAccelerator` `PerformanceStatistics` property read, direct IOReport residency diff, two MLX allocator counter reads, one `queue_mu` hold, one ring push), and parks on a condition variable at 0 wakeups/s when idle and unscraped. A stale `/metrics` or `/metrics.json` scrape wakes the sampler and refreshes synchronously before rendering. Nothing runs per token. With `--no-metrics` none of it runs.
- **History ring**: the sampler also pushes one sample per 2 s tick (the token gauges only move once per tick) into `metrics_history.process`, a fixed ring of 1800 samples (one hour, 64 B each, about 100 KB static, no allocation). `GET /metrics.json?since=<unix ms>` adds `"history":{interval_ms,capacity,started_ms,fields,samples:[[t_ms,gen_tokens,prefill_tokens,running,waiting,prefilling,batched,gpu_pct,memory_mb,mlx_active,mlx_cache,gpu_mhz],...]}` with the samples newer than `since` (`since=0` is everything kept); `started_ms` is the PROCESS start (stamped at `main` entry, so it stays right after a `POST /metrics/enable` on a `--no-metrics` boot; a host that never stamps it falls back to the first sample's time), which the page reads as the server's start for its uptime; without `since` the feed is unchanged. A client reads the columns by `fields` name, new ones are only ever appended. The dashboard backfills active intervals from it when it was in the background and plots by `t_ms`; parked idle spans and real gaps (>7 s) are drawn as gaps.
- <a id="gpu-clock"></a>**GPU clock** (`gpu_clock_live.zig`, no sudo): the gauge sampler reads IOReport's `GPU Stats / GPU Performance States` residency and weights each P-state's frequency by the per-state delta since the previous sample (OFF excluded, so a fully idle window is 0; resuming after a >10 s idle park resets the residency baseline first). The frequencies are the `voltage-states9` pairs of the `pmgr` registry entry (Hz or kHz, normalised to MHz; P14 and up clamp to the top row). `/metrics.json` gauges `gpu_clock_mhz` (the window since the previous sample) and `gpu_clock_max_mhz` (the table's top, constant per boot; 0 when the clock cannot be read), Prometheus `sushi:gpu_clock_mhz` and `sushi:gpu_clock_max_mhz`. `sushi bench` opens its own reader of the same source for the throttle verdict.
- **Finished-request log** (`request_log.zig`): `finishSlot` and the cleanup drain push one row per request into `Metrics.finished`, a fixed ring of 128 rows (about 30 KB static, no allocation) behind one mutex: a few field copies per finished request, nothing per token, and nothing at all on a `--no-metrics` boot (the ring lives in the metrics core, so a runtime enable starts it empty). It rides the same `?since=` as the history: `GET /metrics.json?since=<unix ms>` ends with `"requests":[...]` after `"history"`, the rows finished after `since`, oldest first; without `since` the key is absent. A full array (128 rows) may have dropped older rows. Each row: `{"request_id":42,"model":"<id>","t_ms":1762100000123,"prompt_tokens":70,"cached_tokens":30,"prefill_seconds":0.25,"generated_tokens":7,"decode_seconds":1.5,"outcome":"ok"}`.
  - `request_id` is the `sessions` row id. `t_ms` is the server wall clock of `history` samples and strictly increases across rows (a tie is bumped by 1 ms), so polling with `since=<newest t_ms>` neither skips nor repeats a request.
  - `prompt_tokens` are the tokens the model computed (prompt minus restored); `cached_tokens` are the ones restored from the prefix cache. The prompt is their sum. A request that ended inside its prefill (cancelled, or an error) logs the tokens its forward had computed so far (`Slot.prefill_computed`, per chunk) and `cached_tokens` 0: its restore was not kept and counts as no tier hit.
  - `prefill_seconds` is `Slot.prefill_ns`: the lookup and restore of the prefix cache (the SSD tier included) plus the forward over the uncached tail, minus decode ticks interleaved into it and without the queue wait; 0 when the request ended before its prefill finished. A restore-heavy row therefore reads a lower prompt speed than the forward ran at. `decode_seconds` is the slot's decode wall time (a batched tick counts whole for every slot in it), so `generated_tokens / decode_seconds` is the speed the client saw.
  - `outcome`: `ok`, `cancelled` (disconnect or cancelled in prefill), `error` (a generation or latched MLX failure), or `rejected` (refused before its first forward: `PrefillDoesNotFit`, `MediaRefused`; zero tokens). A refusal before a slot exists (context overflow, memory preflight) has no row; `sushi:request_rejected_total` counts it. Rows are recorded where the counter outcome is (`recordSlotEnd`/`recordSlotCleanup`), so each request appears once.
- **Metrics at runtime**: `POST /metrics/enable` turns the same core on in a server booted with `--no-metrics` (200
  `{"metrics":true,"already_enabled":false}`, and `true` on every later call: idempotent; any other method is a 405). There is
  no off switch. It sits behind the `--api-key` gate like the other mutating routes and refuses a foreign `Origin` (403, same
  rule as `/v1/load-model`); `curl -X POST http://127.0.0.1:12345/metrics/enable` needs no Origin. The state is readable from
  the feeds themselves: `GET /metrics` and `/metrics.json` answer 503 exactly while metrics are off, and the 503 body names
  this endpoint (no `/props` field). Counters, histograms and the session rows count from the moment of the enable; a
  request already in flight is counted when it ends.
- Thread safety of the runtime enable: `metrics.process` (a `Switch`) holds the core in static storage behind one atomic
  state (off, building, on). The first `enable` builds the core and publishes `on` with release; a racing caller waits for
  `on`; `get()` is one acquire load that returns null while off, so every reader keeps the no-op path until then. Connection
  threads read it through `metrics.current()`. The inference thread owns `Scheduler.metrics` and adopts the published core
  right after it wakes for work (`adoptPublished`), never mid-tick. The gauge sampler thread starts once, from `--metrics` at
  boot or from the first enable (`startGaugeSampler`, a state machine joined by `stopGaugeSampler` before the scheduler is
  torn down). The core calls no MLX; the sampler's `mlx_get_*_memory` reads are the existing `--metrics` behaviour.
- **A request outcome is counted exactly once** (`Slot.metrics_recorded`, inference thread): `finishSlot` or the cleanup drain,
  whichever sees the slot first (`recordSlotEnd`/`recordSlotCleanup`). A reply continued after its thought is one request: the head slot's count waits for its connection thread (`Slot.record_held`, `settleHeld`), and the continuation's slot counts and logs for both under the head's id, prompt and summed tokens and times (`slot_outcome.Head`). The outcome comes from the slot's finish state, never
  from `Slot.cancelled` (`complete` sets it on every completion): success feeds the histograms; `sushi:request_cancelled_total`
  (a disconnect mid-decode; a request ended by its own stop sequence sets `Slot.stop_hit` first and counts as success), `sushi:request_failed_total` and a refusal before a slot
  (`sushi:request_rejected_total`: context overflow, memory preflight, `PrefillDoesNotFit`) move only their counter.
- **SSD prefix-cache writes** ([engine-prefix-cache](engine-prefix-cache.md#write-counters)): `/metrics` carries
  `sushi:prefix_cache_write_bytes_total{kind="kv|ssm|qsa|spec|ring|meta"}`, `sushi:prefix_cache_store_bytes_total{kind}`
  (what the content-addressed layer stored; 0 on plain files) and `sushi:prefix_cache_write_failed_bytes_total`;
  `/metrics.json` carries `"prefix_cache_writes":{"written_bytes":{<kind>:n},"stored_bytes":{<kind>:n},"failed_bytes":n}`
  after `decode_serial`.
  Unlike the request counters they run from process start whatever turns metrics on, and the routes keep the 503-while-off
  rule. `/props settings.prefix_cache.disk_written_bytes` is that model's own total since its tier opened (`disk_stats`,
  the same sequence-locked publish as `disk_used_bytes`), so an unload and reload restarts it while the process total keeps it.
- <a id="expert-stream-counters"></a>**Streamed-expert counters** (`expert_stats.zig`; from process start like the write
  counters, the routes keep the 503-while-off rule): `/metrics.json` carries `"expert_stream":{"engines":n,
  "cache_bytes":n,"forwards":n,"forward_ns":n,"routes":n,"hits":n,"fill_bytes":n,"fill_ns":n,"ssd_read_bytes":n}` after
  `speculative`. `routes` counts each layer's distinct routed experts once per forward and `hits` those already in the
  expert cache; `fill_*` is what the forwards waited on, `ssd_read_bytes` every read the engines issued, the prefetcher's
  included; `engines` and `cache_bytes` are the loaded streaming models now. A forward that fails is not counted.
  `/metrics`: `sushi:expert_stream_cache_bytes` and `sushi:expert_stream_{forwards,routes,hits,fill_bytes,ssd_read_bytes}_total`,
  `sushi:expert_stream_{forward,fill}_seconds_total`.
- <a id="speculative-and-tier-counters"></a>**Speculative and tier counters** (`spec_stats.zig`, `cache_stats.zig`; like the write counters they run from process
  start, and the routes keep the 503-while-off rule). `/metrics.json` carries, after `prefix_cache_writes`:
  - `"prefix_cache_tiers":{"hits":{"hot":n,"held":n,"ssd":n},"evictions":{...},"evicted_bytes":{...},"hot_bytes":n}`: requests
    whose restored prefix came from memory (`hot`), from a restore point the SSD tier still held in RAM (`held`) or from
    the SSD tier's files (`ssd`), entries each tier dropped to stay inside its budget (and their
    bytes), and the RAM tier's resident bytes. `/metrics`: `sushi:prefix_cache_tier_hits_total{tier}`,
    `sushi:prefix_cache_evictions_total{tier}`, `sushi:prefix_cache_evicted_bytes_total{tier}`, `sushi:prefix_cache_hot_bytes`
    ([engine-prefix-cache](engine-prefix-cache.md#tier-counters)).
  - `"token_cache":{"bytes":n,"hits":n,"misses":n,"evictions":n}`: the prompt token caches of every loaded model
    (`segment_cache.zig`): bytes held now, segments looked up that hit and missed, segments dropped for room. An
    unload empties the model's cache, so `bytes` counts resident models only.
    `/metrics`: `sushi:token_cache_bytes`, `sushi:token_cache_hits_total`, `sushi:token_cache_misses_total`,
    `sushi:token_cache_evictions_total` ([server-tool-calling](server-tool-calling.md)).
  - `"speculative":{"mtp":{...},"dflash":{...},"dspark":{...},"dfly2":{...}}`, one object per drafting mode (MTP: Qwen
    and MiMo heads; DFlash2: GLM; DSpark: DeepSeek; DFly2: Hy4-Flash, two unrelated drafters) with `requests` (that ran a round), `rounds` (one verify forward each), `drafted`,
    `accepted` (drafted tokens the verifier kept, not the always-committed first token of a round) and `plain_rounds`
    (DSpark and DFly2: rounds that carried one verifier row, already inside `rounds`; MTP: planner ticks that ran without a draft,
    outside `rounds`; DFlash2: the same, GLM's ticks that ran without a draft, outside `rounds`). DSpark and DFly2 add `rows`, `{<verifier rows>:
    rounds}`. They are the sums of the figures `[spec-stats]` logs, added once when a request ends
    ([engine-mtp](engine-mtp.md)), also for a request that errors mid-decode (`finishSpecAtCleanup`, once: `Slot.spec_recorded`). Acceptance % is `accepted / drafted`, mean accepted per round `accepted / rounds`.
    MTP's figures include its prompt-lookup rounds (head + lookup), as DFlash2's do; the `[spec-stats]` `per_draft_pct`
    stays head-only. `/metrics`: `sushi:spec_requests_total{mode}`, `sushi:spec_rounds_total{mode}`, `sushi:spec_drafted_tokens_total{mode}`,
    `sushi:spec_accepted_tokens_total{mode}`, `sushi:spec_plain_rounds_total{mode}`, `sushi:spec_rows_total{mode,rows}`.
  - A `requests` row of a request that speculated carries `"spec":{"mode","rounds","drafted","accepted"}`; a plain request
    has no `spec` member.
- `/metrics.json` ends with `"sessions"`, one row per live request (phases `prefill` and `decode`, cap 32; published
  by the inference thread under `queue_mu`, copied by the reader under the same lock — there is no separate
  `/requests` route): `model`, `request_id` (submit sequence; stable across polls of one request, never reused: a continued reply keeps its head's id and shows both parts' tokens),
  `phase`, `prefill` on a prefill row only (`total`, `cache`, `processed`, `time_ms`, the numbers a `return_progress`
  stream's `prompt_progress` carries: a client reads the share read as `processed / total` and the time left as
  `(total - processed)` at `(processed - cache) / time_ms`), `context_tokens` (prompt + decoded; the FULL prompt on a prefill row), `context_length` (the model's
  effective limit, 0 = not ready/unknown), `cached_tokens`, `generated_tokens`, `max_tokens` (the request's own
  output cap), `elapsed_seconds` (age since arrival, refreshed every publish) and `state_bytes` (GPU bytes of the
  slot's own KV + SSM buffers; a restored share stays billed to the hot-cache entry, never to the row; a DeepSeek
  slot's is the model-held state, rows and rings, plus the live restore points).
- A live row's `state_bytes` is at capacity: a ringed layer's ring, each QSA bank by its capacity buffer (never also
  its view), and the ring restore points the slot holds.
- After the live rows come `cached` rows, one per hot-cache entry of every ready model (cap 32, published under
  `digest_mu`): `context_tokens` = `cached_tokens` = the entry's tokens, `state_bytes` its `kv_bytes`. A cached row has
  no request, so `request_id`, `max_tokens`, `generated_tokens` and `elapsed_seconds` are 0.
- An entry a live row restored from is listed once, as that row: the dedupe keys on an internal entry id that
  `/metrics.json` does not emit.
- `/props` `template_fallbacks` counts renders where a `<|im_end|>` model's own chat template raised and ChatML
  answered (other models refuse with 500 `chat template unusable`, uncounted) ([server-tool-calling](server-tool-calling.md#templates)); the count is process-wide, and it is zero when
  every prompt is the checkpoint's own.
- <a id="single-truth-gauges"></a>**The queue gauges are the scheduler's three lists, read in one hold of `queue_mu`**
  (`Scheduler.phaseCounts` -> `Metrics.setPhases`): `requests_waiting` (pending), `requests_prefilling`,
  `requests_decoding`, and `requests_running` = prefilling + decoding, so the four always add up and a queued request
  is never counted as running. `/props` `total_slots` is the answering model's `max_concurrent`.
- **`batched_group_size` is set where a joined forward is dispatched** (`Scheduler.noteJoinedForward`, published once a
  decode tick): the rows of the tick's widest joined forward, plain or the MTP planner's grouped round, 0 for a tick
  that joined none. A new dispatch site calls it; no caller sets the gauge.
- **Histogram bounds**: latency (TTFT, end to end, prefill, decode) to 300 s, prompt and generation tokens to
  1,048,576, so a long-context request lands in a bounded bucket.
- `/props` `memory.peak_bytes` on a ledger load is the most the ledger ever committed (`Ledger.peak`), the same
  account `active_bytes` reads: it is never below `active_bytes`. Other loads report the allocator's peak.
- `/props` `memory` also exposes process-wide `process_active_bytes`, `process_peak_bytes` and `process_metal_bytes`
  (`gpu_mem.activeBytes`, `gpu_mem.peakBytes`, `gpu_mem.metalAllocated().metal`) alongside the per-model `ledger`,
  both with a model loaded and headless.
- `/props` `settings.drafter` names what drafts: `dspark`, `dfly2` or `dflash2` for an arch whose head is its own
  drafter, `dflash` for a loaded DFlash drafter, else `none` (an MTP head is `settings.mtp`'s). A request's
  `<drafter>=enabled (streaming, depth=N)` line and the load's `[mtp] on (source), drafting with DSpark` say the same.
- `/props` `settings.loop` (and `/v1/models` `meta.loop`, and each model row's `loop` in `GET /v1/settings`) reports
  arch-neutral looped-decoder status: `{"supported":bool,"exit_supported":bool,"baked_available":bool,"active":bool,"depth":int,"trained_passes":int,"cd_omega":number,"cd_ref":"prev"|"first","exit_cos":number,"source":"flag"|"model"|"default"}`.
  `baked_available` probes `<model-dir>/loop/` (`loop.json` or `loop_adapter_mlx.json`) only when `supported` is true
  (`arch_flags.supportsLoop`, which requires both a loop-capable architecture and a Sushi Cooler-eligible pack/load — STQ
  packs, Qwen3.8 BF16, or DeepSeek-V4.1 FP8+MXFP4 checkpoints without an MLX opt-out); non-loop architectures and legacy
  MLX packs/opt-outs (such as affine-EXL3 Qwen3.8 or `*_cooler: false`) never probe the filesystem and report
  `supported: false, exit_supported: false, baked_available: false, active: false` on loaded and unloaded rows alike.
  `exit_supported` is true only when `supported` is true and the architecture declares `supports_loop_exit` (DeepSeek-V4.1);
  `exit_cos` reports the live adaptive early-exit threshold (`1` when off, `(0, 1)` when active).
  Default-off invariant: without launch `--loop` / `--loop-depth >= 2` or per-model `loop: true` in `model-settings.json`,
  looping stays off (`active: false`, `depth: 1`, `source: "default"`). Launch flags (`--no-loop` / `--loop off`, `--loop [<dir>]`,
  `--loop-depth`, `--loopcd-omega`, `--loopcd-ref`, `--loop-exit-cos`) outrank `model-settings.json`.
- A live `sessions` row carries its restored tokens (`cached_tokens`) from the moment the restore lands, before the
  prefill's first chunk; every settled reader (usage, timings, metrics, request log) reads `slot_outcome.settledCachedTokens`,
  which is 0 until prefill completes (`prompt_tokens > 0`).
- `/props` `memory.total_bytes` = the machine's physical RAM (`hw.memsize`), the ceiling the Compact view's Memory tile and chart measure against.
- `/props` with no model loaded (a cold boot, an unload) carries the same `memory` keys as one with a model, from one builder (`renderMemoryObject`), `max_safe_context` 0.
- `/props` `memory.kv_cache_bytes` = the current model's hot-cache residency + every live slot's state + the state the
  current model keeps between requests for the next one (DeepSeek's parked rows and live restore points; a live slot
  of the model bills them instead), published each tick with or without `--metrics`; a donated checkout's buffers,
  which the entry bills until release, count once.

## SSD prefix cache and settings (`/v1/prefix-cache`, `/v1/settings`)

All four routes sit behind `--api-key` like the other admin routes, and a request carrying a foreign `Origin` is a 403
(`crossOriginRefusedForPeer`). Code: `src/prefix_cache_admin.zig`, `src/settings_api.zig`.

- `GET /v1/prefix-cache`: `{root, volume:{name,path,free_bytes,total_bytes}|null, total_bytes, namespaces:[{id, bytes, entries,
  newest_mtime (unix s), model|null, stale, held_by_other_process, tier:{used_bytes,cap_bytes,entries,written_bytes}|null}]}`.
  A namespace is a `<16 hex>` directory of the cache root (`SUSHI_PREFIX_CACHE_DIR`, else `~/.sushi/kv-cache`) holding
  `e<id>` entry directories (a private `p<pid>-<n>` root inside it counts too). `bytes` is the apparent size (the sum of the
  files' lengths, not disk blocks) with a hard-linked file counted once; `entries` counts entry directories with a `meta.json`. `model` is the loaded model whose
  tier lives there (and `tier` its live numbers, published by the inference thread); `stale` means no loaded model uses it
  and no other server holds its lock, or the lock of a private `p<pid>-<n>` root inside it (`held_by_other_process`). A symlink or a folder that is not a namespace name is never listed.
  `tier.written_bytes` is cumulative since the tier opened; a client takes the write rate between two polls.
  `tier.used_bytes` (and `/props` `disk_used_bytes`) is what the tier's files hold on the volume less the one record an
  empty content-addressed layer keeps (its snapshot's state record), so a cleared tier reads 0.
- `POST /v1/prefix-cache/clear` `{"scope":"model","model":id}` | `{"scope":"namespace","id":"<16 hex>"}` | `{"scope":"stale"}` | `{"scope":"all"}` answers `{scope,
  freed_bytes, model_freed_bytes, model_entries_removed, stale_freed_bytes, stale_namespaces_removed,
  skipped_live_namespaces, refused_symlinks, busy_models}`. `model` empties that model's tier on the inference thread (its
  sole owner): staged writes are fenced, the index, `total_bytes` and the files go together, and the tier takes new writes
  at once. It is refused with 409 `model_busy` while a request holds the model (retry; it is not queued), and 409
  `model_not_loaded` for a model without a tier. `stale` deletes the namespace directories no loaded model uses, each under
  the namespace's gate and the root's lock (a root another server holds is skipped; a tier that loads meanwhile waits for the gate), and never follows a symlink out of the cache root. `all` is both,
  with busy models listed and left alone. A `model` scope needs a string `model` (400 without one: the empty id would
  mean the default model). `namespace` deletes exactly that namespace directory under the same locks as `stale`, so a
  namespace another server holds is skipped (`skipped_live_namespaces: 1`, nothing removed) and a symlink is refused;
  it answers the `stale_*` fields of the namespace it removed, 400 for an id that is not a namespace name, 404 for
  one not in the cache and 409 `namespace_in_use` for one a model of this server owns while it loads, serves or
  unloads (use `model`); `stale` keeps those namespaces, and `all` lists a loading or unloading model as busy. A load
  publishes its tier's namespace when it attaches the tier, and the disk-stats publisher leaves a loading or unloading
  model's snapshot as it is, so that model owns its namespace until it is unloaded.
- `GET /v1/settings` reports `~/.sushi/model-settings.json` as the page edits it: `server.max_request_mb` (`file`, `default: 128`, `min: 1`, `max: 1024`, `source`, `locked: false`, `applies`; null resets to the default), `server.wired_margin_gib` (the same shape with `default: 0`, `min: 0`, `max: 32`, and `flag`, `locked: true` when `--wired-margin-gib` is given), `server.models_dir`,
  `server.hf_cache` (boolean, `default: false`, `file`, `flag`, `path` for the resolved HF Hub cache directory or null, `source`, `locked`, `applies` `"models are rescanned at once"`; `--hf-cache` pins it and reports `flag: "--hf-cache"`),
  `server.update_check` and `server.pack_update_check` (booleans, `default: true`, `file`, `flag`, `source`, `locked`;
  `--no-update-check` pins both and reports `flag: "--no-update-check"`; a change reaches the check loops at once, no
  restart), `server.skip_mem_preflight` (the same fields, `default: false`; `--skip-mem-preflight` pins it and reports
  `flag: "--skip-mem-preflight"`; the next load reads it, no restart), `server.continue_after_thought` (boolean, `default: true`, `file`, `flag`, `source`, `locked`, `applies` `"applies at once"`; `--no-continue-after-thought` pins it and reports `flag: "--no-continue-after-thought"`), `server.max_concurrent` (integer `1..32` (`sched_policy.MAX_BATCH_GROUP`), `default: 1`, `file`, `flag`, `source`, `locked`, `applies` `"applies to each model's next load; a model's own value outranks it"`; `--max-concurrent` pins it), `server.ban_script` (choice `"off"|"cjk"`, `default: "off"`, `choices`, `file`, `flag`, `source`, `locked`, `applies` `"applies at each model's next load"`; `--ban-script` pins it; edited under Settings › Advanced), `server.port` (an integer 1-65535: `file`, `flag` as typed when `--port` pins it, `default: 12345`, `source`,
  `locked`, `applies` "the next start; a running server keeps its port"; the port a server binds without `--port`, and what
  sushibar and `sushi launch` target) and
  `server.prefix_cache_disk_gb` (`file`, `flag` when a launch flag pins it, as typed: `models_dir` whole, the size in the
  flag's own syntax such as `512MB`, `source` `flag|file|default`, `locked`; the size also carries `effective_bytes`, the
  largest running tier's cap or, with none running, the ask; `ask_bytes`, the number the next load starts from; `default_bytes`, the size an unset key asks for (a load may
  take less to fit its context or the free space); and
  `running_tiers`, `[{model, cap_bytes, used_bytes}]`), `server.prefix_cache_mem_gb` (`file` 0..512 with `max_decimals: 1` or null, `flag` when `--prefix-cache-mem` pins it, `source`, `locked`, `ask_bytes`, `default_bytes: 0`, `min: 0`, `max: 512`, `max_decimals: 1`, `applies`: `"applies at each model's next load; a model's own value outranks it"`), `gpu_limit` (null when the RAM is unknown: `total_ram_bytes`;
  `iogpu_mb`, `global_user_wire_bytes`, `user_wire_bytes`, the three sysctls as they read on this request, `iogpu_mb` 0 =
  the macOS default; `in_use_mb`, the GPU limit this process read at start; `standard_mb`, the RAM less 4 GiB; `command`,
  the one `sudo sysctl` line that sets all three to it; `applies`), the
  `model_keys` metadata (type, range, choices) and, per registered model, each key's `file` value, `flag`, `source` and
  `locked`; a saved value the loader ignores (out of range, or the wrong type) has `file: null`, `source: default` and `invalid: {key, value, expected}`, which the page shows on the key's row. A pinned model key reports its value alone; and `effort`, the thinking-effort tables ([Effort tables](#effort-tables)). `POST /v1/settings` takes `{"server":{key:value|null}}`, `{"model":id,"set":{key:value|null}}` and/or `{"effort":{...}}`; null removes
  a key. Each model row also carries `keys`, the keys that apply to that model (`model_settings.applies`, the same gates
  the loader's ignored-key log lines use: `memory_budget_gb` and legacy `ssd_budget_gb` need expert streaming (setting both on the same model is rejected with 400 `invalid_setting`; `memory_budget_gb` carries `max_decimals: 1` for 1-decimal-digit GiB values `0.1..512.0`), `engram_cache_rows` accepts `"off"` (alias `"0"`) or one of the model’s row choices. The model’s `limits.engram_cache_rows.bytes` maps each choice and `auto` to the row-cache bill in bytes. For scaled tables, `disk_bytes` includes inline scales and `limits.engram_resident_scales` gives `on_bytes` and `auto_on` (false for DeepSeek, so Auto uses `disk_bytes`). Only tables with e8m0 scales support the boolean `engram_resident_scales`. Both apply on reload. Send `null` to remove either saved override. See [Engram settings](usage.md#engram-settings).
  `ssd_prefetch` applies to architectures with an expert prefetcher (`deepseek_v41` and `hy_v4_flash`) on STQ packs, `ds41_cooler` (DeepSeek-V4.1; reports `--ds41-mlx-engine` when pinned) and `qwen_cooler` (Qwen3.8; reports `--qwen-mlx-engine` when pinned) turn Sushi Cooler on or off (these MLX opt-out settings are temporary in `1.x` before Sushi 2.0 removes MLX),
  `kv_quant` is disabled under `model_settings.unavailable` when `fit.prefetch` is true (`deepseek_v41` and `hy_v4_flash`), `vision` needs a tower), and `loaded_with`,
  null while the model is not loaded and otherwise `{key: value|null}` for every key: the file value the load stamped
  (null: the file had none then), in the shape of `settings.<key>.file`, so a page tells "saved differs from loaded".
  Each model row also carries `rope`, what its own `config.json` declares before any setting or flag (`method`
  `native|yarn`, `factor`, `native` window, `window`; null when unreadable), which the page's Context extension control
  uses to preview the window and RoPE a choice gives; `yarn_factor` (`"1"|"2"|"4"`, where `"1"` / `"off"` / `"native"` resets to native RoPE, Qwen only) is locked, with the flag
  `--config-overrides`, while that flag names the RoPE or the window.
  A ready model's row also carries `defaults`, `{key: value}` for the keys whose unset value the server can state (null while the model
  is not loaded): `settings_api.resolvedDefaults` reads it from the loader's own resolvers on the config with the file's values and the
  launch flags cleared, so it is never a flag's value. `ctx_size`, `memory_budget_gb` and `ssd_budget_gb` are absent (measured at load); `max_tokens` is
  the model's own default, else the engine's 32,768. A page writes "Default (value)"
  from it and a bare "Default" when a key is absent.
  Each row also carries `limits`, an object holding an entry only for a key the model constrains (`model_settings.limit`, read
  from the same `Fit` the loader's gates use): `disabled: true` (the loader ignores the key; every key missing from `keys` has
  one), `choices` (the subset a choice key takes: GLM's `kv_quant` is `off|6|8` and Hy4-Flash's is `off|8` per `hy4_flags.kv_quant_choices` and `kvQuantRequestRefusal`, the widths their latent caches store), `max`
  (`ctx_size`: the model's context window, YaRN-aware) and `unset: ["memory_budget_gb", "ssd_budget_gb"]` (a key the pack ignores while a memory/SSD
  budget makes it stream, because its MTP head cannot run then; `ssd_budget_gb` also sets `unset: ["memory_budget_gb"]`), each with a one-sentence `why`. A POST for a model refuses
  with a 400 `invalid_setting` naming the key and the reason a non-null value of a disabled key, a choice or integer outside
  its limit, and a set key whose `unset` fails against the file plus the request; removing a key and any value
  already in the file pass, and the loader still never refuses a load over the file. Not in `limits`: bounds that need the
  machine's memory or the pack's weight bill (the smallest `memory_budget_gb` / `ssd_budget_gb`, a tower beside a small budget, the memory-safe
  `ctx_size`); the load refuses those by name.
  `kv_quant` is a choice name (`off`, `4`, `6`, `8`) wherever it is read or written; a request may say `0`, `16`, `"16"` or `"off"`
  and the file stores `"off"`. Unknown keys are a 400 `unknown_setting`, a bad value a 400 `invalid_setting`, a `models_dir` that is not a readable
  folder a 400 naming why (`models_dir: <the picker's reason>`), an unknown model a 404, a settings file that is not a JSON object a 409; every key is checked before anything
  is written, and the write is a temp file plus rename (through a symlinked settings file, to its target; a model section is found
  without regard to a trailing slash in its key). A key a launch flag pins is still written (it applies at a start
  without the flag) and reported with the flag's source; `--prefix-cache-disk` and `--prefix-cache-mem` lock both the `server` key and every model's own key. Per-model keys include `prefix_cache_disk_gb` (whole GiB `0..1048576`; `0` = SSD off, `null` = inherit `server.prefix_cache_disk_gb`) and `prefix_cache_mem_gb` (`0..512`, `max_decimals: 1`; `0` = RAM off, `null` = inherit `server.prefix_cache_mem_gb`), stamped at load so they apply at the model's next load (the page offers the reload), and the looped-reasoning keys `loop` (bool; `true` enables baked `<model-dir>/loop/`, `false` forces off, `null` = default off), `loop_depth` (integer `1..8`), `loop_cd_omega` (finite number `0..4`), `loop_cd_ref` (`"prev"` | `"first"`), and `loop_exit_cos` (`0.95..1`, `max_decimals: 3`; `1` = off, gated to architectures where `supports_loop_exit` is true, currently DeepSeek-V4.1 on Sushi Cooler), gated to architectures where `supports_loop` is true and a baked or active loop adapter is available (out-of-range values, `NaN`, unknown `loop_cd_ref`, or non-null writes on unsupported/adapterless models return 400 `invalid_setting`; `null` clears cleanly; changes take effect on the model's next load/reload). Saving `server.prefix_cache_disk_gb` (> 0, unlocked) resizes running tiers that inherit from the server at once (skipping loaded models with an explicit per-model `prefix_cache_disk_gb`), and every later load, cold loads included; the answer says "applied to the running tiers" only when a tier was resized, else "applies at the next model load"; 0 and removal apply at the next load. Saving `<model>.prefix_cache_disk_gb` (unlocked) on a loaded model with an active `DiskTier` (`namespace != 0`) and an explicit positive effective disk ask (a positive per-model cap, or clearing to `null` while `server.prefix_cache_disk_gb` is explicitly > 0) resizes that model's `DiskTier` immediately (`applied.model: "applied to the running tier"`) and updates its live override so no reload is needed; `0 <-> >0` transitions, clearing back to default automatic sizing (when `server.prefix_cache_disk_gb` is unset), and `prefix_cache_mem_gb` edits apply at the model's next load (on a loaded model whose SSD tier was declined at load, saving `<model>.prefix_cache_disk_gb` updates the live override and triggers a re-arm check immediately). `models_dir`
  triggers a rescan that adds the folder's models, also on a `--model`-only server, and says how many added (a rescan
  also drops an unheld model whose folder is gone; the boot discovery follows it at the next start).
- The page shows both in its **Models** (`/models`: a list with a detail form per model: size, load/unload, settings, a
  model's cache) and **Settings** (`/settings`: SSD cache size and use, per-namespace rows with their own Clear, the clear
  buttons, models directory, version) views. The page is served by the same build as the API, so it reads these fields
  without fallbacks: per model `keys` (which settings the model has), `loaded_with` (what the loaded model started with,
  for the reload prompt) and `limits` (per key: `disabled`, `choices`, `max`, `unset`, each with a `why`
  the page shows on the row; a key outside `keys` with a `disabled` limit shows greyed in Advanced), `kv_quant` as
  `off|4|6|8`, `server.*.flag` as the flag's own text, `server.prefix_cache_disk_gb.ask_bytes`, and `POST
  /v1/prefix-cache/clear {"scope":"namespace","id":...}`. A `flag` is printed as the server sends it: a text starting with `--`
  is the flag's whole spelling, anything else is the value the page puts after the flag's name; a locked
  choice shows the choice the spelling names, else "Set at launch". The Settings page's "Automatic update checks" card is a Default (On) / On / Off group per check.
  Each server setting's badge is `Now`, `Next load` or `Next start`, read from its `applies` sentence; a setting row has no
  Default badge. A Settings box shows Save only while it differs from the file, and an emptied box says "Use default" and sends
  `null`. A refusal shows on the setting's row (labels, never keys), not as a toast; while the server cannot be reached the dimmed
  Models and Settings areas are `inert`. A load toast names the models the server unloaded to fit it. The Settings write rate is the difference of two `tier.written_bytes` polls per namespace (no
  `/metrics.json` read, which is 503 while metrics are off). Guards: `tests/test_prefix_cache_admin.sh`,
  `node tests/test_webui_admin.cjs` (pure functions), `node tests/test_webui_admin_ui.cjs` (the tabs against a stub).

## Downloads (`/v1/downloads`)

Behind `--api-key` like the other admin routes, a foreign `Origin` is a 403 (`crossOriginRefusedForPeer`), and every method is
answered before any model resolves, so a headless server with no model serves them. `POST /v1/downloads` from another
machine is a 403 unless the server has `--api-key` (`download_progress.startRefused`). Code: `src/downloads.zig` (routes,
catalog, thread) and `src/download_progress.zig` (host tier: names, space, byte accounting, speed).

- `GET /v1/downloads[?refresh=1|?background=1]`: `{ram_bytes, ram_gb, update_check, dest:{path, source:
  flag|file|default, locked, volume, free_bytes, total_bytes}, catalog: loading|ready|offline, refreshing,
  packs:[{repo, name, tag, size_bytes|null, tier_gb|null, fits|null, streams_experts, recommended, installed,
  path|null, partial_bytes|null, update:{current,latest}|null, launch|null}], jobs:[{repo, dest, phase, stopping, files,
  file_index, total_bytes, done_bytes, file:{path,size,done}|null, speed_bps|null, eta_s|null, message|null}]}`.
- The catalog is the `cli.aliases` table (the enabled archs' `packs` rows), then the org's public repos named `-Sushi-` from `/api/models?author=beamster`
  whose name is plain `[A-Za-z0-9._-]` (a pack published after the build: no tier, so `fits` null). Sizes are `sushi
  list`'s (`?blobs=true`); a repo the API answers 401/403/404 for is left out; with no answer at all the known packs stand
  with null sizes and `catalog` `offline`. It is built on a background thread, at most every 10 minutes (1 minute while
  offline, at once with `refresh=1`), so the answer never waits on Hugging Face; a finished download clears its own
  row's `update` without asking again. `fits`, `tier_gb` and `recommended` are `sushi list`'s rules (`verdictFor`,
  `recommendedAlias`) on `hw.memsize`; `streams_experts` marks a pack whose tier is for streamed experts (DeepSeek).
  `update` is `pack_update.checkPack` for a downloaded pack. With the automatic checks off (`--no-update-check` or
  `server.pack_update_check: false`; `update_check` false) a `background=1` GET (the page on another tab) starts no
  catalog refresh, the open list fetches the catalog only on its first look and on `refresh=1` (Check), and only
  `refresh=1` looks up an installed pack's update.
- `installed` looks in the destination and the boot roots (`catalogPackPath`, both layouts); `partial_bytes` is a
  destination folder that is there but not complete, null while that pack downloads. `launch` is `sushi serve --model
  '<path>'` plus the flags of the pack's recommended launch in [usage](usage.md#recommended-launch)
  (`Alias.serve_flags`), only for a downloaded pack in the table; the page does not show it.
- `dest` is the Models tab's models folder: the first `--model-dir` (locked), else `server.models_dir`, else
  `~/.sushi/models`; a new pack lands in `<dest>/beamster/<repo>`, an update in the folder it is installed in.
- `POST /v1/downloads {"repo":"beamster/<repo>"}` takes only a pack the catalog lists, under the catalog's spelling
  (404 otherwise, 400 for another org or a name outside `[A-Za-z0-9._-]`, `.` or `..`), and answers 202 `{ok, queued,
  repo, dest, warning}` (`queued` false when that pack is already queued or running). An update of a loaded pack (loading,
  ready, or unloading: its drain still serves and may refuse the unload) is a 409 `model_loaded` naming the model to unload; the other way round, a load of a pack folder a queued or running
  download or update fills (`POST /v1/load-model`, or a request naming the model) is a 409 `pack_downloading` naming the
  pack, since the pull replaces its files one by one; any folder `pack_state` says cannot load (a stopped or failed
  pull's `.pull-incomplete` marker, a sealed file since replaced, an unreadable record, weights still `.partial`) is a 409
  `pack_downloading` too, carrying the state's reason, which says to resume it on Downloads or `sushi pull` it. The boot asks
  the same gate: a `--model` folder it refuses ends the boot, non-zero, with the reason in the log, as a failed startup load does. Both checks run under the registry's mutex (`load_gate`), so
  neither slips past the other. A new pack whose listed bytes, less the files its folder already holds at their size
  (links followed, `hf_pull.bytesPresent`), would leave less than a twentieth of the volume (at least 4 GiB, the SSD
  cache's reserve) is a 507 `insufficient_storage`; under a tenth free it carries a `warning`. The download checks again before it writes, against the listing: the listed bytes
  less the files already at their size and the partials of the others (`hf_pull.bytesPresent`); one that needs nothing
  more writes nothing, so it passes however full the volume already is.
- One download runs at a time on a thread `downloads.zig` owns (never the inference thread or a connection thread),
  through `cli.pullRepo`: same manifest, content-id skip, `curl -C -` partials and verify-before-rename as `sushi pull`.
  `phase` is `queued|listing|checking|downloading|verifying|done|failed|cancelled`; `done_bytes` counts finished files and
  the partial in flight; `speed_bps` is the average over the last 5 s of the samples each GET takes (a resumed partial is
  not speed); `message` is the pull's error line (a checksum mismatch names the file). A finished pack rescans the registry and is listed by its own folder when no root
  the server walks holds it (a `--model`-only server lists the pack it downloaded, and no other folder); its job reports `done` only
  after that, so a `/v1/models` read on `done` lists it.
- `POST /v1/downloads/cancel {"repo":...}` drops a queued pack or stops a running one: `stopping` is true until it
  reports. The curl in flight — the tree listing, the revision lookup or a file download — gets SIGTERM (its pid is
  held unreaped until the job clears it, so the signal never reaches another process), the hash of the files on disk
  stops between files, and a file already being verified finishes its verify. Every request a pull makes is bounded:
  its connect, a transfer under 1 KB/s for a minute, and, for the listing and the revision, 30 s per attempt. The partials
  and `.pull-incomplete` stay, so a later start resumes, after a restart too (the queue is in
  memory; the folder is the state). Server shutdown stops the curl the same way and refuses new starts (503). A Stop sent after the pull finished, while its pack is being registered, answers 409 `download_finishing` (the job then ends `done`); a Stop that landed before that point ends the job `cancelled` (its 200 removes nothing: a pull whose files finished keeps them). A server stop ends a pull whose files finished `done`, its revision recorded; only its registration waits for the next boot's discovery.
- The page's **Models** tab draws it as its **Available** list (an Installed | Available switch in the tab's head;
  `/downloads` is the list's own URL): per pack the size, Recommended for this Mac, Needs N GB (with
  `sushi list`'s words: "may stream (--memory-budget-gb)", or the streamed tier for DeepSeek; a click asks first), Downloaded
  with Open (the pack selected in Installed, where it loads), Update, Resume for a partial folder, and for a running
  download a bar, bytes, speed, time left and the file in flight; Stop shows "Stopping…" until the job reports. It polls
  every second while a download runs or the catalog loads, every 5 s otherwise, and writes no node on an unchanged
  answer; on Installed a running download polls every 2 s and shows its percent on the switch. From another tab it asks
  (`background=1`) 3 s after the page opens and then every 30 minutes (every 5 s while the catalog loads); a pack (or a
  pack's update) missing from `localStorage` `sushi-seen-packs` puts a dot on the Models tab (its name reads "Models,
  new packs") and on Available until the list is shown. Only a ready catalog seeds or marks the list, the first one
  silently; with the automatic checks off there is no dot and no background ask after the first. Removing a pack is not
  offered. Guards: `tests/test_downloads.sh`, `node
  tests/test_webui_downloads.cjs`, the `downloads:` tests (download_progress.zig, downloads.zig, http_conn.zig).

## Chat page (`GET /`, `GET /chat`, `GET /dashboard`, `GET /models`, `GET /settings`, `GET /downloads`)

- Design rules (tokens, salmon accent, motion, logo, tooltips): [server-webui](server-webui.md).
- Served as one self-contained HTML document assembled and validated at build time from modular sources under `src/webui/`
  (`build/webui_gen.zig` + `src/webui/manifest.json` -> `src/webui.zig`, CSS, JS and the logo inline, no external fetch) via `@embedFile`,
  and served as `text/html; charset=utf-8`. Any other method on those six paths is a 405 answered BEFORE
  model resolution, so it can never cold-load a model. `GET /dashboard` serves the same page and is open under
  `--api-key` like the other UI paths. Guards: `tests/test_webui.sh`, the `chat page:` and `dashboard page:` tests.
- The root `/` lands on the Dashboard (`viewOf` maps it there), `/chat` is the chat. A **Dashboard | Chat | Models | Settings** navigator in the top bar, each tab a small icon beside its label (the icon
  alone on a phone, 640 px and under), switches the views of that one page in place (`history.pushState`,
  `popstate` for Back/Forward). The chat panel is hidden with `inert` and `visibility`, never detached, so the open
  conversation, a streaming answer, the composer, the scroll position and the API key overlay survive a switch.
  Cmd+1..4 (Ctrl+1..4 off a Mac) click the four tabs in that order, so unsaved Models/Settings edits still ask; they do
  nothing behind the API key overlay or an open dialog. A browser that reserves those keys for its own tabs keeps them.
- **One reader of `/v1/models`**: `modelStore` (main script) polls it (30 s on Chat, 5 s on Dashboard and Models, 4 s
  while the server is unreachable, 2 s while a load is pending) and notifies subscribers (top-bar status, chat model list, dashboard strip, Models tab) only
  when the answer changed; no timer runs while the tab is hidden, and loads and unloads go through its `act`. There is
  no separate `/health` poll. A non-OK answer other than 401 is a server error (the top bar reads Server error and Models names the message); only a failed fetch is Offline. `confirmAction` is the one confirmation dialog (destructive buttons name the bytes they free).
- **The chat model picker follows the loaded model**: the model the user picked in this page session; else the shown one if it is loaded, else the first loaded model (a model still loading counts); else the model the server last reported loaded (`sushi-last-loaded`, kept by this browser); else none: the picker reads "Choose a model", the status says so, and Send asks for a pick instead of loading a guess. A pick is never stored across page loads, because a send to an unloaded model cold-loads it and evicts the loaded one.
- The dashboard (ported from @cosmic-quokka's contribution, #55) polls this server's own `/metrics.json`,
  `/v1/models` (through `modelStore`) and `/props` with the chat's stored API key as `Authorization: Bearer`, at 2 s or slower. The live
  charts need metrics: without them the page says so, shows a **Turn on live statistics** button (only while `/metrics.json` answers
  503; it `POST`s `/metrics/enable` with the chat's key, then polls at once, so the charts start without a reload and the
  button goes away; a refusal leaves the button and says why), and the page says metrics are off instead of drawing empty charts. While hidden it polls only
  `/metrics.json`, and only when no chat request is in flight and the browser tab is visible. Switches and tab
  returns keep the 2 s minimum between polls; a transient error backs off (2 s doubling, up to 30 s), while a 503 or
  401 stops the hidden poll until the dashboard is shown again. It follows the chat's
  theme. The GPU chart (Compact and Advanced) draws the utilization and the clock as a share of `gpu_clock_max_mhz` on one 0 to 100% axis (idle windows are gaps in the clock; its tooltip gives MHz) from the history's `gpu_pct` and `gpu_mhz`; with `gpu_clock_max_mhz` 0 it draws utilization alone, drops the clock from its legend and says the clock is unavailable. Guard: `node tests/test_webui_dashboard.cjs` (headless Chromium through Playwright; skips if absent).
- **Compact and Advanced**: a header toggle (remembered in `localStorage` `sushi-ui-mode`, Compact the default) switches
  the page's detail level through `body[data-mode]`. Compact shows what is loaded, decode and prefill tok/s, memory used and
  available, the SSD cache's use and the request count as big tiles; Advanced adds the sessions table and the tile strip
  (models live on the Models tab). The charts are one grid for both views (next bullet). Elements only
  Advanced shows carry the `adv` class, Compact-only ones `cmp`; the Models and Settings views hide their expert rows
  and columns the same way, and a model's settings form lists every key it has in Advanced but the common five in
  Compact. The Advanced switch builds no Advanced DOM while Compact is shown.
- **The dashboard's charts come from the server's history**, not from the page's own polls: each poll asks
  `/metrics.json?since=<last sample time>`, appends the new samples with decode and prefill rates taken between neighbouring
  samples (`historyRates`), and plots at the server's `t_ms`. A tab in the background does not poll, and on return the next
  poll fills the whole interval in; two samples more than 7 s apart (the server was down, or the ring was cut) are drawn as a
  gap, never joined. A wider window than the one shown asks for everything again (`since=0`), also while paused. A change
  made during a poll in flight is polled for as soon as that poll ends. `history.started_ms` is the process start: a
  different value is a restart, which draws a marker at that server time, drops the old server's request dots and last-request
  tiles and shows "Server restarted at ..." for a minute. Uptime reads from it. All times on the charts are the server's clock.
- **Per-request log**: the same call returns `requests`, one entry per finished request after `since` (`request_id`, `t_ms`,
  `prompt_tokens` computed, `cached_tokens` restored, `prefill_seconds`, `generated_tokens`, `decode_seconds`, `outcome`).
  A request is sent again until a history sample passes it, so the page keeps the ones it has seen by `request_id@t_ms`.
- The **Compact view** shows a status strip (model, Idle / Reading prompt / Generating / Waiting (requests only queued), or Ready while metrics are off, uptime from the process start),
  five tiles and three charts. Prefill and decode are separate charts with their own scales. A request's prefill speed is its
  computed prompt tokens over its `prefill_seconds`, one dot per finished `ok` request at its own `t_ms`; the tile shows the
  latest, or the mean since start until one is seen. A request that restored more than it computed is a hollow dot labelled
  "N computed, M restored" (the time includes the restore, so it is no prefill speed) and never feeds the tile; a partly
  restored one reads as a lower bound. Decode is the history's rate with idle samples drawn as gaps; the tile reads live while
  generating, else the last request's `generated_tokens / decode_seconds` (any length). Offline, the tiles read "-" with
  "server unreachable" and the charts dim. The SSD tile reads "-" while no model is loaded. A gridline's label prints its
  value exactly (1.875k, 0.75), and a duration rounds before it picks its units (2m 0s, never 1m 60s). The charts answer
  a tap (the nearest point; a tap elsewhere hides it) and the arrow keys (the canvases take focus; Escape hides).
  The Decode and Prefill tiles of both views are the same function (`speedTiles`).
- **Dashboard charts** (`#dashCharts`, one `.chart` card per `data-chart` id, every card half the row from 900 px and one per
  row below), fifteen of them: canvas time series (prefill, decode, requests stacked as generating, reading the prompt and
  waiting with batched as a line over them, GPU, memory stacked as MLX active, MLX cache and other under the machine
  ceiling, draft acceptance) and cards of bars, columns and histograms built from the `/metrics.json` counters,
  histograms, `decode_serial`, `speculative`, `prefix_cache_tiers`, `expert_stream`, `sessions` and the request log: prefix cache reuse
  (the share of prompt tokens restored, cached vs computed tokens per request, requests that reused, hits by tier),
  storage (hot and SSD use, evictions per tier), writes by kind, request outcomes, response time (the average request as
  one bar of waiting, prefill and decode, then TTFT and end-to-end per bucket), prompt and output length side by side per
  bucket, serial-decode reasons, the block drafters' (DSpark, DFly2) rows per round, and expert streaming (`data-chart="experts"`). The draft acceptance card is one dot per request whose log row
  carries `spec`, with a row per drafting mode under it (acceptance and mean accepted per round, DSpark and DFly2 plain-round
  share); the dots alone say when nothing drafted or the server does not report it. Each bar row prints its exact value and has a tip (`data-tip` text). A card's bar
  rows (and the cached-vs-computed columns) are one Tab stop the arrow keys, Home and End walk; a poll that changes them
  updates the same nodes when the content keeps its shape, else hands the focus to the same place (`setHtml`, `rove`). A histogram takes the focus and the arrow keys step its buckets.
  Each card is a `role="group"` named by its picker title. A card under 440 px wide (container query) puts each bar
  under its label and value and labels every other bucket. A member the server does not export
  (`speculative`, a histogram, `prefix_cache_writes`) reads "Not reported by this server", never as zero; with no model
  loaded the hot tier reads "-", not "off"; a rejected request is no column of the cached-vs-computed chart; an empty
  histogram says so. The open picker's ticks follow the view when Compact/Advanced changes the default. A count
  chart (Requests) puts gridlines on whole numbers only: a step of 1, 2, 5, 10, 20 ... with at most four. A card that is
  hidden is not filled. A **Charts** button opens the picker, an inline panel above the page body that pushes the page
  down (config mode): tick charts on or off, Reset, Done. While it is open each chart shows a strip: drag it onto another
  chart (pointer events, so a finger works too; `touch-action: none` on the strip) or use its arrow buttons, which keep
  the focus ([server-webui](server-webui.md#dashboard-config-mode)). The choice is `localStorage` `sushi-dash:charts` (`{order, hidden}`), a browser preference and no server
  setting; until one exists Compact shows prefill, decode, GPU and memory and Advanced shows all but the block drafters' rows per round.
  A stored choice that names a card since merged (`memsplit`, `specmodes`, `cachetok`, `ttft`, `e2e`, `ptok`, `otok`)
  reads as the card that replaced it, at the first place of any of its parts, hidden only when all of them were; the
  migrated choice is stored back (`migrateLayout`). The hot tier's bytes are
  the server's `prefix_cache_tiers.hot_bytes`. The prefix cache writes chart shows the `prefix_cache_writes` totals:
  bytes per kind, the rate between the last two polls (absent on the first poll and across a restart), bytes written per
  byte now on disk (the sum of every ready model's `/props` `disk_used_bytes`, refreshed every 15 s) and the failed or
  dropped bytes. A server without the counters shows "Not reported by this server". Logic: `prefixWrites`,
  `renderCards`, `acceptChart` and the layout block in the dashboard script, guarded by `tests/test_webui_prefix_cache.cjs`
  and `tests/test_webui_dashboard.cjs` (`chartPicker`, `chartExtras`).
- The right sidebar's "Prompt cache (SSD)" section is a bar meter of `/props` `settings.prefix_cache`
  (`disk_used_bytes / disk_bytes`, "<used> / <budget> GB" and the entry count beside it). It is read after each reply
  and again 2.5 s later (the server stores a turn's entry after answering) and stays hidden while `disk_bytes` is 0.
- It speaks only the public API: `/v1/models` for the picker (`vision` or an `image` input modality shows the attach
  button), `/v1/chat/completions` streamed with `include_usage` (the
  readout is the final chunk's `usage` + `timings`), `reasoning_content` shown collapsed. Stop aborts the fetch; the
  server cancels on disconnect.
- `POST /v1/slots/cancel {"id": <request_id>}` stops an in-flight slot (pending, prefilling or decoding) by its request id:
  the slot is marked cancelled, its prefill or decode loop breaks at the next chunk/token boundary, and its allocated memory
  is returned to the pool. Answers `{"ok":true}` (200), `400` on invalid payload, or `404` when no in-flight slot matches the id.
  The dashboard's **Sessions** table provides a **Cancel** button on active prefill and decode rows, invoking this endpoint.
- The effort menu lists exactly the row's `reasoning_efforts`, with no default entry; it shows the stored choice where
  the model takes it, else the row's `default_reasoning_effort`, and every request sends the shown word. A saved
  effort table reaches it through `/v1/models` (the Settings card refreshes the model list after a save).
- Settings › Inference › **Thinking effort** edits the effort tables ([Effort tables](#effort-tables)); each model's
  detail on the Models page carries one read-only line from its `/v1/models` row (`Thinking: medium by default · low
  2048 / medium 8192 tokens · Edit`, Edit opening that family's tab; a model without an effort table shows no line). Logic:
  `effortPreview`, `effortRowProblem`, `effortPostBody`, `effortSummary`; guard `tests/test_webui_effort_table.cjs`.
- The thinking-budget box beside it takes the word's `reasoning_effort_budgets` value whenever the model or the word
  changes (empty for an uncapped word, disabled at `off`); a typed value holds until then and is sent as
  `reasoning_budget_tokens`.
- Under `--api-key` the page is served without the key (it holds no data), asks for it on the first 401 and sends it as
  a Bearer token. Its fetches use `credentials: "omit"`: the 401's Basic challenge would otherwise open the browser's
  own login dialog. Every page fetch but `/health` goes through `api()`, which adds both. The key overlay is modal
  (`#appShell` is `inert` behind it, the key box has the focus); Forget the API key is in the phone `⋯` menu and in
  Settings › About.
- Conversations live in the browser's `localStorage` (every access guarded); attached images stay in memory only, as a
  few photos would fill the storage quota. Saved history is sanitised on load (a damaged chat or message is dropped or
  coerced, never fatal). Tabs share one list: a save merges the stored list by id (this tab's deletions stay deleted)
  and the `storage` event reloads it. A full store warns once and keeps the newest conversations. A new conversation is
  saved and listed when its first message is sent. A reply that breaks off (cut socket, an SSE `error`, a close
  without `finish_reason` or `[DONE]`) keeps the words already shown as an assistant message marked `interrupted` and
  shows Retry; Stop before the first token shows Retry too. Retry or Regenerate on a turn whose images did not survive
  a reload is refused with a toast, and such a message goes on the wire with a note in place of the images, never empty.
- The chat shows a model by its `state`: `loading` and `evicting` get a badge and no button, `error` gets Retry load.
  Error toasts leave after 8 s and a message already on screen is not shown twice.
- `/props` gives the version and the update banner: shown while `update.available`, its button POSTs `/v1/update`,
  polls `/health` until the server has gone down and come back, reloads, and reports the new version or `update.error`.
- Startup prints `chat in your browser: <url>/chat` once (`chatPageUrl`: a `0.0.0.0` bind shows as `127.0.0.1`); `sushi run`
  prints it under its banner, since its log is quieted to warn.

## Self-update (`POST /v1/update`, `/props.update`)

- `/props` carries `update: {current, latest, available, checked_at, url, error, command}` with or without a model
  (`update.propsJson`): `latest`/`checked_at`/`url` stay null until a daily check has answered; `error` is why the
  last update failed, cleared by the next success; `command` is `brew upgrade sushi` for a Homebrew install (the page
  shows it in place of its button), else null.
- `update.guard`, first refusal wins: a non-loopback bind 403 (update on the server with `sushi update`), a
  non-loopback peer 403, `--api-key` set and not presented 401 FROM LOOPBACK TOO, no Origin or one other than the bind's
  own `http://<host>:<port>` (127.0.0.1 and localhost interchangeable; DNS rebinding carries its own name) 403,
  a request decoding or queued or a model loading 409 `update_busy`
  (refused, never queued), an install that cannot replace itself (Homebrew, source build, app bundle, unwritable) 409
  by name, no newer release known 409.
- A running `sushibar` (the menu bar app) never blocks an update: it restarts itself when the `sushi` beside it changes version.
- Accepted: 202 `{"status":"updating","from","to"}`, then the SIGTERM shutdown path and the in-place updater
  ([server-lifecycle](server-lifecycle.md#self-update)).

## Agent launcher (`sushi launch <agent>`)

- `src/launch.zig` (claude/pi/omp/opencode/dsh/codex/hermes/zcode/grok/agy): reads `/v1/models`, writes agent configs into
  `~/.sushi/<agent>/`. Launcher env: `ANTHROPIC_BASE_URL` + the launch key + `ANTHROPIC_DEFAULT_*_MODEL=sushi`.
- One key (`resolveLaunchKey`, the REPL's order: explicit, server key, `SUSHI_API_KEY`, else the placeholder `sushi`)
  rides every agent's config and script and the `/v1/models` read (`Authorization: Bearer`); a 401 there names
  `SUSHI_API_KEY`. codex stays keyless.
- Every model id and URL in the zsh script is one single-quoted word (`appendQuoted`) and every config writer escapes
  them for its format (JSON/TOML/YAML `Esc`): ids come from folder names or a `--url` server, so never interpolate bare.
- codex's config also sets `web_search = "disabled"` (the server runs no hosted search, so it refuses that tool), and its instructions name the members of `multi_agent_v1`, not the namespace; keep both equal to the tools it declares.
- codex gets `model_instructions_file` (`~/.sushi/codex/model-instructions.md`, written each launch from `src/assets/codex_model_instructions.md`): without it codex sends fallback instructions naming an `apply_patch` tool it no longer declares; keep the asset's tool list equal to codex's declared tools.
- opencode runs the newest version among every `opencode` on PATH, not the first (an old npm or `~/.opencode` copy
  would otherwise shadow Homebrew's 2.x); `--standalone` is probed on that binary.
- Claude Code's stream watchdogs and 10-min request timeout are raised and its non-stream fallback is off: a long
  prefill plus a long think tripped them, and each fallback re-sent the whole prompt, then timed out and retried.
- Agent budgets (`launch.budgetForContext` + `compactionReserve`): output share ctx/2, compaction reserve ctx/4
  capped at 20000, carried into pi's `settings.json` and opencode's `compaction` + `limit.output`. A launch below the
  agent's context floor WARNS (claude 64k, opencode 32k, others 16k).
- pi sends its thinking level as `reasoning_effort` through a per-model `thinkingLevelMap` built from the row's
  `reasoning_efforts` (`launch.piEffortFor`: exact, else the next accepted word up, else down, `on` being the lowest;
  Qwen3.8 high → xhigh, MiMo every level → on). pi's `thinkingFormat: qwen` sent only `enable_thinking`, so low/medium
  never reached the server. The launch tests build their vocabularies from `effort.effortArms`.
- omp (a pi fork) has no off entry in its maps: off rides the qwen dialect (`enable_thinking: false`), `whenThinking`
  switches thinking requests to `reasoning_effort`, and a per-model `thinking` block remaps each level with the same
  rule; `requiresEffort: false` stops omp clamping off to the lowest effort.
- opencode 2.x talks to a background service that never sees `OPENCODE_CONFIG_CONTENT` and refuses `--model` on its
  default command: the launcher passes `--standalone` only when CLI help advertises it (after a subcommand), carries the model as
  `model`, and marks a row with efforts `reasoning` + `interleaved: reasoning_content` + one `variants` entry per graded
  word (GLM: low/high/max; on/off make none).
- OpenCode `--think WORD` validates the selected model's advertised efforts and sets only its `options.reasoningEffort`; omission preserves existing defaults.
- OpenCode `--persist` backs up and merges the global JSON/JSONC config under `XDG_CONFIG_HOME` or `~/.config`, preserves unrelated settings, and normalizes comments into the backup; successful replacements print the backup's full path to stderr; invalid or ambiguous files are refused.
- opencode sends no `max_tokens` and gets the omitted default (32,768 unless `--max-tokens` or the model names one);
  grok sends its configured `max_completion_tokens`.
- `sushi launch grok` writes `~/.sushi/grok/config.toml` and sets `GROK_HOME` there (the owner's `~/.grok` stays
  untouched): one `[model."<id>"]` per chat row on `api_backend = "chat_completions"`, dummy `api_key`, advertised
  `context_window`, `max_completion_tokens` from `budgetForContext`, the row's efforts as `reasoning_efforts`, and
  `[session] auto_compact_threshold_percent` = share of the window that leaves `compactionReserve` free (min 50).
- `sushi launch dsh` (DeepSeek Harness) writes ONE patch layer, `~/.sushi/dsh/patch.yml`, and starts `dsh --profile web
  --patch "$HOME/.sushi/dsh/patch.yml"` (`dsh` on PATH, else `npx --yes @deepseek-ai/dsh`; `web` is the README's
  interactive profile). The user's `~/.dsh/profiles/<profile>/cordis.patch.yml` is never read or written: dsh applies
  `--patch` after the profile layer, so the generated entries (`agent-default-model`, `llm-pi-ai` with `providers.sushi`)
  win only for their own ids and the user's other entries stay. That is the opencode/omp contract (the agent's own config
  untouched, sushi's in a sushi-owned place). The provider is `openai-completions` at `<base>/v1` with `compat`
  (`supportsDeveloperRole: false`, `supportsReasoningEffort: true`, `maxTokensField: max_tokens`), a `Bearer sushi`
  header (pi-ai refuses to send without a key; like every launch target the key is the dummy, the server exempts
  loopback), every chat row as a model with its own `contextWindow`, `input` and `reasoningEfforts` (each advertised
  word to itself; `on` as `high`), the default model's `default_reasoning_effort` as `reasoning`, and the loaded row (else
  the first) as the default model. `maxTokens` is `launch.dshMaxTokens`: half the window up to 256000, DeepSeek's
  own omitted-`max_tokens` default (`/v1/models` carries no output limit). Test: `python3 tests/test_dsh_launch.py --bin
  zig-out/bin/sushi`.
- `sushi launch zcode [--url U] --model ID [--print] [-- zcode args]` writes schema-1
  `~/.sushi/zcode/provider_config.json` and points `ZCODE_PERSONAL_PROVIDER_CONFIG_FILE`, `ZCODE_DATA_BASE_DIR` and
  `ZCODE_STORAGE_DIR` into `~/.sushi/zcode`; ZCode's own source and project config stay untouched. `--model` must be
  an advertised `/v1/models` chat ID (default: first loaded chat row; media/embedding rows excluded).
- ZCode speaks `/v1/chat/completions` (SSE reasoning, function calls, tool-result replay); each model gets
  `clamp(context / 2, 1024, 65536)` output (older rows: 32768 context, 8192 output) and exactly its advertised
  `reasoning_efforts` (prefers medium). CPU test: `python3 tests/test_zcode_launch.py --bin zig-out/bin/sushi`
  (`--zcode <zcode.cjs>` adds the real-client fixture).

## Web UI research tools

- The composer's **Tools on/off** button enables the same research pack as `sushi run`, off by default.
  The preference persists in this browser. It is fixed for a turn; the button is disabled while a reply runs.
- The **Edit chip** after Tools shows only while Tools is on and turns `write_file` and `edit_file` on for that
  chat only. A new chat starts from the server's `--edit` (off unless launched with `--edit on`); the state
  travels with the saved chat and returns to that default when the chat's folder changes.
- The **Always allow** chip (`#alwaysAllowButton`) beside Edit also shows only while Tools is on and toggles in-memory
  session auto-approval for the current `(folder, edit)` scope, staying synced with the approval dialog's **Allow always
  (session)** button and resetting when Tools turns off, the folder changes, or Edit toggles. Outbound requests to
  non-allowlisted external hosts after reading local files still prompt per call even while **Always allow** is on.
- The browser sends definitions, assembles streamed tool calls, gates each model-requested call behind an explicit
  approval dialog (**Allow**, **Allow always (session)**, or **Deny**, with **Deny** focused by default; session
  approval is in-memory only and resets when Tools turns off, the folder changes, or Edit toggles), executes approved
  calls through `POST /v1/tools`, and sends results (or denial notices) back to the model. Once a local file tool has
  run in the session, outbound `fetch_url` and `view_image` requests to **any non-allowlisted host** (matching
  `repl_tools.outboundUrlNeedsApproval`; default allowlist has no remote hosts, while loopback stays clean of the prompt
  and is still refused by the SSRF check) always prompt per call without an "Allow always" option regardless of path
  length or subdomain shape, and Markdown image previews to non-allowlisted hosts wait for an explicit
  click. Eight tool rounds maximum, then the REPL's nudge (never saved to the chat) and a final request without tools.
  Results are collapsible in the transcript. Tool rows show the query, URL or file argument on one line,
  ellipsized to fit with the full label on hover (including saved conversations).
  Stop cancels browser requests and records cancelled results for
  remaining calls so the conversation stays valid. An already-running server tool may finish its bounded work.
- The **Folder** button opens the folder picker (the Models page's **Change folder…** uses the same one): browse
  subfolders, move to the parent, or enter an absolute path, then choose **Use this folder**. The selection is saved per chat; new chats start at the server's
  working folder. Selection is disabled during a turn. It never changes the server process's working directory.
- `POST /v1/tools` with `{ "vision": false }` lists definitions and the file root. With `name`, JSON-string
  `arguments`, and `vision`, it executes one call and returns `text` plus optional `image` data URL.
  `directory` optionally selects an absolute folder, resolved and validated with the REPL's `/cd` checks.
  `write` (boolean) is the chat's Edit chip and alone decides whether the two write tools are offered and run;
  the listing answers with `edit_default` (the server's `--edit`, what a new chat starts with).
  With `browse: true`, the endpoint instead returns `root`, `parent`, `directories`, and `truncated` for the
  picker (up to 1000 visible, non-secret subfolders). A `directory` that names nothing is a 404 `no such folder`; one that
  exists but will not open is a 400 naming why (`not a folder`; EACCES `no permission to read this folder: its
  permissions…`; EPERM, macOS privacy, names System Settings → Privacy & Security → Files and Folders): a folder sushi may
  not read is never called "not a folder" (`repl_tools.folderOpenRefusal`). The browser passes the selected canonical directory
  separately from model arguments on every call. Vision models get `view_image`; returned images remain in memory only.
- This bridge requires a loopback bind and peer, the chat page's Origin, and the normal API-key policy.
  It works from `localhost` or `127.0.0.1`, not a remote browser or wildcard bind. File tools are confined to
  the chat's selected folder, with the existing hidden/secret-file and symlink checks; network tools keep
  the REPL's public-address restrictions. No MCP configuration is added.
- Writing rides the same bridge and gate (loopback peer, loopback bind, the page's Origin); every chat starts off.
  The model never supplies `directory`: the page does, from its own per-chat state, so no tool call moves the root.
- Same-origin rule: `/v1/load-model`, `/v1/unload-model`, `/v1/models/rescan`, `/v1/prefix-cache`, `/v1/prefix-cache/clear`,
  `/v1/settings`, `/metrics/enable`, `/v1/downloads`, `/v1/downloads/cancel`, `/v1/slots/cancel` and the `/v1/responses` WebSocket
  upgrade answer 403 when the request carries an Origin other than this server's own page (`crossOriginRefusedForPeer`);
  an explicit bind compares against its host, a wildcard bind against the request's `Host` when that is an IP literal
  (a LAN page is its own page at the address it reached; a DNS name is never trusted, since one rebound to this Mac
  sends itself as both Origin and Host) and against loopback otherwise; requests without an Origin (curl, SDKs) pass,
  and the inference routes stay CORS-open.
- Image workflow: `web_search` finds pages, `fetch_url` exposes up to 20 resolved image URLs from `img src`
  or `data-src`, and vision models use `view_image` to inspect them. This is page-based discovery, not a
  dedicated image-search index. Tool image results are visible when expanded; the answer can show a direct
  image URL using Markdown `![description](https://...)`. Displaying images does not require a vision model.
- Markdown image previews fetch through the existing public-address-checked `view_image` bridge (including
  redirect checks and the 2 MB limit), never directly from a model-selected browser URL. A source link remains
  when previewing fails. The page caches up to 32 image requests; pixels are not persisted in chat storage.
- Markdown emphasis follows CommonMark flanking: `*` and `**` open before a non-space and close after one, so `2 * 3 * 4`
  stays text; `***x***` is `<em><strong>`. A list nests by indentation to any depth (`readList`), each level keeping its
  numbered or bulleted kind and a numbered one its first number.
- A reader who scrolled up stays put through a tool round and the reply; `renderTranscript` follows the bottom only for a
  view already there, or when the user sends a message or opens a chat.
- No control sits inside another: a conversation row is a `listitem` holding a `button` (open) beside the Rename and Delete
  buttons, a Models row a `listitem` holding a link (`/models#<id>`, arrows move between them) beside Load. An Enter that
  rebuilds the list must `preventDefault`, or it also presses the control that took the focus.
- The dashboard's read of a newly loaded model's `/props` skips the 2 s minimum gap once, so the SSD cache tile fills at
  once; every other poll keeps the gap.
- SVG code blocks offer **Render SVG** / **Hide SVG**. Only clicking renders: the bundled DOMPurify 3.4.16
  SVG profile removes active content; styles, embedded HTML, images, animation and external references are
  disallowed. The result loads in an isolated image, never as live SVG in the chat DOM. The original code stays
  copyable. The upstream minified bundle is inline to keep the page self-contained; its license is in
  `src/webui/DOMPurify.LICENSE`. Updates should use a reviewed upstream release and rerun the renderer checks.
- The page stays under 1 MB (`tests/test_webui.sh` checks it). Shared design tokens (`light-dark()` colours, one
  spacing, type and radius scale) and components (`.btn`, `.badge`, `.card`, `.tile`, `.tbl`, `.set`, `.seg`, `confirm`
  dialog) serve all four tabs; `node tests/test_webui_shell.cjs` guards the top bar, the 390 px phone fit of every tab, the
  shared left edge and the font-size scale.
- Checks: `node tests/test_webui_tools.cjs`, `node tests/test_webui_effort.cjs`, `node tests/test_webui_prefix_cache.cjs`, `node tests/test_webui_dashboard.cjs`, `tests/test_webui.sh`, and the
  `web tools:` unit test. Generate the
  browser renderer suite with `node tests/test_webui_render.cjs /tmp/sushi-render-tests/index.html`, serve that
  directory locally (or open the HTML), and require **All renderer checks passed**.

## `sushi run` research tools (client-side)

- **The REPL orchestrates and runs its tools locally** (`src/repl_tools.zig`, loop `cli.runToolTurn`): it sends `tools`,
  runs the returned calls, appends `tool` messages and asks again. OFF by default: `--tool on|off`, `/tool on|off`,
  bare `/tool` shows the state and list. One dim trace line per call (`search:`, `fetch:`, `read:` …).
- Tools: `web_search` (GET html.duckduckgo.com, top 8 title/url/snippet, `uddg=` unwrapped, ads dropped),
  `fetch_url` (GET, ≤5 redirects, 10 s wall clock, 2 MB, HTML → text ≤20k chars), `read_file` (≤256 KB),
  `list_dir`, `search_files` (substring or regex, ≤100 hits), `view_image` (only when `/v1/models` lists `vision`),
  and with `/edit on` also `write_file` and `edit_file` (see the writing rules below).
- **8 tool rounds per user turn**, then a user nudge and one request WITHOUT tools for the final answer.
- **Images are decoded across every message turn on the server** (`readOpenAiMessages`, `RequestMedia.addImage`, up to `chat.MAX_REQUEST_IMAGES` = 1024); in the REPL (`cli.runToolTurn`), a tool image still rides a synthetic
  user turn after the tool results. `/image <path>` attaches to the next message; a pasted path is never attached.
- **File tools are confined to one folder by REAL path**, the start folder until `/cd <folder>` moves it
  (`changeRoot`: absolute, `~` or relative to the current folder; must be a directory, symlinks resolved, a path with
  a secret name refused; bare `/cd` shows it). `..`, outside absolutes and escaping symlinks are refused, as are dot
  entries and secret names (`.env*`, `*.pem`, `*.key`, `id_*`, `*.p12`, `credentials*`, `*.keychain*`, `.ssh`,
  `.aws`, `.gnupg`), checked both as typed and after resolution (`confinePath`).
- **Editing is a second switch on top of the file tools**: `/edit on|off` in the REPL (needs `/tool on` too) and the
  per-chat Edit chip on the page; `--edit on` only sets the starting state of both. `write_file`/`edit_file` are
  offered only while it is on; a write call with it off is refused with how to turn it on.
- **A new file is confined through its parent.** `realpath(3)` fails on a missing last component, so
  `confineWriteTarget` falls back to `confineNewPath` (real parent re-checked with `within` + `componentRefusal`);
  dot and secret names stay refused, so a chat at `$HOME` cannot touch `.zshrc`.
- **A replacement lands atomically.** `replaceFileBytes` writes through `createFileAtomic` (a random exclusive temp
  name in the target's folder, then one rename) and copies the old file's permissions onto it, so a failed write
  leaves the original whole and an edited script stays executable.
- **`write_file`** holds at most `max_write_bytes` (= the 256 KiB read cap, so every write reads back whole) and
  refuses a folder or a binary target. **`edit_file`** reads to EOF, refuses a file over the cap rather than rewrite
  a partial read, needs a non-empty `old_string`, and one match unless `replace_all`. Both arm the `fetch_url`
  approval like the reads.
- An outside path's refusal tells the model the folder is fixed and the user can type `/cd <folder>`, so it asks for
  that instead of guessing other paths.
- The user's `/image <path>` (`loadUserImage`): a RELATIVE path resolves in the `/cd` folder under the same
  confinement; an ABSOLUTE or `~` path (typed or dragged in) may leave it, but a secret name anywhere on it or a hidden
  file name is refused, as typed and resolved (`userPathRefusal`). The model's `view_image` stays confined.
- Every prompt carries that folder and the tools state, dim: `~/project · tools on >>> ` (`formatPromptStatus`: `~` for
  `$HOME`, `…` and the tail past 32 characters); it is rebuilt before each input, so `/cd` and `/tool` show at once.
  The ready banner prints the same pair.
- **Web tools reach public hosts only**: http/https, no userinfo, local names refused, EVERY resolved address and the
  connected peer (`getpeername`, defeats DNS rebinding) must classify public (`classifyIp4/6`; mapped, NAT64 and 6to4
  judged by their IPv4); each redirect hop re-checked; no cookies, auth headers or POST.
- **Once a file tool has run in the session, any outbound `fetch_url` or `view_image` targeting a non-allowlisted host
  asks the user y/N** with the sanitized full URL (`fetchNeedingApproval` / `outboundUrlNeedsApproval`; a non-tty stdin
  answers no): short paths, benign-looking subdomains, and bare apex URLs cannot bypass the gate. The default allowlist
  (`default_outbound_allowlist`) permits no remote public hosts (loopback stays clean of the exfiltration prompt and is
  still refused by the SSRF public-address check before any connection is made).
- **Everything the model chose reaches the terminal through `TermFilter`** (trace lines, thought, answer, server
  errors): ESC/CSI/OSC sequences, C0 other than `\n` `\t`, DEL, C1 and invalid UTF-8 are dropped, with state across
  stream deltas, so a tool argument or a fetched page cannot rewrite the trace line.
- **The prompt reads a tty line with ICANON off** (`repl_input.zig`): a canonical line stops at 1024 bytes on macOS, so a
  pasted stack trace never submitted. Echo, backspace and Ctrl-U are ours; raw mode is held only while a line is read,
  and an `atexit` hook restores the terminal when Ctrl-C ends the process mid-read.
- **Local REPL auth & streaming**: `sushi run` forwards the server's `--api-key` / `--api-key-env` (or `SUSHI_API_KEY`
  when connecting without a flag) as `Authorization: Bearer <key>` on its local `/v1/models` and `/v1/chat/completions`
  requests, so `--api-key-strict` works out of the box. Its SSE line reader grows dynamically up to 16 MiB (surfacing
  an explicit overflow error past the cap) so large tool calls and replies are never silently dropped at 64 KiB.
- Every failure is a short tool-result string; results are data, never executed. A DuckDuckGo bot check (HTTP 202,
  `anomaly-modal`) reads as "search unavailable", never as zero results.

### Adaptive Cooler endpoints

The router reads `server_version`, `pack_identity`, `settings_key` and `cache_transfer` from `GET /props` before moving a session between Sushi peers. Use the same `X-Session-Key` on generation and import. HTTP import accepts a length-framed `SUSHICACHE01` binary body at `POST /v1/cache/import`. Export accepts a JSON object with `session_key` at `POST /v1/cache/export`. Transfer uses its own bearer key. The RDMA routes under `/v1/cache/rdma/` support info, offer, accept, pull, offer cleanup and quiesce. When the default adaptive model unloads or is evicted, parked Cooler sessions are archived to an unlinked temp file on SSD (up to 4 GiB) so peers can still pull them via `/v1/cache/export` or `/v1/cache/rdma/offer` while the box is unloaded or serving a non-adaptive sidecar; `GET /props` keeps `pack_identity: null` while unloaded so routers do not target the box for imports, and reloading the model or another adaptive model releases the archive.

With the internal bearer key, poll `GET /v1/internal/mode` or `/v1/internal/health`. The router uses POST for `drain`, `form`, `tp4`, `join`, `tp1` and `abort` under that prefix. Generation receives HTTP 503 while admission is closed. Disabled transfer and internal endpoints return 404.

Chat and text completions accept `"ablation":{"profile":"cand-l17-p2","strength":0.5}` and require `X-Ablation-Key` when selecting a profile. Successful streaming and JSON responses report the profile, strength and hash in `X-Ablation`. Strength zero shares plain KV state. Responses, Anthropic and Ollama requests with an ablation field return 400.
