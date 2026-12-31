# Server: chat templates, thinking and tool calling

How prompts are rendered and how model output is partitioned into reasoning, visible content, and tool calls: the Zig Jinja2 renderer, byte-origin special-token protection, the tool-call parse chain, `tool_choice` enforcement, think-tag handling, and repetition loop guards. Read this before touching `src/reply.zig`, `src/reply_tags.zig`, `src/reply_stream.zig`, `src/stream_pump.zig`, `src/tool_syntax.zig`, `src/tool_reading.zig`, `src/tool_calls.zig`, `src/tool_calls/*`, `src/tool_schema.zig`, `src/tool_progress.zig`, `src/think_tags.zig`, `src/chat.zig`, `src/template/*`, `src/request_arm.zig`, `src/degenerate.zig`, or `src/format_corpus_test.zig`.

Index: [AGENTS.md](../AGENTS.md#docs-index). Related: [server-http-apis](server-http-apis.md), [tests/AGENTS.md](../tests/AGENTS.md).

<a id="the-pipeline"></a>
## The pipeline

- **Single settlement chokepoint (`src/reply.zig`)**: every generative surface (Chat, Anthropic `/v1/messages`, Responses, Gemini) settles output through `reply.settle` and `reply.parseToolCallsForRequest` (body: `tool_schema.parseForRequest`, shared with `chat.replayTurn`). The chain runs: strict dialect parse → tolerant repairs (`src/tool_calls/json_repair.zig`) → truncation salvage → inferred-name schema filter → parallel clamp → schema type coercion (disabled by `--no-tool-autocorrect`). Emitted `arguments` are always valid JSON (one exception: a call opened early on a stream that is cut mid-call before finishing).
- **Unified streaming (`src/reply_stream.zig`, `src/stream_pump.zig`)**: Chat, Anthropic, and Responses drive streaming through `ReplyStream` and `stream_pump.run`. Lint `reply-bypass` forbids surfaces from calling raw `parseToolCalls`, constructing `GenerationResult` literals outside `generation_stream.zig`, calling raw stream think/tool helpers outside `reply_stream.zig`/`stream_pump.zig`, or passing literal `normalize` booleans instead of `!generate.payloadRouted(constraint)` (so span-routed constrained JSON keeps marker-like text verbatim as data).
- **Calls inside thoughts & declined cut calls (`reply.toolReply`, `Settled.declined`)**:
  - A call inside a **closed** thought is skipped. A call inside an **unclosed prompt-opened thought** ships, with its markup trimmed from `reasoning_content` (`splitThinkBlock`).
  - A call left open at generation end (stop sequence, `length`, cancel, EOS) is never shipped. The response attaches `{"type":"tool_call_cut","name":"<tool>"}` (`name` omitted if cut before the name) in `finish_details` (Chat/Responses) or `stop_details` (Anthropic) while preserving the underlying finish reason (`stop`, `length`, `cancelled`). Loop stops report their own `repetition_loop` detail and parse no calls.
  - Stop sequences are cut once by `reply.settle` (`stop_sequences.cut`); streams carry their gate's match in `GenerationResult.stop_source`.
- **Tool call IDs**: generated via `io_util.callId` (`call_...` / Anthropic `toolu_...`) using random digits plus a per-process counter (never clock timestamps).
- **Early streaming tool-call beats (`src/tool_progress.zig`)**: once the first call's name is parsed and declared (`reply.pendingCall`), a 5 s byte-silence keepalive opens the call early and sends empty argument-delta beats (`tool_calls` fragment on Chat, `tool_use` + `input_json_delta` on Anthropic, `output_item.added` + `function_call_arguments.delta` on Responses after flushing safe preamble/closed thought). Rules:
  - Only opens the first call while no earlier call has finished (known gap: a short finished call followed by a long call beats with SSE comments / Anthropic `ping`).
  - Only opens when no unsent thought precedes it (preventing out-of-order blocks/items; `OpenedCallMoved` fails a Responses stream if its `output_index` shifts).
  - Bare JSON calls never open early (their name is inside the JSON body).
  - If the opened call is later cut off before closing, it stays as opened with empty arguments under a non-`tool_calls` finish reason carrying `tool_call_cut` (`Progress.cutEnding`).
- **Hard invariants (pinned by `src/tool_traffic_replay_test.zig` over `src/fixtures/tool_traffic.jsonl` and `src/format_corpus_test.zig`)**: emitted args are always valid JSON (bar the cut opened-call exception), keys are escaped and deduplicated, coercion never worsens schema conformance, parsed names never contain `<|`, and no tool markup leaks into content or reasoning. Capture live failures with `SUSHI_RAW_DUMP_FILE=<abs>` → `tests/harvest_tool_traffic.py` and reproduce `stream:false` first.
- **Byte-origin special-token protection (`Template.renderSpans`, `Tokenizer.encodeSpans`)**:
  - Every rendered byte tracks its origin: `template` (template literals and server-emitted framing), `assistant` (prior assistant turns), or `input` (user/system/tool content, tool schemas, effort words, forced-call names).
  - `encodeSpans` recognizes an added special token only when every byte belongs to `template`, or to `assistant` and the model is allowed to emit that special inside a turn. Specials in `input` or straddling origins encode as plain text (longest valid match at each byte; empty added tokens fail load; added tokens stay out of BPE whole-word merge maps).
  - Media placeholders (`image_token_id`, `video_token_id`) are masked from sampling and treated as plain text in assistant history; only template/media placement emits their token IDs.
  - `Tokenizer.bindTemplate` + `Tokenizer.framingIds` probe every assistant reply shape (`chat.assistantTurnRenders`) at load: any added token appearing only outside assistant turns or as a turn opener (e.g. `<|im_start|>`, `<tool_response>`, `<|system|>`, `[gMASK]`, `<sop>`, `<｜User｜>`, `<｜Assistant｜>`) is masked from the sampler and treated as text in assistant history.
- **Prompt segment token cache (`src/text/segment_cache.zig`)**: caches encoded token IDs per inter-special text segment on each loaded model's tokenizer (64 MiB LRU cap, segments < 32 bytes skipped, max single entry 1/16 cap, pageable host memory excluded from GPU admission, reported via `/metrics` `token_cache`). Exact prompt repeats also hit the per-model `src/text/tokenize_cache.zig` LRU (32 entries). Growing multi-turn prompts reuse verified special-token boundaries through `src/text/prompt_tok_cache.zig` on both HF BPE and Tekken v15 tokenizers.

<a id="templates"></a>
## Templates (`src/template/`, `src/chat.zig`)

- **Zig Jinja2 engine (`src/template/`)**: compiles each model's template once at load (`ChatConfig.compiled`; compile errors fail load with line/column). Renders are read-only and thread-safe, building a per-render arena `Context` directly from `chat.templateMessages`, parsed tool JSON (`fromJson` with exact numeric digits; `fillToolDefKeys` adds optional `description`/`parameters` only when the template reads them), and `chat.templateSettings`. Probe renders memoize in `ProbeMemo` (256 entries).
- **Template selection order**: architecture pinned template (`arch_chat.pin`: e.g. DeepSeek-V4.1, Mistral 5) → pack's `chat_template.jinja` → `tokenizer_config.json` `chat_template` (`chat.isIncludeStub` treats `{% include 'chat_template.jinja' %}` as a sidecar pointer).
- **Dialects & builtins**: supports all builtins in `src/template/builtins.zig`, including Python `str.format` (`{}` / `{N}`) and `| fromjson` (for Mistral 5). Unsupported statements (`include`, `extends`, `raw`, `recursive`, `**`, `//`) fail with `TemplateSyntax`.
- **Sandbox & safety limits**: 200 expression nesting levels, 100 macro call depth, 20M render steps, 256 MiB string cap, 1 GiB render memory, 100k `range` cap, 64M compile steps (`parser.max_compile_steps`). Every function enables `@setRuntimeSafety(true)` (lint `template-runtime-safety`); UTF-8 is validated at entry (`template-unchecked-utf8`); searches/sorts use linear/O(n log n) `value.Finder` (KMP) and `value.stableSort` (`template-superlinear-std`). `range(...)` and generator filters (`map`, `select`, `reject`, `unique`) are lazy; loop iterations, `set` blocks, `filter` blocks, and `generation` blocks introduce proper Jinja2 scopes.
- **Numbers & control bytes**: integers print at exact arbitrary precision and floats use Python's shortest repr (`1.0`, `1e-05`). Control bytes and invalid UTF-8 are escaped/sanitized to U+FFFD outside the engine.
- **Static template facts (`src/template/facts.zig`, `chat.asks`)**: lint `template-text-search` forbids string-searching raw template text; the server queries compiled AST facts (names read, attributes read, literals compared, literals possibly emitted, ignoring comments and shadowed `raise_exception`).
- **Python Jinja2 oracle**: `src/template_oracle_test.zig` pins exact output parity against transformers' Python Jinja2 (`src/fixtures/template_oracle.json`, `src/fixtures/template_builtins.json`, regenerated via `tests/dump_template_oracle.py`; fuzz/diff via `tests/template_differential.py`) across `qwen38_flash_next`, `glm53`, `mimo_v26`, and `dsv41`, while `mistral5` carries per-arch fixtures in `src/mistral5/mistral5_chat.zig`. Intentional differences from Python: `fromJson` rejects `NaN`/`Infinity`; eager argument checks on non-generator filter inputs; `list.append` permitted (`jinja_cpp_only`); ASCII-only case folding; >64-bit integers print verbatim but error on arithmetic.
- **Fallback policy**: only models whose turns end with `<|im_end|>` (Qwen, MiMo) fall back to ChatML on render failure (logged at warn and counted in `/props.template_fallbacks`). All other models return HTTP 500 `chat template unusable: <reason>` with line/column.
- **Late system turns**: surfaces never pre-fold mid-conversation `system`/`developer` turns. If the template renders them natively (MiMo, `qwen4_moe`), they stay in place; Qwen3.8 (`qwen4_exp`, checked via `qwen4_chat.editsLateSystemFor`) rewrites only its `{% if not loop.first %}raise_exception{% endif %}` AST branch so mid-conversation system turns stay in place; templates that still reject or drop them fall back to folding into the leading system turn (`templateProbeRendersLateSystem`).
- **History & continuations**:
  - Tool-call `arguments` passed to templates are JSON objects (`{}` if malformed/non-object; duplicate keys take last value at first key's position). Assistant `reasoning_content` round-trips when present.
  - `preserve_thinking` reaches only templates that read it (`chat_template_kwargs.preserve_thinking` > `--preserve-thinking` > `model-settings.json` > template default) and is part of the tokenize-cache key.
  - `continue_final_message` renders the partial assistant turn through the template and slices at its assistant-origin byte end (refusing a close tag inside continued `content` with 400).
  - **Thought-only auto-continuation** (`generation_stream.continueAfterThought`, `server.continue_after_thought`, default `true`): if a turn ends on EOS with reasoning and no answer/call, the server continues once in the same request (re-arming any forced `tool_choice`), setting `finish_details`/`stop_details` to `continued_after_thought` (or `thought_ended_turn` if skipped).

## Parsing tool calls

- **Dialect priority (`chat.callDialect`, `src/tool_calls/tag_dispatch.zig`)**: detected once at template compile (`Compiled.dialect`):
  - `function_tag`: Qwen (`<tool_call>\n<function=NAME><parameter=K>V</parameter></function>\n</tool_call>`), MiMo (unframed `<tool_call><function=NAME>...`).
  - `arg_key`: GLM (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`) and Hy4-Flash (`<tool_calls:opensource>` / `<tool_call:opensource>` / `<tag:opensource>`).
  - `dsml`: DeepSeek (`<｜DSML｜function_calls><｜DSML｜invoke name=…><｜DSML｜parameter name=…>`).
  - `mistral`: Mistral 5 (`[TOOL_CALLS]NAME[CALL_ID]ID[ARGS]{...}` or `[TOOL_CALLS][{...}]`, JSON-string-aware `callEnd`; open arrays salvage complete leading elements via `appendCompleteArrayElements`).
  - Fallbacks (tried only if the served dialect finds no calls, marked `inferred` so schema name filtering drops undeclared prose matches): `<tool name=...>`, `<tool_request>`, Claude-style `<function_calls><invoke name=...><parameter name=...>` (`BARE_INVOKE`, last tag family tried, requires `<parameter ` or `</invoke>`), and bare JSON objects/arrays.
- **Single-pass linear reading (`src/tool_reading.zig`, `src/tool_syntax.zig`)**:
  - `tool_reading.Reader` scans closed thoughts and calls in one forward pass (metered by `reply_tags.work` to enforce linear complexity — no O(N²) rescans).
  - Parameter values terminate only at a dialect-valid closer outside nested values (`tool_syntax.closerValueEnd`: `hermesParamEndsAt`, `argValueEndsAt`, `dsmlParamEndsAt`, `invokeCloserOutsideValue`, JSON-string-aware Mistral `callEnd`). A closer spelled inside a parameter value never closes the call.
  - `tool_reading.maskedExcept` blanks other families' calls before running tagged parsers so cross-dialect examples inside parameter values never spawn phantom calls.
  - Repairs (`looseRepairToolCallJson`, `completeUnbalancedJsonObject`, `opensourceTagRepair`, `hermesSpecialOpenerRepair`) fix call framing without altering parameter values. Unclosed bare-JSON calls are never repaired; they are declined and named via `truncatedJsonCallName` when their `"name"` is declared.
  - Bare-JSON candidate scanning (`BareJsonCandidate`, shared by stream `ToolHoldScan` and batch `appendBareJsonCalls`) compares JSON-decoded key bytes against the allowlist, matching strict JSON key decoding across stream and batch.
  - Inline backtick code spans (1–2 backticks on one line; ` ``` ` is a fence) suppress unfinished/quoted openers and lone DSML markers on both stream and whole replies, while still parsing complete calls inside spans so their values remain masked.
  - `isToolName` rejects empty names, whitespace, line breaks, and `<`/`>` tags across every dialect.
  - Framing strip removes one leading/trailing newline only for newline-framed dialects (Qwen3.8), preserving verbatim trailing newlines on unframed dialects (MiMo).
- **Schema coercion (`src/tool_schema.zig`)**: types come solely from the declared JSON Schema (`coerceToolArgsToSchema`), resolving `type` arrays, `anyOf`/`oneOf`, `allOf`, and depth/visit-bounded local `$ref` pointers (`#/...`, RFC 6901). Numeric spellings (`0.50`) are preserved via `parseArgs` and `json_text.appendValue`. `--no-tool-autocorrect` disables coercion.

<a id="tool_choice"></a>
## `tool_choice`

- **Parsing (`tool_calls.parseToolChoice`)**: accepts Chat (`"none"|"auto"|"required"|{"type":"function","function":{"name":...}}`), Responses (`"none"|"auto"|"required"|{"type":"function","name":...}`), and Anthropic (`{"type":"auto"|"any"|"none"|"tool","name":...}`). Invalid shapes or `allowed_tools` return 400 (`request_parse.*ToolChoice*`); naming an undeclared function returns 400 on every surface (`tests/test_tool_choice_forced.sh`).
- **`none`**: by default withholds tool definitions, skips tool parsing, and appends the template's single-token call opener (`chat.callOpener`) to `eos_ids` (`request_policy.noneEnd` / `noneEndFor`) when it is a single token so models seeing prior tool calls in history stop cleanly rather than emitting raw markup. Drafts remain enabled.
  - Chat Completions clients can send the same `tools` with `"tool_choice":"none","keep_tool_prefix":true` to retain the rendered schemas across summary turns and thought continuations. Tool calls stay disabled. The schemas consume context even on a cache miss.
- **`required` / `any` and named function**:
  - **Decode-time enforcement (`decode_constraints.CallForce`, `request_arm.armCallForce`)**: allows any thought block to finish naturally (under any reasoning budget), then commits the template's exact call-opener tokens (`chat.forcedCallText`) via `arch_cooler.forcedToken`. For a named tool, commits the name and template delimiter/next-tag bytes; for `required`/`any`, constrains token sampling to declared tool names plus their closing delimiters/tags. Arguments remain model-generated. Speculative drafts and batched ticks are disabled while forced-call sampling is active (`mtp_plan.draftsRefused`, `forced_call`).
  - **Prompt-level hint**: appends a tool-choice instruction only when doing so preserves every preceding prompt byte (`keepsEveryByte`, protecting prefix cache reuse; omitted on continuations and when `preserve_thinking` is off on Qwen3.8).
  - Server-rewritten turns use `Message.derive` to preserve media offsets.

## Thinking

- **Tokenizer-derived reading mode (`reply_tags.Reading`, `readingOf`)**:
  - `.text`: tokenizer lacks an added think-tag pair; tags (and Gemma's `<|channel>thought` … `<channel|>`, `Reading.readsChannel`) are parsed as text, respecting inline code spans.
  - `.token`: both think tags are added tokens (`ThinkTokens`: `<think>`/`</think>`, Hy4 `:opensource` aliases, or Mistral 5's `[THINK]`/`[/THINK]` bracket pair); `decodeReply` / `ReplyDecoder` prefixes those token IDs with `tag_lead` (`U+FDD1`), while plain-piece spellings stay literal text (and raw `U+FDD1` in plain pieces sanitizes to `U+FFFD`). Channel tags are plain text.
  - `.call_token`: `.token` plus an added call-opener token (`call_opener_tokens`: `<tool_call>`, `<tool_calls:opensource>`, `<tool_call:opensource>`, `[TOOL_CALLS]`). Only lead-prefixed opener tokens start calls; plain-piece spellings stay text.
  - `.dsml`: `.token` with DeepSeek's `｜DSML｜` token (opener starts with plain `<` before `｜DSML｜`).
  - `tag_lead` never leaks externally: JSON escapers, `tool_calls.dropLeads`, `stop_sequences`, stored history, continuations, and token counters strip or look past it (`reply_tags.withoutLead`; lint `tag-lead-named`).
- **Stream vs non-stream parity**:
  - Prompt-opened thinking is determined purely from rendered prompt bytes (`promptOpensThink`), never ANDed with `enable_thinking`; thinking-off is enforced in the prompt while any emitted thought is always parsed (`splitThinkBlock`).
  - Incremental scanners (`ThinkScan`, `ToolHoldScan`, `ThoughtScan`) inspect only newly appended bytes (with whole-buffer oracles in `think_tags.zig`).
  - Open thoughts withhold trailing `"\n "` and partial close tags (`settledReasoning`, `openThoughtFlush`) to match closed-split trimming.
  - `ContentStream` handles content arms, re-opened thoughts (joined with `\n\n` via `ThoughtJoin`), orphan closer stripping (`spansWithoutClosers`, `stripLeadingOrphanClosers`, `trimTrailingThinkClosers`), and non-tool leaked-markup cutting (`MarkupCut`).
  - Inside a closed thought in token-reading modes, only a complete own-dialect call cuts the thought (`closedThoughtMarkupStart`); quoted openers, incomplete containers, and cross-dialect examples remain reasoning text.
  - Think/channel tags inside a tool call's parameter value are payload (`tool_reading.outsideCalls`).
  - `ModelConfig.turn_opener` (e.g. GLM `<|assistant|>`) is merged into EOS IDs at load (`mergeTokenizerStops`) so a checkpoint cannot emit a second turn into content.

## Loop stops

- **Detection (`src/degenerate.zig`, `TailGuard`)**: checked every decode tick with incremental vocabulary tracking (oracle: `degenerateTail`):
  - Exact short cycle: minimum span 128 tokens (`degenerate_loop_min_span`).
  - Near-repeat: 1024-token window requiring three low diversity/progress ratios over a 4096-token minimum span (`near_repeat_min_span`).
  - Long-period repeat: periods 9..64 repeated 10 times over a 1024-token minimum span (`degenerate_loop_long_min_span`).
- **Outcome**: intentional stop (`finish_reason: "stop"`, `finish_details`/`stop_details: {"type":"repetition_loop"}`, `[loop-stop]` logged; non-streaming trims to span start; `tests/test_loop_stop_signal.sh`).
- **Open-thought recovery (`closeThoughtOnLoop`)**: when a loop convicts inside an open thought (once per request, if `max_tokens` has room), the scheduler builds `request_arm.loopCloseBound` lazily and commits the early-stop line + think closer (`commitThoughtClose`, logged `[loop-recover]`) so the model can produce an answer or tool call instead of ending with an empty thought-only turn.
