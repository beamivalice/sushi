# Server: chat templates, thinking and tool calling

How prompts are rendered and how model output is split into reasoning, content and tool calls: the Jinja render and
its silent fallback, the tool-call parse chain and its one chokepoint, think-tag handling, loop stops, and the
replay-pinned invariants. Read this before touching `src/reply_tags.zig`, `src/tool_syntax.zig`, `src/tool_reading.zig`, `src/think_tags.zig`, `src/tool_calls.zig`, `src/tool_schema.zig`, `src/chat.zig`, `src/reply.zig`, `src/reply_stream.zig`, `src/stream_pump.zig`, `src/request_arm.zig`, `src/chat_completions.zig`, `src/server.zig`, or
`src/format_corpus_test.zig`.

Index: [CLAUDE.md](../CLAUDE.md#docs-index). Related: [server-http-apis](server-http-apis.md),
[tests/CLAUDE.md](../tests/CLAUDE.md).

## The pipeline

- With `tools`, tokens buffer for detection; thinking buffers separately. Parse chain strict → tolerant repairs →
  truncation salvage, then the ONE chokepoint `reply.parseToolCallsForRequest` (body `tool_schema.parseForRequest`,
  which `chat.replayTurn` runs too; `Origin.dialect` is the served template's, `chat.callDialect`) = parse →
  inferred-name filter → parallel clamp → buried-param hoist → schema coercion (last two gated by
  `--no-tool-autocorrect`; emitted `arguments` ALWAYS valid JSON).
- **A call is a call wherever the generation puts it, on every surface** (`reply.toolReply`, `reply.Origin`): one the
  model wrote inside a prompt-opened thought it never closed ships, its markup cut out of `reasoning_content`
  (`splitThinkBlock`), since dropping it turns an agent turn into a bare `stop`; a call inside a thought that closed
  stays skipped. A call a generation leaves open (`tool_reading.openCallStart`, alongside `reply.declinedBareCall`: the last opener has no
  closer) is declined however the generation ended (a stop sequence, the length cap, a cancel, the model's own end) and
  the reply NAMES it: `finish_details` (`stop_details` on `/v1/messages`, the response object's `finish_details` on
  Responses) is `{"type":"tool_call_cut","name":"<tool>"}`, `name` left out when the markup stopped before it
  (`Settled.declined`, `reply.detailsField`; the name is the parser's salvage of the open tail, else the opener's own `name="…"` attribute). It outranks a thought's
  note in that slot, and the finish stays the end's own (`stop`, `length`, `cancelled`; Anthropic's `stop_sequence`
  stays set); a loop cut names its own cause and parses no call. A call the model finished before the end ships as it
  is. Every dialect the parse chain reads has a family in `tool_reading.families`; one whose opener alone is
  prose (bare `<function=`, `<invoke`, `<tool name=`, `<tool_request`) opens a call only
  where the parser would read one (a `<parameter=`, a `<parameter `, a JSON body), so text that
  mentions the markup stays text. When a served `dialect` is set, calls parsed by any non-served fallback family are
  marked `inferred` so schema name filtering protects prose from shipping undeclared tool names. Bare JSON with no marker follows the same rule (`tool_calls.parseToolCallsOpen`): an object, or an array element, that runs to the end of the text unclosed is declined and named once its `"name"` is whole and
  declared, never repaired, and an array, after prose too, ships the elements complete before the cut; the repair of a dropped closer (`completeUnbalancedJsonObject`) holds only for a
  call the model finished, its own close tag after it. A closer a parameter value spells (`print("</function>")`, a `</tool_call>` in a JSON string) closes no call: `tool_syntax.closerValueEnd` judges it by the
  dialect's own value end, the one the parser ends its call by (`<invoke>`'s `invokeCloserOutsideValue`, Hermes' `hermesValueEnd`, GLM's `argValueClose`, DSML's `dsmlParamClose`: a call ends at its first closer outside every value, never at the first one in the text), so a call cut in such a value is open, and so is one whose last parameter lost its close (declined, never shipped without that parameter). The stop is read once, by `reply.settle` (`stop_sequences.cut`): a stream's reply carries
  its gate's match (`GenerationResult.stop_source`), never a stop searched for again in text the gate already cut. Lint
  `reply-bypass`: a surface never calls the raw `parseToolCalls`, never builds a `GenerationResult` literal outside
  `generation_stream.zig`, never calls raw stream think/tool helpers (`streamThinkGate*`,
  `streamShouldBufferForTools*`, `heldThoughtSoFar*`, `openThoughtFlush`, `parseCloseTail`) outside `reply_stream.zig` /
  `stream_pump.zig` (surfaces drive streaming through `ReplyStream` and `StreamPump`), and an `Ask`'s `normalize` is `!generate.payloadRouted(constraint)`, never a literal: a span-routed
  constrained reply keeps marker text in its payload as data, streamed or not.
- Template input `chat.templateMessages`: role "tool" native, a call's `arguments` the client's JSON object (`{}` for
  anything else), every string valid UTF-8 (U+FFFD for a bad sequence, as `appendJsonString` writes). Streaming: full args in ONE SSE delta, thinking → `reasoning_content`.
- **A call's id comes from `io_util.callId`, on every surface** (`call_`, Anthropic `toolu_`): random digits beside a per-process count, never a clock tick, so two requests in one millisecond or one restart apart never share an id.
- **A stream that buffers a call shows it before it is whole, on every surface** (`tool_progress.zig`). SSE comments and
  Anthropic `ping` are no progress to a client that counts parsed events (pi-ai: non-empty text or reasoning, or any
  `tool_calls` entry) or block deltas. The beat is one event per 5 s of byte silence (`Conn.STREAM_KEEPALIVE_MS`), so
  a 300 s watchdog sees sixty. Once the first call's name is read and declared (`reply.pendingCall`, the parse
  `declinedCall` names a cut call by), a due keepalive is the call's opening, then an event that adds nothing to its
  arguments; the end adds them whole. Chat: `tool_calls` `{index, id, type, name, arguments: ""}`, then `arguments: ""`.
  Anthropic: the text block ends, the `tool_use` block opens, then `input_json_delta` with `partial_json: ""`.
  Responses: shares the live tool gate (`ReplyStream` with `live_tool_gate = true`) with Chat and Anthropic, streaming
  safe reasoning and prose live and flushing any buffered closed thought and pre-call preamble before
  `output_item.added` (`fc_...`) and `function_call_arguments.delta` with `""`. Rules:
  - Only the first call, and only while no finished call stands before it: the end decides whether a finished call ships
    at all (a stop cut, a repetition loop, `parallel_tool_calls: false`), and a client cannot take one back. While the
    opened call is open its beats continue through the calls after it. Known gap: a short call followed by a long call
    beats with comments (`ping` on Messages), since the short one finished before any beat.
  - The name is never one the finished call lacks (a corpus pin cuts every dialect's calls at every byte); when the
    reply's first call is another tool's, the opened call stays as sent and the reply's calls follow it
    (`Progress.settle`, `at`). A bare JSON call names itself by its arguments, so it never opens early.
  - No thought stands in the way: reasoning that followed a call's opening would reach the client after it, and
    Anthropic's blocks and Responses' items are sequential. Chat and Anthropic send a call only when the text before it
    holds no thought (a call inside a thought, or after one still unsent, beats with comments); Responses streams safe
    pre-call items live and sends any buffered closed thought before opening `fc_...` on `.tool_beat(.open)`, so its
    items stay in order (`OpenedCallMoved` fails the stream if the opened call's `output_index` ever moved).
  - **The one exception to valid-JSON arguments**: a call the generation leaves open after its opening stays as the
    client holds it, `arguments` empty (Anthropic: `input` empty, its block ended; Responses: the item never done), under
    a finish that is never `tool_calls` and names the cut (`tool_call_cut`), the owner's choice over closing it with a
    fabricated `{}` (`Progress.cutEnding`, null). A reply that holds another tool's call after it still finishes
    `tool_calls`, as the non-stream reply does.
- **Hard invariants (replay-pinned)**: emitted args ALWAYS valid JSON (bar the opened call a generation leaves open, above); every converter escapes + dedups; coercion
  never worsens conformance; a parsed NAME never contains `<|`; no tag leaks. Harness:
  `src/tool_traffic_replay_test.zig` over `src/fixtures/tool_traffic.jsonl`.
- **Control-token text a client sends is text**: every byte of a render knows who wrote it (`Template.renderSpans`):
  the template (and the server's own text around it: tool fallbacks, image atoms, tails), an assistant message, or
  other request text (user, system and tool messages, tools, the effort word, the tool_choice instruction and a forced
  call's function name, which name the client's function). `Tokenizer.encodeSpans` reads a
  special's text as its token only where every byte of it is the template's, or an assistant's and the model can
  write that special inside a turn; in other input, or put together from two origins, it is text, and text is never
  split where its origin changes. A file read into Claude Code quoting `<think>`/`<|im_end|>` otherwise read as a real
  turn or thought boundary. The text itself is unchanged: a template reads what the client sent, U+FDD0 included.
  At each byte the scan takes the longest special recognised there, so a longer one that is not (it straddles two
  origins) hides neither a shorter one at its start nor one that starts inside it. An empty added token fails the load.
  Added tokens stay out of the map the BPE merge reads, so a whole-word lookup (`ignore_merges`) cannot answer one.
  A media placeholder (`image_token_id`, `video_token_id`) is placed by the media path alone: the sampler masks it and
  an assistant turn's text of it is text (`bindTemplate`); the template's own stays its token.
- **Assistant text**: the model's earlier output, so a special it can write stays its token and the next prompt holds
  the ids it generated. A stop (eos, an arch's turn opener) and a special the sampler masks are text there: the model
  never writes either inside a turn. `Tokenizer.bindTemplate` derives both sets once per load from the flagged
  specials, the template's facts and the stops; with no template nothing is masked and assistant text keeps every
  special.
- **Where the template prints an added token decides it, never its `special` flag** (`Tokenizer.framingIds`): from
  the template's renders of every reply shape (`chat.assistantTurnRenders`: an answer, a thought, calls, an answer after
  a tool result, thought on and off, with and without tools), a token printed only outside an assistant turn, or as the
  token a turn starts with, is never sampled and is text in assistant history: Qwen and MiMo `<|im_start|>`, Qwen
  `<tool_response>`, GLM `<|system|>`, `[gMASK]`, `<sop>`, DeepSeek `<｜User｜>`, `<｜Assistant｜>`. A token printed
  inside a turn stays its token; one no render shows keeps the facts' answer. The load logs the masked ones. Origins follow bytes through every builtin (`template.zig`'s builtin sweep pins it); a transform with no
  byte-for-byte map (`tojson`, `indent`, `reverse`, a container's repr) takes the strictest origin of its input.
- **Token reuse across turns** (`segment_cache.zig`): a segment, the text between two specials the encoder
  recognised, encodes to the same ids wherever it sits, so each loaded model keeps the ids of the segments it encoded
  and an agent turn encodes only its new ones. Origin decides where a segment ends, never what it encodes to. The cache
  is the tokenizer's, dropped with it at unload: 64 MiB per model, everything it allocates billed (each entry pays
  its node and eight map slots; the map is rebuilt when removals leave tombstones or it outgrows its entries), least
  recently used out first, one entry at most a sixteenth of that, segments under 32 bytes never kept, one lock for
  every request thread. Pageable host memory, so admission does not bill it (as the SSD writers' bytes); `/metrics`
  reports it (`token_cache`). The corpus pin holds cached ids equal to uncached ones on the three pack fixtures, eight
  threads at once, under eviction too. Measured (`taskpolicy -a` on the M1 Max, Qwen 3.8's real tokenizer, the
  tool-calling conversation of "the largest served conversation", best of three, one process): 400 turns (0.87 MB,
  218k ids) encode in 2,235 ms without it, 2,305 ms cold, 41 ms warm, and the next turn in 43 ms; 4,000 turns (8.7 MB,
  2.2M ids) in 22.3 s, 23.4 s cold, 0.41 s warm and 0.39 s for the next turn, with 21.6 MB held. Rendering takes 4.5
  and 46 ms. The request cache (`tokenize_cache.zig`) stays: an exact repeat through it costs 0.15 and 1.8 ms.
- A live failure revealing a CLASS ships the instance test plus a corpus entry or invariant in
  `src/format_corpus_test.zig` plus a rule here. Capture traffic: `SUSHI_RAW_DUMP_FILE=<abs>` →
  `tests/harvest_tool_traffic.py`. Reproduce tool bugs `stream:false` first.

## Templates

- One-shot CLI prompts carry the same thinking fields through the chat request policy; no CLI render may hardcode thinking off.
- **Dialects are named by format and asked of the compiled template, never of the model type**: `templateSettings`
  maps the client's effort word per template dialect (scale: `thinking_mode`, a 1-100 ladder; ladder: the literal
  `'xhigh'`, xhigh|medium|low; word: `effective_reasoning_effort` with `[gMASK]<sop>`, the word as sent; any other gets
  high/no_think). An arch brings only what a template cannot say: a template it pins when the checkpoint's cannot be
  parsed by the engine (`pin` in its `<arch>_chat.zig`, chosen by `loadChatConfig` from the model type the load already parsed, config.json's one reader;
  DeepSeek-V4.1's, with its image atom), and a pre-tokenizer spelling (`pretokenizer`, read by the tokenizer). See
  [engine-arch-seam](engine-arch-seam.md).

- **The engine is `src/template/`, a Jinja2 renderer in Zig held to Python Jinja2**: `formatChat` calls it once per
  render through `chat.renderEngine` (`Template.render`: the compiled tree and a `Context` the caller builds in the
  render's own arena, once per render: the messages as `chat.templateMessages` shapes them, the request's tools read
  once by the engine's `fromJson` (exact digits) with the optional `description`/`parameters` that `fillToolDefKeys`
  adds only where the template reads that key by name (Qwen3.8 and GLM-5.3 dump a tool whole and get it as sent,
  byte for byte as transformers renders it), and the settings of
  `chat.templateSettings`; no JSON text between server and engine, strings referenced, not copied; the prompt, or `TemplateSyntax`, `TemplateRaised`, `TemplateRuntime` with line, column and message
  out). A template compiles once, at load (`template.Template`, `ChatConfig.compiled`, the late-system form beside
  it): one that does not compile fails the load with `[load] chat template: line L column C: message`; a render only
  reads the tree, on any thread. Each probe render (tool content, late system, forced call, answer) is memoized on its
  compiled template by probe and settings (`ProbeMemo`: 256 entries, started over when full). It reads what
  jinja.cpp read (the filters, tests, methods, globals and loop fields of `src/template/builtins.zig`; the names only
  jinja.cpp served give its result, pinned in `jinja_cpp_only`), and Python's `str.format` over `{}` and `{N}` fields
  (Hy4-Flash's template spells its tokens `'<think{}>'.format(HYTK)`; a named field, a format spec or a conversion is
  refused by name); any other filter, test or statement (`include`,
  `extends`, `raw`, `recursive`, `**`, `//`) is a `TemplateSyntax` naming it, and a template leaning on a
  jinja.cpp leniency (a list mutator but `append`, `|length` of a `map` result) fails at render, both with the failed
  render's handling below. Limits, each a `TemplateRuntime` by name: 200 levels of nesting (a link of `a + b + c` or
  `x|f|g` counts), 100 macro calls deep, 20M steps, a 256 MiB string, 1 GiB of render memory, a `range` of 100000.
  A value walk that stops says why through its meter (`Meter.why`: the steps, values nested past 512, the two types
  `<` met, a NaN in a sort, a value Python prints by address or JSON cannot hold), and `Renderer.named` gives it its
  message wherever it surfaces; a test over mutated served templates requires a message on every `TemplateRuntime`.
  Work the meter does not see is a bug: every walk of values or bytes ticks it (a case test, each `startswith`
  probe, the hash check, `originIn`, a value or piece made per code point or item), a string slice walks only the
  code points it picks, and `Builder.appendPart` finds its first origin run by binary search. Test builds count the
  work where it is done (`value.work`); a test holds it within 32 steps per step charged, plus 1024, over the hunt's
  adversarial shapes and the mutation corpus.
  A compile is metered too (`parser.max_compile_steps`, 64M: a token taken or a pair of names compared is a step,
  checked wherever the parser nests; past it a `TemplateSyntax` by name), and its checks for a repeated name sort
  the names: a scan per macro parameter took 3.5 s on 80,000 of them, a 4 MiB template of them minutes at load.
  Every fn there opens with `@setRuntimeSafety(true)` (lint `template-runtime-safety`): template text comes from packs.
  Text enters as UTF-8 or not at all: JSON input is checked by its parser, a context built from Zig values by
  `template.fromInput` (`the messages are not valid UTF-8`), and every walk of text reads code points with
  `value.codepoints` (lint `template-unchecked-utf8`). `chat.zig` mends a request's text to U+FFFD (`utf8Text`)
  wherever it writes it outside the engine: a continuation's partial, once, and every field of the ChatML fallback.
  Work is metered by what it touches (a comparison or a search by its bytes), and searches and sorts are linear or
  n log n whatever the text: `value.Finder` (KMP), `value.stableSort`, which a NaN key fails by name (lint
  `template-superlinear-std`). A loop over `range(...)` is
  lazy and a loop pays per item walked, as Python's: GLM-5.3 scans `range(i, messages|length)` per tool block and
  breaks at once. The limits hold a 4,000-turn, 7.7 MB conversation on every served template under a quarter of each
  (test "the largest served conversation"); a raise longer than the 1 KiB Diagnostic is cut at a character and never
  matches a known raise (`Diagnostic.messageIs`). The oracle keys each engine call by the JSON text its context once
  was: `chat_json_test.zig` writes it, byte for byte the old serializers' text, in test binaries only (it fails to
  compile into any other build).
- **The server asks a template through its facts, never its text** (`template/facts.zig`, `chat.asks`; lint
  `template-text-search`): the names it reads, its literals, the literals it compares against, and the literals it MAY
  print. The may-print set errs toward output: only comparison and test operands, subscript keys, slice bounds and
  raise arguments are left out; a call's argument counts wherever the call sits (`l.append(x)` stores it), and
  `raise_exception` is no raise once anything in the template binds that name (a macro, a set, a loop target, a
  macro's or a caller's parameter). A word in a comment counts for nothing. What rides on it:
  rendering the tool list, the tool-role probe, `preserve_thinking`, the think span, each effort dialect, `/v1/models`
  reasoning support, the generated think opener and channel protocol, and the reserved-token mask
  (`Tokenizer.bindTemplate` keeps a special the template may print). Limit: a literal only pieced together
  (`'<|im_' ~ 'end|>'`) is seen by neither the facts nor a text search. A config built by hand calls `compile`
  (`arch_fixtures_test.qwenChatConfig` does): `ChatConfig.facts` panics on a template never compiled or swapped in
  after its compile (`compiledFacts` returns `TemplateNotCompiled`), so no question answers from empty facts.
  One render of a tool-calling conversation, the same bytes from both engines (the engine as landed on `54e1aef3`,
  ReleaseFast test binary, M5 Max, best of three, the four oracle templates in `servedTemplates` — `qwen38_flash_next`, `glm53`, `mimo_v26`, `dsv41`, excluding `hy_v4_flash` and experimental `step5_vl`): 400 turns (0.8 MB) 2.2 to 3.8 ms where
  jinja.cpp took 90 to 597 ms; 4,000 turns (8.1 MB) 21 to 36 ms where jinja.cpp took 6.4 to 51 s (GLM-5.3 the slowest).
  Known approximations, each pinned in `src/template_oracle_test.zig`: case mapping is ASCII-only, `wordcount`'s `\w`
  and `repr`'s isprintable past ASCII, `sameas` as identity of the engine's values, integers past 64 bits printed
  exactly but never computed with (`TemplateRuntime`).
- **Numbers print as Python prints them**: `tojson` and `{{ }}` write an integer exactly at any size and a float as
  Python's shortest repr (`1.0`, `1e-05`, `3.141592653589793`); jinja.cpp wrote `%g` (`1`, `3.14159`, 2^64 as
  `1.84467e+19`), so a replayed call's arguments carried other bytes than the client sent.
- **Control bytes**: ONE raw byte <0x20 in history once killed jinja.cpp's strict render → `fallbackFormatChat` on a
  `<|im_end|>` model (ChatML, the stop token kept), a named 500 `chat template unusable: <reason>` on any other.
  Everything through `appendJsonString`; wrong-family tags out ⇒ suspect silent fallback first. A NUL byte once
  truncated the rendered prompt (tell: the same `prompt=` count on consecutive turns); the engine returns a slice.
- **A parse or runtime gap in the engine is the same silent downgrade**: GLM-5.3's `m.content.0.output` (a number after
  a dot) failed to parse in jinja.cpp on EVERY tool message, so each agent turn after a tool result ran in the
  untrained generic format and broke prefix reuse (`x.0` is `x[0]`; `x.1.0` is two subscripts, never a float); the
  pack template is a committed fixture. Only a model whose turns end in `<|im_end|>` (Qwen, MiMo) has a fallback
  format, ChatML; GLM and DeepSeek answer a raise or a missing template with 500 `chat template unusable: <reason>` on
  every generative surface, streamed or not; the reason names the template's line and column. A fallback logs
  `jinja render failed (…)` at warn on every render and
  counts into `/props.template_fallbacks`: nonzero on a model that ships a template means a broken prompt, so grep
  that line first. A new template ships its fixture and a no-fallback case in the `format corpus` tool-traffic test.
  Cross-check suspect templates against Python Jinja2 on the same JSON before blaming the model.
- **The template oracle holds the engine to Python Jinja2**: `src/template_oracle_test.zig` captures every engine call
  `formatChat` makes (probes too) over a request corpus through the four oracle templates (`qwen38_flash_next`, `glm53`, `mimo_v26`, `dsv41` — `servedTemplates` in `src/template_oracle_test.zig`; `hy_v4_flash` and experimental `step5_vl` carry their own per-arch transformers-rendered template fixtures in `hy4_chat.zig` / `step5_chat.zig` and Step-5 adds the `| fromjson` Jinja filter in `src/template/builtins.zig`), as each pack serves them,
  and requires the Zig engine to give `src/fixtures/template_oracle.json` on every case (transformers' chat-template
  environment, written by `tests/dump_template_oracle.py`). A change to what formatChat hands the engine fails the corpus test until the fixture is
  regenerated (`SUSHI_TEMPLATE_ORACLE_DUMP`, then the dumper's `render`). The builtin table
  (`src/fixtures/template_builtins.json`, the dumper's `builtins`) holds one case or more per name the engine serves;
  a name without one fails by name. For a change to the engine, `tests/template_differential.py` renders a random
  template fuzz or a JSONL corpus on both sides (`SUSHI_TEMPLATE_DIFF`) and prints each case that differs.
- **Where the engine differs from Python Jinja2 on purpose** (beside `builtin_differences`, which lists fixture cases):
  the context's JSON reader (`value.fromJson`) refuses `NaN` and `Infinity`, which Python's json reads (a request body
  that holds them is not JSON); a filter Python makes a generator (`map`, `select`, `reject`, `unique`, `items`)
  over a list, a dict or a string is evaluated where it is applied, so an error Python defers to the first read is
  raised there, and its arguments are checked there over a generator too; Jinja2's `missing` sentinel, which leaks
  from a macro defined in a loop and called after it, is not copied; `list.append` renders where Python's sandbox
  raises a SecurityError, as jinja.cpp served it (`jinja_cpp_only`).
- **Where Python raises, the engine fails by name, never renders**: a filter block whose filter gives no text
  (`{% filter list %}`: Python cannot join it into the output), a keyword given twice in any call (a `TemplateSyntax`,
  as Python's compile of Jinja2's code), `'x' % ` a generator, a reversed list or a dict view with no specifier, a
  `truncate` length under its end's (asserted before the value is read), a `startswith`/`endswith` probe that is no
  text even past the string's end. `int` with a base that is no integer reads the text as a float, as Jinja2 does.
  Each is a builtin oracle row; `request text marked with private-use characters` holds every output byte of request
  text to the input's origin over 70 expressions in eight shapes (output, set, macro, loop, namespace, filter block,
  set block, call block).
- **A generator is read one item at a time, from one place**: `map`, `select`, `reject` and `unique` over a
  generator make their items as they are read (`builtins.Lazy`, `nextItem`), so `g|map(..)|first` takes one item of
  `g`; a for loop takes from the generator what Jinja2's loop takes (the item it is on, the next one when
  `loop.last` or `loop.nextitem` looks, all of them for `loop.length`, `loop.revindex`, `loop|length` or a printed
  `loop`), and `first`, `in`, `list` and a loop's body read the same place (`Loop.rest`). A chain of generators
  nests against the call depth when it is read. Emptying the generator at the loop's start printed `1[]` where
  Python printed `1['2', '3']` after a `break`.
- **A loop iteration is its own scope, as in Jinja2**: a body `set` (GLM-5.3's per-message `reasoning_content`)
  neither reaches the next iteration nor leaves the loop (nor does one in the loop's `else`); only a `namespace`
  carries state across. A set block, a filter block and a `generation` body are scopes too, and a `break` crosses
  only the first two (`ast.bodyOf`, read by the renderer and by the parser). One shared scope
  rendered an earlier turn's thought into a reasoning-less assistant turn instead of `<think></think>`.
- **A `chat_template` value can be a POINTER** (`{% include 'chat_template.jinja' %}`): `chat.isIncludeStub` reads it
  as "no inline template" so the sidecar loads. Grep the log for `jinja` first. The template is picked as transformers
  picks it: an arch's pinned template, else the pack's `chat_template.jinja`, else the copy in tokenizer_config.json.
- A template can raise on OUR extra-context values: `templateSettings` sniffs the family; tool-call `arguments`
  stay OBJECTS (a history call whose arguments are empty, null, an array, a scalar or malformed text embeds `{}`:
  `arguments|items` on anything else raises into the silent fallback; an object that repeats a key passes as sent, and
  the template reads its last value at the first key's place, as `json.loads` does); history tool_calls carry `"id"`; `noThinkTailSuffix` closes the block a template opens unconditionally (GLM-5.3's
  `<|assistant|><think>`) when thinking is off.
- **A system turn past index 0 renders where the template allows it**: a template that raises on it or drops it gets
  it folded into the leading system (`templateProbeRendersLateSystem`, every surface); MiMo's role loop keeps it in
  place, byte for byte. The fold rewrites every earlier byte of the prompt, so a Qwen3.8 template whose parsed tree
  holds the "System message must be at the beginning" branch (`{% if message.role == "system" %}` opening with an
  `{% if not loop.first %}` around only a `raise_exception`, at any spacing: `lateSystemTemplate` of the qwen4 chat
  face, fixture `qwen38_flash_next_chat_template.jinja`) gets ONLY that inner body replaced and renders the note in
  place; a template without it keeps the fold, and a `qwen4_exp` load says so in one `[load]` line. Only the face of
  the config's own `model_type` is asked (`ChatConfig.model_type`, from config.json): another arch's template, or one
  with no model type, keeps the fold whatever its shape. The adapter runs only when a late system turn exists, so a prompt without one is byte-identical; a second
  LEADING system turn is now a turn of its own too. `QWEN_MID_SYSTEM_MODEL_DIR=<pack> zig build test
  -Dtest-filter="real Qwen pack"` proves a loaded pack engages.
- **A surface never folds before the render**: a pre-fold moved Codex's mid-input `developer` turn and Claude Code's
  hook output to the front, so on MiMo turn N's prompt stopped being a prefix of turn N+1's. Responses' fresh
  `instructions` replace only the stored history's LEADING system turn.
- **A generic ChatML role header preserves tool roles**: absence of a literal `'tool'` branch does not license
  rewriting tool results as user text (`asks.toolRole`: a comparison against `'tool'`, else the probe).
- **`preserve_thinking` reaches only a template that reads it** (`templateSettings`), resolved per request:
  `chat_template_kwargs` > `--preserve-thinking` > model-settings.json > undefined (Qwen3.8 keeps every turn's
  thinking). Each value renders its own prompt, so the tokenize-cache key carries it.
- **A continuation is the template's own rendering of the partial turn**, cut after its text (transformers'
  `continue_final_message` rule): `<think>\n\n</think>\n\n` on Qwen3.8, `<think></think>` on MiMo, thinking on or off.
  The thinking-on prompt plus a bare closer gave `<think>\n</think>` and no block at all; it is only the fallback now.
  A turn of `reasoning_content` alone is cut where its content starts, the thought closed once; a template that writes
  no thought for it, and a close tag in the continued `content`, are refused by name (400), never a new turn.
- **A turn that ends on its end-of-turn token with a thought and nothing else is continued once, in the same request**
  (`generation_stream.continueAfterThought`, `server.continue_after_thought`, on by default): the prompt is that same
  continuation render, the request's forced `tool_choice` is armed again for it (committed at its first token), the reply
  carries the close tag then the new tokens, and `finish_details` (`stop_details` on
  `/v1/messages`, the response object on Responses) says `continued_after_thought`, or `thought_ended_turn` and why not.
- **A rewrite after the render reads byte origins, never bare bytes**: the continuation is cut where the partial turn's
  assistant bytes end, which must end with its text (else the fallback: a search found it in the user's turn); a
  doubled `</think></think>` collapses, and a think opener is closed, only where the template wrote it.
- **Assistant-history reasoning round-trips** (`Message.reasoning_content`, OMITTED when absent). A contract COMMENT
  is read as a spec — pin it with a test.

## Parsing tool calls

- Nameless calls are discarded; XML function names reject empty placeholders and whitespace or tag fragments from prose.

- **The served template's dialect is read first** (`chat.callDialect`: the template's own rendering of a call, `function_tag`
  for Qwen and MiMo, `arg_key` for GLM, `dsml` for DeepSeek; none for a template that is no family, which reads the
  families in the legacy order). The other families are read only when it finds no call, so a parameter VALUE carrying
  another family's markup never decides the call. Every surface passes the dialect (`generation_stream` and
  `responses_api`; `replayTurn` runs the same chokepoint).
- **A value ends where its family's grammar ends it, never at the first close tag**: the first `</parameter>`,
  `</arg_value>` or `</｜DSML｜ parameter>` that the next parameter or the call's close follows (`hermesParamEndsAt`,
  `argValueEndsAt`, `dsmlParamEndsAt`); a close that another close follows is the value's own bytes. A value that forges
  its own next parameter is the one ambiguity left.
- **The text is read once, by `tool_reading.Reader`**: closed thoughts, then calls from their opener to the closer outside every value (the dialect's own value end), so a foreign opener, a closer or a think tag inside a value is payload, an opener inside a closed thought is text, and so is one quoted in an inline code span that no closer follows (the span state and every searched needle are kept forward: the read is linear in the text, never a rescan per candidate opener), and the open-call finder reads nothing else. A DSML or `<function_calls>` container is read through to its `<invoke>` calls; a `<tool_call>` whose `<function=…>` closed ships without its own close once the model ended the generation (`Origin.model_ended`), and is declined at a cut end. A value never runs across a call: a closer a value is still open at, with the next call's opener after it, ends a call that lost its value's close, and the reply ships the other calls and declines that one (`tool_reading.defects`; the parser reads the text without the unfinished calls). A GLM `<arg_key>` call that is still open where another `<tool_call>NAME<arg_key>` opens, a value open or only the call's close lost, ends there (`nextArgCallOpener`): the next call ships and that one is declined, with or without a close in between; a value may spell `<tool_call>x</tool_call>`, never a call with an argument.
- **Reading work is metered and linear in the text** (`reply_tags.work`: every search of a reading pass, the think-tag passes included, charges it): a pass over a text costs a bounded number of sweeps however many calls or spelled closers it holds, so no pass rereads the text per call (the Reader asks for its next thought once, a think or channel tag is searched with a search kept forward per text, `reply_tags.Tags`, a call ends at a closer found by a search kept forward and a value that spells closers is judged once, `tool_syntax.closerValueEnd`). Cells `r173-f-settle-linear` and `r173-f-callend-linear` count work, never a clock.
- **The content cut and the stream hold read the same family table** (`tool_reading.families`; `markupStart` cuts at the first opener of any family, a dialect whose opener alone is prose counting where it reads as a call; DSML markup always): `<function=`, `<tool name=>`, `<tool_request>` and `<function_calls>` leave no markup in a finished call's preamble or a declined call's content, and the hold keeps a bare `<function=` back from its opener on. A bare `<tool_call>` the reading takes for prose (a mention, no body) is not declined, and the cut still strips it when unquoted; `<tool_call|>` / `<tool_calls|>` / `<tool_callfoo>` are rejected (`wrapperOpenerShape`), and an unfinished opener or lone DSML marker quoted inside a paired inline code span (1–2 backticks on one line, with no closer inside the span) is skipped on stream and whole reply alike (`markupScanStreaming`, `MarkupCut.sendable`, `MarkupCut.thoughtSendable`).
- **A spelling the parse chain reads, the reading reads** (`tool_reading.families` last entry, `reply_tags.callTagLenAt`):
  Hy4's `<tool_calls:opensource>` wrapper and `<tag:opensource>` tags open, end and hold values as GLM's `arg_key` call
  does; a call whole before its wrapper's close ships, and every `dialect_calls` corpus table carries both spellings.
- **A family's parser reads only its own calls** (`tool_reading.maskedExcept`): the tagged families (DSML, GLM `<arg_key>`) read the text with every other family's call blanked, so a Hermes JSON string or a `<parameter=>` value that spells `<tool_call>x</tool_call>` never ships a phantom call `x`.
- **A closer's value end is judged from the bytes before it, never from what follows** (the tag dialects excepted, next rule), so the verdict never flips as the text grows and a stream that latched a thought's close reads what the whole reply reads. A JSON body's repair for a dropped quote delimiter (which flips every string after it) holds when the braces before the closer already close the object (`bracesCloseObject`); a string that spells a closer after `}` stays whole unless those braces balance to the object's close, where it reads as a finished call. Cells `r174-f-closer-monotone`.
- **A stream with no tools declared holds a thought that holds a call opener until the reply ends in `.text`** (`thoughtClose`, `MarkupCut.thoughtClose`): the tag dialects keep their documented lookahead (a close that another close follows is the value's own bytes), so in `.text` a later byte can flip which closer ends the call and with it the thought's close; the held text is read once, as the whole reply. Where think tags are tokens, `firstOutsideCalls` ensures openers inside a thought never swallow its close, so `thoughtClose` closes the thought live. Cell `r174-f-closer-hold`.
- **A call the model backticks is read as the parser reads it; only an unfinished one is a mention** (`tool_reading.readAt`, `tool_reading.markupStart`): the reading, `defects`, `maskedExcept`, `outsideCalls`, and the leaked-markup cut read every call that ends (for the leaked-markup cut, closing inside the same inline code span), quoted or not, so a backticked Hermes call is masked from the DSML and GLM parsers and its value's think tags are payload, while an opener or lone DSML marker quoted in a span and left with no closer inside that span (`` `<tool_call>` ``, `` `<｜DSML｜` ``) is skipped, never declined or cut. A span is a pair of backtick runs on one line (a run of three or more is a fence): a backtick no later run pairs with is literal and hides nothing, so a call cut after it is declined and named as without it, and `MarkupCut` holds open code spans until their closing backtick, newline, or reply end decides them.
- **A bare-JSON call is the call, never content** (`reply.preambleOf`, `tool_calls.bareJsonCallStart`): when every call is inferred from bare JSON and the text holds no markup, the preamble is the text before the `[` that leads the first `{` (else that `{`), a fence line opening it included, on every surface; the stream hold (`ToolHoldScan`) holds from the first `{` followed by `"name"` and waits on a trailing `[`, backtick run or `{` that may lead into one.
- **A parsed NAME is one identifier** (`isToolName`, applied after every tagged family and at the end): no line break,
  no `<` or `>`; a call under a name that fails it is dropped, so another family's markup read as a name never ships.
- **A `<tool_call>` body carrying `<function=` is the XML dialect and is read FIRST** (qwen 3.5+ template mandates
  it); a parameter VALUE never decides the call. A `<parameter>` VALUE may spell the dialect's own close tags
  (`hermesValueEnd`). A Hermes value keeps its own whitespace
  (`stripHermesValueFraming`).
- **Framing is removed only where the family writes it**: a newline-framed `<function=>` body (Qwen3.8) loses one
  newline per value side, an unframed one (MiMo) keeps the value verbatim, so a written file keeps its last newline.
- **A JSON call cut INSIDE the object still names its tool** (`truncatedJsonCallName`): recover NAME + `{}`, NEVER ship
  partial values, never ship raw markup as content. A call the end left open is not shipped; this salvage names it. Model-mangled arg JSON → `looseRepairToolCallJson`, never drop
  the whole call. A tag parser never bails on ONE missing delimiter.
- **Claude's `<function_calls><invoke name=…><parameter name=…>` is a call** when no other family matched
  (`BARE_INVOKE`; qwen4_exp writes it after Claude transcripts). It is
  `inferred`, so an undeclared name stays prose. The stream gate holds `<function_calls>` and `<invoke ` with every
  growing prefix (`invokeOpenerHoldsForTools`); the scrubber cuts it only beside a `<parameter ` or `</invoke>`
  (`tool_reading.families` `BARE_INVOKE` with `invokeReadsAsCall`), and the parser reads it only beside one of them too (`parseInvokeToolCalls`), so prose
  naming the tag survives even when the name it shows is a declared tool. Corpus families `qwen4_exp`, `dsv41-dsml`.
- **Inferred `<invoke>` is the LAST tag family tried**: a native `<tool_call>` can carry invoke-shaped text in a value. An
  inferred opener with no `<parameter ` or close before the next opener is prose and never borrows the next call's body.
- **A lone `</｜DSML｜` closer is leaked markup**: the scrubber cuts at it and the stream gate holds `</` and every
  prefix of `</｜DSML｜`, while a completed `</div>` flushes. Corpus family `dsv4-dsml`.
- **An argument key never carries markup or a line break** (corpus invariant): a doubled `<arg_key><arg_key>K` keys on
  the LAST opener; a special token spelled where `<` belongs before `function=` right after `<tool_call>` is read as
  `<` (`hermesSpecialOpenerRepair`).
- **A repair changes call structure, never a value's bytes**: `opensourceTagRepair` leaves every value (`argValueClose`)
  and every call of another dialect as written, and `hermesSpecialOpenerRepair` reads only an opener the reading takes
  for a call's start, never one a value spells. Corpus invariant: a value that spells another dialect's tags ships byte
  for byte in every tag dialect.
- **A think or channel tag inside a call's value is payload** (`tool_reading.outsideCalls`, read by `indexOfThinkOpenTag`, `indexOfThinkCloseTag`, the channel scans, `normalizeEmbeddedThinkBlocks`, the parse's thought strip and `splitThinkBlock`): a tag is structure only where no call that opens before it ends after it (or never ends: the call the text stops inside is declined, and its value's tags are its text, never a thought's close, unless a thought is open where it starts), in any family. `ThinkScan` stops latching a close once any call opener's start appears. A closer a value spells never ends the thought the call stands in, in every family and on stream and whole alike (corpus cell `a thought closer a call's value spells`); text after a call's markup is never content, so a closer after a call ends the thought and the call stays its text.
  preceding tool opener is still OPEN AND whose block closes afterwards.
- **Types come from the SCHEMA, never the value's spelling** (`coerceToolArgsToSchema`; undecidable → untouched).
  A tag dialect's value (Qwen, GLM, `<invoke>`, DSML without `string="false"`) is the string the model wrote; with
  `--no-tool-autocorrect` it ships as that string. Arguments are read with numbers kept as spelled
  (`tool_schema.parseArgs`), so a rewrite never reprints one (`0.50` stays `0.50`); a request's JSON is re-written by
  the one writer `json_text.appendValue`, and a history call's object `arguments` keep their JSON
  (`json_text.callArguments`).
  A property's types resolve through `type` arrays, `anyOf`/`oneOf` (every branch), `allOf` (first typed branch) and
  a local `$ref` into `$defs`/`definitions` (depth-bounded); a value already fitting one candidate stays, else the
  candidates are tried in declaration order (`collectJsonTypes`).
  Buried required params hoist only on all-schema-read unanimity. A container string with a key repeated at the SAME
  value still coerces (`parseContainerAllowingRepeats`). Heuristic raw-JSON inference must name a DECLARED tool
  (`filterInferredBySchema`).

## tool_choice

- **One parser, every wire shape** (`tool_calls.parseToolChoice`): chat nests the name under `function`, Responses and
  Anthropic carry it flat, Anthropic spells required `any`. A Responses string other than auto, none or required, a Responses object that is not a function and an Anthropic `tool_choice` that is not an object typed auto, any, tool or none (`tool` naming a function) is a 400 by name (`request_parse.responsesToolChoiceShape`, `request_parse.anthropicToolChoiceFault`), never read as `auto`; chat validates `tool_choice` via `request_parse.chatToolChoiceFault`. A Messages `tool_result` flagged `is_error` reaches the prompt as `Error: ` before its text (`markToolError`).
- **`none` withholds the tools, skips the parser, and on chat, Messages and Responses ends the turn at the call opener**: a model that sees
  earlier calls in the history writes one anyway, as raw text in the answer. `request_policy.noneEnd` through `request_policy.noneEndFor` (the one place, every surface, both stream modes) appends
  the template's opener tag (`chat.callOpener`, `<tool_call>` on all three families) to `eos_ids` when it is one token, and leaves
  it unarmed when the tokenizer splits it (its first piece would be a plain `<`). Every probe reads the closer the template RENDERS, plain or Hy4's `</think:opensource>` (`think_tags.lastRenderedCloseBefore`); a server lookup by the plain text (the budget's closer, the continuation bridge) reaches Hy4's one token through the tokenizer's alias. Drafts stay on.
  The chat page and `sushi run` send `tool_choice: "none"` on every request that offers no tools.
- **`required`/`any` and a named function are enforced at decode** (`decode_constraints.CallForce`, armed by
  `request_arm.armCallForce`): the markup the template itself writes after a closed thought (`chat.forcedCallText`; Qwen3.8
  `\n\n<tool_call>\n<function=`, MiMo `<tool_call><function=`) is committed as tokens, through the name and its
  delimiter when one is named. For `required` the name is then one of the DECLARED names (each with its delimiter, as
  ids: a lone continuation is committed, a branch is a sample among its ids), since the model wrote `getTime` and
  `call: get_time` there. The arguments stay the model's; the parse chain and its valid-JSON invariant run unchanged.
  The name is closed by the template's own next bytes, read from probe renders: a delimiter (`>\n`), or, where a tag
  follows the name (GLM `<tool_call>NAME<arg_key>`, `NAME</tool_call>` without arguments), each tag that may follow, and
  the name then goes through the sample among its ids with the tag as the last one. Whitespace before the tag is part of
  the tail (`NAME\n<arg_key>`, `NAME\n</tool_call>`), so the force never leaves only the argument-less close reachable.
  A template with nothing after the name to read is prompt-only (`[tool-choice] forced call is prompt-only`), which no
  served template is.
- **They are also prompt-level**: the instruction closes the last user turn (or opens one after tool results), only
  where the render keeps every byte it has without it (`keepsEveryByte`), so the prefix cache still serves it; Qwen3.8
  with `preserve_thinking` off drops the in-flight reasoning once a user turn follows, so there the force stands alone.
  The generic fallback inlines it with the tools. A continuation keeps the client's prefill: no instruction, no force.
- **A server-made turn is `Message.derive`**: every field carried and media offsets moved with the text, so a rewritten
  tool result keeps its image. The system fold moves no media: a placeholder moved ahead of earlier images would show
  the wrong image, so a folded turn's image fails the request on the count check instead.
- **A forced call does not skip the thought**: it runs free (under any reasoning budget) and the call takes the
  position after the closer; a closed-thought prompt takes it at token 0. Where the template leaves the opener to the
  model (MiMo), the opener is committed at token 0, as a prompt-opened block would be. A thought that ends the turn
  (EOS, `length`, loop stop) ends it without a call.
- While the call is pending each successor is decided after its predecessor is known (no pipelined fast path), draft
  paths stay off for the request (`mtp_plan.draftsRefused`), and the batched tick leaves the slot serial (`forced_call`).
- A forced token is the arch's (`arch_cooler.forcedToken`), at token 0 too: a load that plans its samples writes it into
  a token block in place (Hy4), since past its seal a fresh array for it is an ask the pool refuses.
- A named choice for a function the request does not declare is a 400 on every surface. Guard:
  `tests/test_tool_choice_forced.sh`.

## Thinking

- Strip pos-0 unclosed openers; `trimTrailingThinkClosers`; unparsed tool markup never rides out as reasoning OR
  content (`trimLeakedToolMarkup`, ONE cut).
- **A stream with no tools cuts the markup where the non-stream reply does** (`think_tags.MarkupCut`, in
  `ContentStream` and the thought arms): text that may open markup waits, text before an opener goes, nothing follows
  it. A request with tools parses the markup instead, so the cut is off there.
- A reply whose tool markup was cut (parsed to no call, or a call left open) ends without it: the log names it
  (`[tool-parse] tool markup cut`, written once by the final read in `parseToolCallsForRequest`: the CUT call's own
  start, its length, and how many calls parsed before it, `reply.unparsedOf`). A read of a buffer still growing
  (`pendingCall`, which a stream's keepalive repeats) holds `tool_calls.PartialRead` and writes no `[tool-parse]` note (every site goes through `tool_calls.note`); any other line it raises still writes.
- Whether a prompt ends inside a think block is a property of the RENDERED BYTES (`promptOpensThink`), never ANDed
  with `enable_thinking`; `ReplyStream.in_think_block` seeds from `prompt_opened_think` ALONE (when unconstrained) across
  all three surfaces (`chat_completions.zig`, `anthropic.zig`, and `responses_api.zig` with `live_tool_gate = true`); a model can
  open its OWN block (`modelThinkOpener`).
- **Unified Track B streaming (`src/reply_stream.zig`, `src/stream_pump.zig`)**: Chat (`chat_completions.zig`),
  `/v1/messages` (`anthropic.zig`), and `/v1/responses` (`responses_api.zig`, `live_tool_gate = true`) all instantiate
  `ReplyStream` and run through `stream_pump.run`. Under `has_tools` (and unconstrained, `gated_stream`), `stepGatedLive`
  buffers until `streamShouldBufferForToolsScan` clears; `.hold_thinking` streams reasoning incrementally across all
  three surfaces (`heldThoughtSoFarScan` + `unstreamedReasoning`, never a resend) only while its start cannot move
  (prompt-opened or opener first), while a thought reopened after visible text arrives whole at its close; `ThinkScan`
  scans with a cursor.
- **The tools-path buffer keeps whole text; a split reads only the undelivered tail** (`text_delivered` in
  `ReplyStream`): the tool gate needs the turn from its start, so `text_buf` is never cleared on a text flush. A
  thought the model opens after visible text then split over the WHOLE buffer and shipped that text again as
  reasoning (the block read `Done\n<think>plan` after `Done` had streamed). The end-of-stream path already had this
  shape, since it rebuilds from the pending tokens only.
- **A per-token stream check scans only new bytes** (`ThinkScan`, `ToolHoldScan`, `ThoughtScan`: a marker overlap, not the
  reply); each has a whole-buffer twin kept as its oracle, and reset wherever its buffer starts anew (split, flush).
  Guards: the `incremental` tests in `think_tags.zig`, the format corpus and the tool-traffic replay.
- Thinking-off is enforced in the PROMPT; generated reasoning is ALWAYS delivered (every site splits via
  `splitThinkBlock(reading, text, true, …)`).
- **A thought is decided at its first byte when no opener can start it** (`think_tags.thinkOpenerPossible`: every opener
  starts with `<`); otherwise `ReplyStream` (`stepUngated`, `src/reply_stream.zig`) waits for the opener length (`reading.open().len`, 7 bytes for `<think>`). On the
  surface budget path (`armThinkBound` declined) the budget then counts from that earlier consumption.
- **An open thought streams only what its closed split delivers** (`trim(thought, "\n ")`): a trailing `"\n "` run and
  a close tag still arriving wait (`think_tags.settledReasoning` on the tools path, `think_tags.openThoughtFlush` /
  `closedThoughtDelta` on raw flushes). Streaming the newline before `</think>` made stream and non-stream differ.
- **A think tag is the model's own special token, never plain pieces that spell it** (`reply_tags.Reading`): where
  `<think>` and `</think>` are both added tokens of the tokenizer (Qwen, GLM, DeepSeek, MiMo; Hy4's `:opensource` pair
  aliases to them; `reply_tags.readingOf`), `decodeReply` writes each such token as `tag_lead` (U+FDD1) before its tag,
  and `Tags.find`, the one scan, takes only that spelling. A quote spelled by plain pieces is text in a thought or an
  answer, in a code span or not, and a token in a code span is still a tag; the stream arms and the whole reply
  read the same text, so they cannot disagree. A U+FDD1 a plain piece spells decodes as U+FFFD (streaming uses
  `reply_tags.ReplyDecoder` to carry partial lead prefixes across plain byte tokens, so split `0xEF`/`0xB7`/`0x91`
  tokens sanitize to U+FFFD identically to whole `decodeReply` and never reassemble a lead in `stop_sequences.Gate`).
  The lead never reaches a
  client, stored history, continuation prompt, budget encoder or token counter: every JSON string the server writes
  (`http.jsonEscape`, `responses.jsonEscape`), every parsed call (`tool_calls.dropLeads`), and every non-JSON exit
  (`responses_api.storeResponse`, `reply.soleThought`, `think_tags.reasoningWithinBudget`, `formatReasoningDetails`,
  `responsesReasoningTokenCount`) takes `reply_tags.withoutLead`, `stop_sequences` matches client stops across `tag_lead`
  and cuts before any immediately preceding lead (`EarlyStop`, `reply.settle` and every streaming `Gate` agree byte for
  byte), and lint
  `tag-lead-named` keeps `tag_lead` in `reply_tags.zig`; a tag no scan consumed (an opener in a thought, a stop cut inside a tag) is the tag as the model wrote it. A tokenizer without the
  pair, a constrained reply (`generation_stream.replyReading`) and a client's own text (a continuation prefill) keep the
  text reading below. Pins: the `token_cells` corpus test and the text-reading cell beside it.
- **A reply is read by ONE value, resolved from the tokenizer** (`reply_tags.Reading`, `readingOf`): `.text` (no think
  token pair: every tag is its text), `.token` (think tags are tokens, call openers text), `.call_token` (the call
  opener is an added token too: `<tool_call>` on Qwen and GLM, Hy4's `:opensource` pair), `.dsml` (DeepSeek: think
  tokens, and a DSML opener that is a plain `<` before the `｜DSML｜` token, so it is read as text). No flag stands
  beside it: a per-model fact about structure is an arm of this enum.
- **A call opens only at the model's opener token** (`.call_token`): `decodeReply` gives the opener token the lead it
  gives a think tag, and `tool_reading.nextOpener` (every reading, the cut and the stream hold) takes a `<tool_call…`
  only behind it; `<tool_call` spelled by plain pieces is text in a thought, an answer or a value, quoted or not, whole
  call or not. A call's markup starts at its lead (`Call.start`). The parsers know no lead: at their one entry
  (`parseToolCallsLead`) the text becomes `reply_tags.tokenOpenersAsText` (token openers bare, spelled ones hidden by a
  lead after their `<`, which `dropLeads`, `parseToolCallsOpen`'s `open_bare` cleanup and the JSON escapers take off
  again), and `tool_syntax.closerValueEnd` (`hermesParamEndsAt`, `argValueEndsAt`) applies the same `.call_token` lead
  rule so `tool_reading` and `tool_calls` end values at the same byte. Only the opener is marked: a closer is
  still read by the call's value rules. Not covered: a function-tag body spelled whole in prose
  (`<function=NAME>` with a `<parameter=`) still reads as the wrapper-less call the parser accepts, and DeepSeek cannot
  tell its own `｜DSML｜` token quoted from one written. Pins: `structure_cells`, `call_token_cells`.
- **Channel thought is structure only in the text reading** (`Reading.readsChannel`): a model with think tokens
  opens no channel thought, so `<|channel>thought` and `<channel|>` are its prose in a thought and in
  an answer (`Tags.find`, `thoughtCloseIn`, `ThinkScan`, `endsWithPartialThinkOpen`, `partialThinkCloseSuffixLen`, `tool_reading.opensCall`, `tool_progress.thoughtBefore`, `tool_schema.inferBareJsonToolCalls`,
  the stream arms' opener and content-tag strips); once `think_closed` is set, `ThinkScan` ignores stray closers before
  any re-opened opener, `.split_think` passes `opens_think and !think_closed`, and `hasCallMarker` ignores a strict
  prefix of `<tool_call` without `tag_lead` in `.call_token` so split plain spellings never regress `ThinkScan` to O(N²). A `<channel|>`
  a Qwen thought quoted used to close it and ship the rest of the thought as the answer.
- **Inside a thought the parse decides, where think tags are tokens**: a thought that closed is cut only at a whole
  call of the model's own dialect (`tool_reading.closedThoughtMarkupStart`: behind its lead in `.call_token`, a DSML
  call in `.dsml`, requiring `!c.lost` so a call that lost its close at the next opener never cuts; a container such as
  `<｜DSML｜ calls>`, `<｜DSML｜tool_calls>`, `<｜DSML｜function_calls>` or Hy4's `<tool_calls:opensource>` cuts
  only around at least one complete non-container own call); an opener it quotes, an empty or unfinished
  container, another dialect's example call and a call it never finished are its text. A
  call that opens in a thought ends before the thought's close or is that text, so it never takes the close as payload
  (`firstOutsideCalls`; `Tags.opened` says the text starts inside a thought the prompt opened, from `opens_think`,
  passed to `normalizeEmbeddedThinkBlocks` as well; `reply.leadingThoughtEnd` skips a closed leading thought in
  `parseToolCallsForRequest`, `declinedBareCall`, `unparsedOf` and `preambleOf`). A
  thought the reply ends inside is still cut at its first opener: that call is the declined one. In a multi-thought
  reply `normalizeEmbeddedThinkBlocks` cuts each closed thought with `trimThoughtMarkup` and any unclosed trailing
  thought with `trimLeakedToolMarkup` before joining them (marking cross-boundary opener/closer pairs so
  `splitThinkBlock` never re-cuts across thought boundaries), matching per-thought streaming cuts. A stream holds a
  thought from an opener to the thought's end (`MarkupCut.thoughtSendable`, keeping the code span the opener stands in)
  and then sends what the whole reply keeps (`closedThought`); the text reading keeps the cut at any opener.
- **The call dialect is read once, at load** (`chat.callDialect`): a load's template compile keeps it
  (`Compiled.dialect`), so no request renders the probe; a config built by hand still probes.
- **One `[tool-parse]` cut note per reply**: only the surface's settle is a final read; the probe before it
  (`reply.soleThought`, for a turn that may continue after its thought) reads under `PartialRead`.
- **In the text reading, a think tag inside an inline code span is text** (`tool_reading.Spans`, read by `Tags.find` for `indexOfThinkCloseTag`
  and `indexOfThinkOpenTag`, the ONE scan every surface and `normalizeEmbeddedThinkBlocks` use): a model explaining
  its format writes `` `<think>x</think>` `` into a thought or an answer. A span opens only where its closing run follows
  on the line (a backtick nothing pairs with is literal, as when reading calls), so a stream cannot judge a tag after
  an unpaired backtick from the bytes before it: `Tags.complete` is false there, the tag waits for the closing run or the
  line's end (`ThinkScan.unresolved`, `ContentStream.ready`, `think_tags.thoughtClose`), and the reply's end reads it as
  the whole reply does. `openThoughtFlush` keeps an open span in the buffer. A span ends with its line and three
  backticks are a fence. Tags quoted any other way (plain or double quotes) are still structure.
- **A thought the length limit cuts ends on what its split delivers** (`think_tags.cutThoughtDelta`): a lone opener is
  structure, and a thinking block or reasoning item opens at its first delta, so an empty thought streams none.
- **A token that opens an assistant turn ends the reply** (`ModelConfig.turn_opener`, merged into the eos ids at load
  by `mergeTokenizerStops`): the GLM pack answers, then writes `<|assistant|>` and a second short thought and answer,
  which rode out as content with an orphan `</think>`. The cause is the checkpoint, on serial and DFlash2 alike; the stop
  is the engine's boundary. A KLD run keeps the config's own eos set.
- **A closer in content is dropped wherever it lands, on every surface**: a stream drops the marker token
  (`isChannelMarkerToken`), so `normalizeEmbeddedThinkBlocks` cuts closers out of the content between and after blocks
  (`think_tags.spansWithoutClosers`; `stripLeadingOrphanClosers` handles leading orphan closers; a closer inside a code span is text) and `trimTrailingThinkClosers` keeps the tail.
  `<think>t</think>391</think>391` is content `391391` stream and non-stream.
- **Every stream's content arm is `think_tags.ContentStream`**: in the text reading a think tag token inside a code span is text
  (`CodeSpan` parity plus the bytes to the closing run, which `arrive`/`ready` queue the tokens behind it for); a `<think>` outside one re-opens a thought,
  which streams as reasoning joined by `\n\n` (`ThoughtJoin`) while the content parts around it are trimmed and
  joined by `\n`, as `normalizeEmbeddedThinkBlocks` merges them. Whitespace waits only as whole tokens.
  A re-opened thought cut by the end of the reply is reasoning on both sides. Anthropic gives a thought after
  text its own thinking block (a stopped block takes no deltas); Responses keeps one reasoning item, listed after
  the message when the stream opened it there (`responsesReasoningFirst`).
- **A live row never asserts that a model thinks**: a thought the model closes empty (`</think>42`) has no reasoning
  and no thinking block, on every surface. Rows 4 and 20 of `tests/test_format_matrix.sh` branch on an
  independent non-stream turn: a stream's billed reasoning tokens come from what it delivered, so they prove nothing.

## Loop stops

A short exact cycle convicts on SPAN (`degenerate.degenerate_loop_min_span` 128; a 24-wide map row is legit), near-repeat needs
THREE low ratios incl. PROGRESS (1024-token window, `degenerate.near_repeat_min_span` 4096), long-period tier 9..64 at 10 reps.
Cuts are intentional stops: `finish_reason "stop"`, `finish_details:{"type":"repetition_loop"}`, `[loop-stop]`
logged, non-streaming trimmed to the span start. Guard: `tests/test_loop_stop_signal.sh`.
The decode loop asks every tick through `degenerate.TailGuard`, which counts the window's distinct tokens as tokens arrive and runs the
full near-repeat judgement only when that vocabulary ratio could convict; `degenerateTail` is its oracle and must give the same verdict.
- **A loop convicted inside an open thought closes the thought instead of ending the turn** (`closeThoughtOnLoop`): a `stop` with no answer or call reads as a finished agent turn. The reasoning budget's early-stop line and closer are committed once per request (`[loop-recover]`) and the model answers; an answer-side loop, a second loop or no room before `max_tokens` keeps the cut. The line is built when the loop is convicted (`request_arm.loopCloseBound`), never armed at request start: a request carrying a `think_bound` is refused DFlash2 (`glmDflashEligible`). The forced tokens ride `commitThoughtClose` like the budget's, so stream and non-stream see the same bytes.
