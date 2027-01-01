//! `sushi --help`: the shared text with each enabled arch's flag lines, subcommand lines and `--think` words placed in it.
//! MLX-free, so a host test pins the whole text. The arch parts come from each arch's `flags` slot (`arch/flags.zig`).
const std = @import("std");
const settings_schema = @import("settings_schema.zig");
const meta = @import("arch/meta.zig");
const vtable = @import("arch/vtable.zig");
const flags = @import("arch/flags.zig");
const flag_value = @import("flag_value.zig");
const packs = @import("arch/config.zig");
const model_settings = @import("model_settings.zig");

/// Where `--think`'s words go; the marker line's indent is the paragraph's.
const think_marker = "@@think@@";
const think_indent: []const u8 = &@as([22]u8, @splat(' '));

const shared =
    \\sushi — Metal inference server for Apple Silicon
    \\
    \\Usage: sushi <command> [options]
    \\       sushi [options]
    \\
    \\Commands:
    \\  run <model>         Download if needed, serve it, and chat right here
    \\                      (a local model name or a HuggingFace "org/repo")
    \\                      @@think@@
    \\                      /think <effort> changes it in the chat;
    \\                      --tool on (or /tool on) lets the model search the
    \\                      web, fetch pages and read files in the current
    \\                      folder, read-only (off by default); /edit on|off
    \\                      (or the browser's Edit chip) adds write_file and
    \\                      edit_file, still inside that folder; they start
    \\                      off unless launched with --edit on; /cd
    \\                      <folder> moves that folder; /image <path> shows a
    \\                      vision model an image (a relative path is read
    \\                      from that folder). The prompt shows the folder and
    \\                      whether tools are on. The same chat opens in a
    \\                      browser at the URL it prints. /update installs
    \\                      a newer release and restarts the chat.
    \\  pull <model>        @@pull@@
    \\  list                Show the Sushi packs with their size, whether they
    \\                      are downloaded and whether this Mac meets their
    \\                      memory tier (the recommended one marked), then
    \\                      the other models on disk (hiding test-fixture
    \\                      folders unless --include-fixtures is given).
    \\                      Offline: the local models only.
    \\                      `sushi list --help` for options
    \\  serve               Start the server over ~/.sushi/models
    \\                      (every pulled model loads on demand by name)
    \\  launch <agent>      Configure + launch a coding agent CLI against the
    \\                      local server (claude, pi, omp, opencode, dsh,
    \\                      codex, hermes, zcode, grok, agy). `sushi launch <agent> -h`
    \\                      for options
    \\  mcp                 Run a workspace-confined stdio JSON-RPC 2.0 MCP server
    \\                      exposing Sushi chat/status tools and built-in Sushi
    \\                      coding workers. `sushi mcp --help` for options
    \\  kld capture|compare Write a teacher fixture (full-vocab logits at
    \\                      every greedy position), or teacher-force one
    \\                      through a model and report KLD / top-1 / NLL.
    \\                      `sushi kld --help` for options
    \\  bench               Bench a model in this process (--model <dir>), or
    \\                      drive a running server (--url; tests/bench.sh boots
    \\                      it and takes the box rules).
    \\                      `sushi bench --help` for options
    \\  repack <pack>       Rewrite an STQ pack in place into the
    \\                      pair-major layout. A shard is replaced only after
    \\                      its rewrite reads back equal; a cut-off run
    \\                      resumes when repeated. Stop any server using the
    \\                      pack first. Never downloads. Options:
    \\                      --pack-revision <id>  stamp the pack with a
    \\                        revision (config.json and every shard header)
    \\                      --shards <name-or-glob>  stamp only these shards
    \\                        (repeatable; a pattern matching nothing is
    \\                        refused)
    \\                      --unstamped <shard>  leave this shard without a
    \\                        stamp (repeatable; a symlinked shard needs it)
    \\                      --check  read only: every shard not unstamped
    \\                        carries the config's revision
    \\  memory-bill <pack>  Dry-load memory breakdown from pack headers and
    \\                      config without waking Metal or loading weights onto
    \\                      GPU. Prints resident/streamed weights, KV cache,
    \\                      arenas/scratch, S6 Metal margin, admitted chunk,
    \\                      and context fit (or refusal breakdown).
    \\                      `sushi memory-bill --help` for options
    \\  update              Replace this install with the newest release,
    \\                      after checking its SHA-256, its signature and
    \\                      that it runs; the old one stays as
    \\                      <install>.previous. --check only reports,
    \\                      --rollback swaps the previous one back.
    \\                      `sushi update --help` for options
    \\
    \\Options:
    \\  --model <dir>       Path to model directory
    \\  --alias <name>      Override the launch model's served model ID in /v1/models,
    \\                      /props, X-Sushi-Model, and response "model" fields (replaces
    \\                      its default folder/discovery ID; requires --model or
    \\                      `sushi run <model>` in serve mode; omitting `model` or
    \\                      sending "sushi" still routes to it)
    \\  --serve             Start HTTP server mode
    \\  --host <ip>         Bind address (default: 127.0.0.1 — this Mac only;
    \\                      0.0.0.0 opens it to the local network)
    \\  --port <n>          Bind port, 1..65535 (default: 12345, or `server.port` in
    \\                        ~/.sushi/model-settings.json)
    \\  --mcp-port <n>      Optional loopback HTTP MCP port on 127.0.0.1 (`POST /mcp`),
    \\                        0..65535 (default: 0 = off; 12346 when enabled via
    \\                        `server.mcp_port` in ~/.sushi/model-settings.json)
    \\  --mcp-root <dir>    Workspace root enabling confined file reads and
    \\                        built-in Sushi coding workers on the HTTP MCP
    \\                        listener (off by default)
    \\  --mcp-legacy-tools  Advertise legacy 14-tool names in MCP tools/list
    \\                        instead of the default 2-tool (board + fleet) surface
    \\  --fast-model <id>   Optional fast model ID for background tasks such as
    \\                        agent context compaction (default: use the active
    \\                        primary model; falls back automatically if RAM
    \\                        headroom is insufficient)
    \\  --ctx-size <n>      Maximum context length (default and 0: the model's max).
    \\                        A value above the model's window is refused.
    \\  --config-overrides <json>   JSON object deep-merged into EVERY
    \\                      model's config.json this process loads or
    \\                      discovers. Generic keys
    \\                      like max_position_embeddings hit everything.
    \\                      HF attention_factor replaces the computed YaRN
    \\                      mscale; vLLM attn_factor multiplies it.
    \\                      e.g. '{"text_config":{"rope_parameters":{"rope_type":
    \\                      "yarn","factor":4.0,"original_max_position_embeddings":
    \\                      262144},"max_position_embeddings":1048576}}'
    \\  --prompt, -p <text> Run one prompt and exit (also with run <model>)
    \\  --stream            Stream tokens as they are generated (with --prompt)
    \\  --max-tokens <n>    Max tokens to generate, at least 1 (default: 100); in --serve
    \\                      mode, the default for requests that omit the field
    \\  --temp <f>          Temperature, from 0 to 2. Offline: sampling temp (default 0.0).
    \\                      Serve: default for requests that omit `temperature`
    \\                      (otherwise the model's generation_config.json, then 1.0)
    \\  --top-p <f>         Serve-mode default top_p (above 0, at most 1) for requests that omit it
    \\                      (otherwise generation_config.json, then 1.0 = off)
    \\  --top-k <n>         Serve-mode default top_k (0 to 1000) for requests that omit it
    \\                      (otherwise generation_config.json, then 0 = off)
    \\  --ban-script <opt>  Suppress output tokens of a script at model load: off (default)
    \\                      or cjk (blocks CJK ideographs, Kana, Bopomofo, and CJK/fullwidth
    \\                      punctuation from sampling while leaving prompt tokenization intact;
    \\                      outranks model-settings.json `server.ban_script`)
    \\  --timeout <n>       Stall timeout in seconds: abort a request after n seconds
    \\                      WITHOUT producing a token (default: 300, 0=none). A request
    \\                      that keeps generating never times out, however long it runs.
    \\  --preserve-thinking on|off  Templates that read `preserve_thinking` (Qwen3.8)
    \\                      keep every turn's thinking (on, the template default)
    \\                      or only the latest user turn's (off). Request
    \\                      chat_template_kwargs > this flag > model-settings.json
    \\  --no-vision         Disable vision encoder (saves memory)
    \\  --vision-bf16       Keep a bf16 vision tower as stored instead of requantizing
    \\                      it to affine 8-bit at load (more memory, exact tower)
    \\  --vision            Load the vision tower on an SSD-streamed load too (off by
    \\                      default there, except for DeepSeek-V4.1:
    \\                      its weights come out of the expert cache)
    \\  --vision-dynamic    Load the vision tower on demand from disk when an uncached
    \\                      image or video arrives and detach after encoding (0 B at
    \\                      rest; implies vision enabled; outranks model-settings.json)
    \\  --no-vision-dynamic Keep the vision tower resident when vision is enabled
    \\                      (disables on-demand dynamic attach; outranks
    \\                      model-settings.json)
    \\  --no-prevent-sleep  Allow Mac idle sleep during inference and model
    \\                      loads. Display sleep is always allowed.
    \\  --no-continue-after-thought
    \\                      Return a reply that ends its turn with only its
    \\                      thinking as it is: no answer or tool call. By default
    \\                      sushi closes the thought and lets the model continue
    \\                      once (finish_details says so). Outranks the setting.
    \\  --skip-mem-preflight  Bypass the model-load free-RAM pre-flight that
    \\                        refuses a load whose weights + warmup headroom
    \\                        look too big for current free memory. The check
    \\                        is conservative (macOS reclaims file cache as
    \\                        Metal allocates); use this if a load you know fits
    \\                        is being refused. A genuine over-commit can
    \\                        hard-crash the server.
    \\  --no-mtp-lookup     Turn off the prompt-lookup drafts inside MTP
    \\                        rounds (default: ON).
    \\  --no-mtp            Disable the native MTP head. Qwen loads it
    \\                        and runs it by default. On
    \\                        DeepSeek-V4.1 it turns DSpark off.
    \\  --mtp               Force the MTP head ON. Qwen runs it by default;
    \\                        an SSD-streamed pack that cannot stream its head
    \\                        refuses --mtp.
    \\  --mtp-min-depth <n> Fewest tokens an MTP round drafts, 1..8
    \\                        (default 1). Every depth the planner picks
    \\                        stays inside --mtp-min-depth..--mtp-max-depth;
    \\                        equal values pin one depth. DeepSeek-V4.1:
    \\                        DSpark verifies depth + 1 rows (its block
    \\                        is 5 drafts); a min above 1 never takes a
    \\                        plain step.
    \\  --mtp-max-depth <n> Most tokens an MTP round drafts, 1..8 (default:
    \\                        adaptive — the EV controller plans depth
    \\                        per round up to 8 on eligible M5 NAX targets,
    \\                        otherwise 6, lower on silicon with a measured
    \\                        verify-width cliff; SUSHI_MTP_ADAPTIVE=0
    \\                        reverts to the fixed windowed controller,
    \\                        cap 3). A --mtp-min-depth above that default
    \\                        lifts it. Each machine finds its own range.
    \\  --mtp-lookup-max-depth <n>
    \\                      Most tokens a prompt-lookup copy round drafts,
    \\                      1..8 (default: follows --mtp-max-depth). Lets a
    \\                      copied passage verify wider than the neural MTP
    \\                      depth while the MTP head stays shallow.
    \\  --max-mtp-ctx <n>   Keep MTP speculative decoding OFF past <n>
    \\                        context tokens (default: 0 = no ceiling).
    \\                        A verify row is BYTES, so on a long-context
    \\                        trunk a round can cost more than the serial
    \\                        steps it replaces. A request whose prompt is
    \\                        past <n> decodes serially, and one that
    \\                        GENERATES past it switches mid-flight. The
    \\                        bound is inclusive (<n> itself still drafts)
    \\                        and it outranks `enable_mtp:true` in the
    \\                        request body.
    \\  --drop-expert <n>   Never load or pick the n least-used routed experts of
    \\                      every layer, ranked by the pack's expert_usage.json,
    \\                      on a quantized pack that carries one and streams its
    \\                      experts (n a multiple of 8; default 0 = off). A
    \\                      token's pick moves to its next-best expert; the
    \\                      memory bill shrinks by the dropped bytes. Answers
    \\                      change, so score it with `sushi kld compare`.
    \\  --loop [<dir|off>]  Looped-decoder models only (experimental): enable recurrent core passes
    \\                      using the pack's baked <model-dir>/loop/ adapter or an
    \\                      explicit export directory (default: off; 'off' disables
    \\                      looping).
    \\  --no-loop           Looped-decoder models only: disable looped decoding and
    \\                      run the stock model.
    \\  --loop-depth <T>    Passes of the looped core, 1..8 (default: the export's
    \\                      trained pass count; 1 runs stock unless the export is a
    \\                      control run).
    \\  --loopcd-omega <w>  With --loop past one pass: LoopCD-Hidden weight, 0..4
    \\                      (default 0, off). Extrapolates the final pass output w
    \\                      further from the --loopcd-ref pass at its own RMS on
    \\                      thinking rows.
    \\  --loopcd-ref <r>    LoopCD-Hidden reference pass: first, or prev (the pass
    \\                      before the last; default).
    \\  --loop-exit-cos <c> DeepSeek-V4.1 with --loop at depth >= 3: cosine threshold,
    \\                      0.95..1 in 0.001 steps (default 1, off). Skips pass 3 per
    \\                      decode step when passes 1 and 2 already agree (e.g. 0.999
    \\                      strictest, 0.98 balanced, 0.95 faster).
    \\  --lora <dir>        Supported Cooler models only: load a non-recurrent LoRA
    \\                      adapter directory (adapter_config.json + adapter.safetensors).
    \\                      Cannot be combined with --loop.
    \\  --mtp-lora <dir>    Supported Cooler models only: load an independent MTP-only
    \\                      LoRA adapter directory and merge it into the MTP head weights
    \\                      at load time (FAST6-G1 by default; SUSHI_M5_MTP_LORA_MERGE=fast6|bf16|0).
    \\                      Can be combined with --lora; cannot be combined with --loop.
    \\  --kv-quant <mode>   KV-cache quantization scheme:
    \\                        8 — symmetric INT8 (group_size=16, FP16 scales);
    \\                          default on every model but DeepSeek-V4.1, where
    \\                          omitting keeps stock NVFP4 and `--kv-quant 8`
    \\                          opts in. 6 or 4 — affine group quant (gs=64).
    \\                        16 (or `off` / 0) keeps dense bf16 KV. Outranks
    \\                          model-settings.json `kv_quant`. Per-request
    \\                          override via the `kv_quant` body field.
    \\  --prefill-chunk-max <n>
    \\                      The widest prefill chunk any forward of this model runs:
    \\                        512, 1024, 2048, 4096, 8192 or 16384 rows (default: the
    \\                        width the model's own prefill starts at). Any other value is
    \\                        refused. It outranks the model's prefill_chunk_max
    \\                        setting.
    \\  --prefill-chunk-min <n>
    \\                      The narrowest width a prompt may run at, one of the same
    \\                        widths (default 512). A prompt that does not fit at a
    \\                        wider rung steps down to this floor instead of being
    \\                        refused. Equal to the max, it pins every prompt to it
    \\                        and turns the per-chunk adaptive width off. Outranks
    \\                        the model's prefill_chunk_min setting.
    \\  --max-concurrent <n>  How many requests of each model run at once, at
    \\                        least 1 (default: 1, or the settings file's
    \\                        server max_concurrent; a value you set is held to
    \\                        the model's own batch width). The next one waits
    \\                        in the queue until a slot frees. It outranks the
    \\                        model's own max_concurrent setting; a model that
    \\                        owns its decode state always serves one at a
    \\                        time. Each model's prefix cache keeps this many
    \\                        conversations in RAM.
    \\  --prefill-decode-share <s>
    \\                      Target decode wall-time share during another
    \\                        request's prefill (0..0.9); never narrows
    \\                        chunks. Default 0.25.
    \\  --prefix-cache-mem <n>{KB,MB,GB}
    \\                      Turn on RAM retention of idle prefix-cache
    \\                        entries with this KV-bytes budget (default:
    \\                        off; prefixes live on the SSD tier).
    \\                      Evicts LRU entries until the budget fits.
    \\                      Pass 0 (or off) to keep RAM retention off.
    \\  --prefix-cache-disk <n>{KB,MB,GB}
    \\                      SSD tier byte budget for the prefix cache
    \\                        (default: on, min(32 x context x bytes per
    \\                        token + 2GB, 20GB, free disk - 4GB)).
    \\                      Sizes are binary: 1GB = 1 GiB.
    \\                      Seen prefixes persist under ~/.sushi/kv-cache
    \\                        (SUSHI_PREFIX_CACHE_DIR) and are restored
    \\                        across restarts instead of recomputed. 0/off
    \\                        disables the tier; with RAM retention also off
    \\                        (the default) that ends all prefix reuse.
    \\  --kv-offload <mode>  [Experimental] Spill KV-cache pages to the SSD and prefetch them behind decode
    \\                      so long contexts at high concurrency fit in RAM: on (the memory
    \\                      bill sizes the RAM slab pool itself; refuse load if none fits)
    \\                      or off (default). Archs with no offloadable KV ignore it.
    \\                      Outranks model-settings.json `server.kv_offload`.
    \\  --kv-offload-dir <path>
    \\                      [Experimental] Absolute directory for live KV pages. Defaults to
    \\                      $SUSHI_PREFIX_CACHE_DIR/kv_offload or $HOME/.cache/sushi/kv_offload.
    \\  --ssm-checkpoint-max <n>
    \\                      Cap on SSM checkpoint states held in memory per
    \\                        cache entry (default: 16). The first and the
    \\                        newest are always kept; beyond the cap the
    \\                        interior is thinned. 0 = unlimited, bounded only
    \\                        by the prefix cache's byte budget. It never
    \\                        thins the restore points on SSD, which keep
    \\                        every 8192 tokens and each prompt's end
    \\                        (--prefix-cache-disk sizes them).
    \\  --wired <mode>      Keep loaded model weights, expert slabs, and arenas
    \\                        pinned in wired RAM via mlock on macOS so macOS's
    \\                        GPU wired collector cannot drop idle weights to
    \\                        the VM compressor: auto (default: pin what fits,
    \\                        warn if vm.user_wire_limit caps it), on (require
    \\                        pinning; refuse load if mlock fails), or off.
    \\  --wired-margin-gib <n>
    \\                      Extra headroom kept unplanned under iogpu.wired_limit_mb
    \\                        (default:
++ std.fmt.comptimePrint(" {d} = auto, GPU floor + 512 MiB slack; integers {d}..{d}).\n", .{ model_settings.default_wired_margin_gib, model_settings.wired_margin_gib_min, model_settings.wired_margin_gib_max }) ++
    \\  --expert-pick-tolerance <n>
    \\                      LOSSY, streamed packs only (deprecated; prefer
    \\                        --expert-cache-bias; default: 0 = off, exact
    \\                        routing). A routed expert missing from the
    \\                        cache is replaced by the best cached expert the
    \\                        router did not pick, when that expert's probability
    \\                        is at least (1 - n) x the missed one's. 0..0.6;
    \\                        0.3 is a mild setting. A sigmoid router
    \\                        compares sigmoid probabilities.
    \\  --expert-cache-bias <level|n>
    \\                      LOSSY, DeepSeek-V4.1, Qwen 4, Mistral 5 (Nano/Flash),
    \\                        and Hy4.1 Flash streamed packs only
    \\                        (default: off = exact routing).
    \\                        Accepts a calibrated preset (off, verylow, low,
    \\                        medium, high, max, auto) or a raw log-weight
    \\                        tolerance delta (0..2) on the unified scale
    \\                        (0.20/0.40/0.70/1.20/2.00). `auto` starts at medium
    \\                        (0.70) and walks strictly inside [verylow (0.20),
    \\                        high (1.20)] from live decode hit rates. At decode
    \\                        widths the router favours cached near-ties while
    \\                        routing weights stay unbiased. Ignored when
    \\                        --expert-pick-tolerance is set.
    \\                        Every active preset auto-calibrates per layer from
    \\                        router flip gaps (512 samples/layer, 1-in-8
    \\                        staggered stride), caches normalized ratios (v4,
    \\                        mean 1.0) under ~/.sushi/cache/bias-auto/, and
    \\                        clamps to [0.25x, 3x] of the preset mean; switching
    \\                        presets reuses cached ratios immediately.
    \\  --memory-budget-gb <n[.d]>
    \\                      Total RAM budget (GiB, up to 1 decimal digit, e.g. 46
    \\                        or 45.5) for streaming routed experts from SSD
    \\                        (Sushi pack or source checkpoint): resident weights,
    \\                        expert cache, streaming scratch, and planned
    \\                        serving/KV/vision overhead all stay within <n[.d]>
    \\                        GiB. Can be combined with --weight-budget-gb.
    \\  --weight-budget-gb <n[.d]>
    \\                      Weight + expert cache budget cap (GiB, up to 1 decimal
    \\                        digit, e.g. 40 or 40.5) for streaming routed experts
    \\                        from SSD: resident weights, MTP head, stream buffers,
    \\                        and expert cache stay within <n[.d]> GiB. Can be
    \\                        combined with --memory-budget-gb (must be <= it).
    \\  --ssd-budget-gb <n> Alias for --weight-budget-gb (whole GiB). Stream
    \\                        routed experts from SSD within a weights-only budget
    \\                        of <n> GiB: the trunk, the MTP head and the routed
    \\                        experts with their stream buffers; the expert cache
    \\                        is what is left. Cannot be combined with
    \\                        --weight-budget-gb.
    \\  --engram-cache-rows <auto|off|0|256K|512K|1M|2M|4M|8M|16M>  Rows per Engram table.
    \\  --engram-resident-scales <auto|on|off>  Keep e8m0 scales in RAM.
    \\                        DeepSeek auto uses 4M rows and RAM scales (~3.76 GB) on >=256 GiB, 1M and disk (~0.57 GB) below.
    \\  --ssd-prefetch <n|auto>  Streamed-expert prefetch read cap (default: 0, off).
    \\                        `auto` starts at 65 and adapts the cap to the
    \\                        prefetch's observed hit/waste/late rate (range 10..100).
    \\                        The share, in percent (0..100), of this Mac's SSD
    \\                        read rate (measured at load) that the expert
    \\                        reads of a streamed load may use, the reads a
    \\                        route waits for and the prefetch's together.
    \\                        0 = no prefetch; 65 is the tuned cap on a fast
    \\                        SSD; lower it to leave the SSD to other programs.
    \\  --model-dir <dir>   Directory of models to discover at startup.
    \\                        Discovered siblings appear in /v1/models and
    \\                        can be loaded on-demand via /v1/load-model
    \\                        (or by sending a request with model=<id>).
    \\                        REPEATABLE (up to 8) — pass it once per folder
    \\                        your models live in. Scanned in order; the
    \\                        first folder wins a repeated model id, and a
    \\                        folder that can't be opened is skipped.
    \\  --hf-cache          Also discover models from the Hugging Face Hub cache
    \\                        ($HF_HUB_CACHE, $HF_HOME/hub, or
    \\                        ~/.cache/huggingface/hub) read-only. Off by default;
    \\                        can also be toggled in WebUI Settings or Models.
    \\  --max-resident-models <n>
    \\                      Maximum loaded models in memory (default: 3).
    \\                        ensureLoaded evicts LRU before exceeding.
    \\  --max-resident-mem <n>{KB,MB,GB}|auto
    \\                      Summed resident-bytes cap across all loaded
    \\                        models. Default 'auto' = 80% of GPU wired
    \\                        limit at startup. Pass 0 to disable.
    \\  --idle-evict-secs <n>
    \\                      Evict .ready entries with refcount==0 if
    \\                        idle for this many seconds. Default: off; 0 = off.
    \\  --gpu-warm-secs <n> Keep the GPU awake for this many seconds after
    \\                        the last request, so the next one starts
    \\                        without a wake-up delay (default: 60, 0 = off).
    \\  --no-metrics        Turn off the metrics at GET /metrics and /metrics.json
    \\                        (on by default; POST /metrics/enable turns them back
    \\                        on). --metrics is accepted and does nothing.
    \\  --no-tool-autocorrect
    \\                      Disable tool-call ARGUMENT auto-correct — the
    \\                        coercion of parsed args to the tool schema's
    \\                        declared types (e.g. Python `False` -> JSON
    \\                        `false`). Args then pass through as the model
    \\                        emitted them (still valid JSON). Default: on.
    \\  --internal-key-file <path>       Mode control key (SUSHI_INTERNAL_KEY_FILE).
    \\  --cache-transfer-key-file <path> Cache transfer key (SUSHI_CACHE_TRANSFER_KEY_FILE).
    \\  --ablation-profiles-dir <path>   Profile directory (SUSHI_ABLATION_PROFILES_DIR).
    \\  --ablation-key-file <path>       Profile key (SUSHI_ABLATION_KEY_FILE).
    \\  --adaptive-tp       Prewarm resident DeepSeek STQ views for TP1, TP2 and TP4.
    \\  --api-key <token>   Require this key on every request (OpenAI/
    \\                        Anthropic/Gemini APIs + metrics; the chat page
    \\                        is served open and asks for the key).
    \\                        Accepts Authorization: Bearer, x-api-key,
    \\                        x-goog-api-key, HTTP Basic (key = password),
    \\                        or ?api_key=. /health stays open. Unset = no
    \\                        auth (default); an empty key is refused.
    \\  --api-key-strict    Require the key from loopback too (localhost is
    \\                        exempt by default). For embedders that want
    \\                        "only the key holder drives inference" on a
    \\                        shared machine. No effect without --api-key
    \\                        or --admin-key.
    \\  --api-key-env <VAR> Read the key from environment variable VAR
    \\                        instead of argv (the process table is
    \\                        world-readable). An unset or empty VAR exits
    \\                        with an error rather than start open.
    \\  --admin-key <token> Require this key on admin, settings, model-control,
    \\                        and download routes from every peer (including
    \\                        loopback) while keeping inference keyless (unless
    \\                        --api-key is also set). Also unlocks remote
    \\                        downloads. An empty key is refused.
    \\  --admin-key-env <VAR>
    \\                      Read the admin key from environment variable VAR
    \\                        instead of argv. An unset or empty VAR exits
    \\                        with an error rather than start open.
    \\  --log-level <lvl>   Log level: error, warn, info, debug (default: info)
    \\  --log-file <path>   Persist the server log ("off" disables).
    \\                      Default: ~/.sushi/logs/sushi-<port>.log
    \\  --rank <n>          Tensor-parallel rank (overrides MLX_RANK)
    \\  --world-size <n>    Tensor-parallel world size (overrides MLX_WORLD_SIZE)
    \\  --tp-coord <ip:p>   JACCL coordinator address (overrides MLX_JACCL_COORDINATOR)
    \\  --ibv-devices <p>   JACCL IBV device matrix JSON path or string (overrides MLX_IBV_DEVICES)
    \\  --tp-reconnect-ms <n>
    \\                      Static TP reconnect window in ms on transport loss
    \\                        (default: 5000, overrides SUSHI_TP_RECONNECT_MS; 0 = exit immediately)
    \\  --no-update-check   Never ask GitHub for a newer release (a server
    \\                        otherwise checks at most once a day)
    \\  --version           Print version and exit
    \\  --help, -h          Show this help
    \\
;

fn thinkOrderBuf(out: *[meta.enabled.len]*const vtable.ArchVTable) []*const vtable.ArchVTable {
    var n: usize = 0;
    for (vtable.all()) |vt| {
        if (vt.flags.think_help != null) {
            out[n] = vt;
            n += 1;
        }
    }
    for (0..n) |i| {
        var j = i;
        while (j > 0 and (out[j].flags.think_rank orelse 255) < (out[j - 1].flags.think_rank orelse 255)) : (j -= 1) {
            const a = out[j];
            out[j] = out[j - 1];
            out[j - 1] = a;
        }
    }
    return out[0..n];
}

fn appendSlice(buf: []u8, pos: *usize, src: []const u8) void {
    @memcpy(buf[pos.* .. pos.* + src.len], src);
    pos.* += src.len;
}

fn appendThinkRefusalFor(buf: []u8, pos: *usize, vt: *const vtable.ArchVTable) void {
    const cvt = @import("arch/chat_vtable.zig").getOpt(vt.tag) orelse return;
    const eff = cvt.effort orelse return;
    switch (eff) {
        .table => |table| {
            appendSlice(buf, pos, table.label);
            appendSlice(buf, pos, " ");
            var first = true;
            for (table.table.rows, @import("effort_types.zig").table_words) |r, w| {
                if (!r.offered) continue;
                if (!first) appendSlice(buf, pos, "|");
                appendSlice(buf, pos, @tagName(w));
                first = false;
            }
        },
        .fixed => |arms| {
            std.debug.assert(arms.len > 0 and arms[0].effort == .off);
            const words = vt.flags.think_refusal.?;
            std.debug.assert(std.mem.indexOf(u8, words, "off") != null);
            appendSlice(buf, pos, words);
        },
    }
}

fn wrapParagraph(comptime paragraph: []const u8, comptime indent: []const u8, comptime max_width: usize) []const u8 {
    comptime {
        @setEvalBranchQuota(10_000);
        var out: []const u8 = "";
        var line_len: usize = 0;
        var it = std.mem.tokenizeScalar(u8, paragraph, ' ');
        while (it.next()) |word| {
            if (line_len == 0) {
                out = out ++ word;
                line_len = word.len;
            } else if (line_len + 1 + word.len <= max_width) {
                out = out ++ " " ++ word;
                line_len += 1 + word.len;
            } else {
                out = out ++ "\n" ++ indent ++ word;
                line_len = word.len;
            }
        }
        return out;
    }
}

const pull_placeholder = "@@pull@@";
const pull_short_clause = if (packs.pull_short_names.len > 0) "a short name (" ++ packs.pull_short_names ++ ") or " else "";
const pull_help = wrapParagraph(
    "Download a Sushi pack from the Hugging Face org beamster into ~/.sushi/models: " ++ pull_short_clause ++ "beamster/<repo>. Warns when this Mac has less memory than the pack's documented tier, then pulls anyway. `sushi pull --help` for options",
    think_indent,
    50,
);

/// What `sushi pull --help` and `sushi list --help` print; the rest of the text is `text()`.
pub const pull_usage = "usage: sushi pull <model> [--connections <n>]\n  " ++ wrapParagraph(
    "<model> is " ++ pull_short_clause ++ "beamster/<repo>; it downloads into the models folder. `sushi --help` lists the packs.",
    "  ",
    74,
) ++ "\n  --connections <n>  Parallel connections per large file, 1..16 (default: 2, or\n" ++
    "                     `server.download_connections` in ~/.sushi/model-settings.json).\n";
pub const list_usage =
    \\usage: sushi list [--hf-cache] [--include-fixtures]
    \\  Show the Sushi packs and the other models on disk.
    \\  --hf-cache          Also include models from the Hugging Face Hub cache.
    \\  --include-fixtures  Also include local test-fixture folders (tiny-models, test-fixtures).
    \\
;
const memory_bill_arch_options =
    \\  --qwen-gdn <16|32>        GDN recurrent state width
    \\
;

pub const memory_bill_usage =
    \\usage: sushi memory-bill <pack> [options]
    \\  Offline dry-load memory breakdown (reads config.json, shard headers, and any
    \\  cached .plan.bin envelope without waking Metal or loading weights onto GPU).
    \\  Exits 0 when the load fits, 1 on refusal (still printing the full breakdown).
    \\
    \\Options:
    \\
++ settings_schema.comptimeMemoryBillOptionsHelp(memory_bill_arch_options, "--drop-expert") ++
    \\  -h, --help                Show this help text
    \\
;

var think_values_buf: [512]u8 = undefined;
var think_values_len: usize = 0;
var think_values_ready: std.atomic.Value(bool) = .init(false);

/// `--think`'s accepted words, derived at runtime from each enabled arch's `ChatVTable.effort`.
pub fn thinkValues() []const u8 {
    if (!think_values_ready.load(.acquire)) {
        var order_buf: [meta.enabled.len]*const vtable.ArchVTable = undefined;
        const order = thinkOrderBuf(&order_buf);
        var pos: usize = 0;
        for (order, 0..) |vt, i| {
            if (i > 0) appendSlice(&think_values_buf, &pos, ", ");
            appendThinkRefusalFor(&think_values_buf, &pos, vt);
        }
        think_values_len = pos;
        think_values_ready.store(true, .release);
    }
    return think_values_buf[0..think_values_len];
}

var known_commands_buf: [512]u8 = undefined;
var known_commands_len: usize = 0;
var known_commands_ready: std.atomic.Value(bool) = .init(false);

/// The commands the launcher takes: its own, the archs', and the rest.
pub fn knownCommands() []const u8 {
    if (!known_commands_ready.load(.acquire)) {
        var pos: usize = 0;
        appendSlice(&known_commands_buf, &pos, "run, pull, list, launch, mcp, kld, bench, repack, memory-bill, ");
        var cmds_buf: [flags.max_commands]flags.Command = undefined;
        for (flags.collectCommands(&cmds_buf)) |c| {
            appendSlice(&known_commands_buf, &pos, c.name);
            appendSlice(&known_commands_buf, &pos, ", ");
        }
        appendSlice(&known_commands_buf, &pos, "update, or serve");
        known_commands_len = pos;
        known_commands_ready.store(true, .release);
    }
    return known_commands_buf[0..known_commands_len];
}

var help_text_buf: [65536]u8 = undefined;
var help_text_len: usize = 0;
var help_text_ready: std.atomic.Value(bool) = .init(false);

fn insertBeforeBuf(buf: []u8, len: *usize, anchor: []const u8, chunk: []const u8) void {
    var needle_buf: [128]u8 = undefined;
    needle_buf[0] = '\n';
    @memcpy(needle_buf[1 .. 1 + anchor.len], anchor);
    const needle = needle_buf[0 .. 1 + anchor.len];
    const at = std.mem.indexOf(u8, buf[0..len.*], needle) orelse @panic("--help anchor missing");
    const ins = at + 1;
    std.mem.copyBackwards(u8, buf[ins + chunk.len .. len.* + chunk.len], buf[ins..len.*]);
    @memcpy(buf[ins .. ins + chunk.len], chunk);
    len.* += chunk.len;
}

fn replaceMarkerBuf(buf: []u8, len: *usize, marker: []const u8, replacement: []const u8) void {
    const at = std.mem.indexOf(u8, buf[0..len.*], marker) orelse @panic("--help marker missing");
    const tail_start = at + marker.len;
    const tail_len = len.* - tail_start;
    const new_tail = at + replacement.len;
    if (replacement.len > marker.len) {
        std.mem.copyBackwards(u8, buf[new_tail .. new_tail + tail_len], buf[tail_start .. tail_start + tail_len]);
    } else if (replacement.len < marker.len) {
        std.mem.copyForwards(u8, buf[new_tail .. new_tail + tail_len], buf[tail_start .. tail_start + tail_len]);
    }
    @memcpy(buf[at .. at + replacement.len], replacement);
    len.* = new_tail + tail_len;
}

pub fn text() []const u8 {
    if (!help_text_ready.load(.acquire)) {
        var len: usize = shared.len;
        @memcpy(help_text_buf[0..len], shared);
        for (packs.gate_order) |t| {
            const vt = vtable.getOpt(t) orelse continue;
            for (vt.flags.help) |chunk| {
                insertBeforeBuf(&help_text_buf, &len, chunk.before, chunk.text);
            }
        }
        replaceMarkerBuf(&help_text_buf, &len, pull_placeholder, pull_help);
        var think_buf: [4096]u8 = undefined;
        var think_pos: usize = 0;
        appendSlice(&think_buf, &think_pos, "--think <value>: ");
        var order_buf: [meta.enabled.len]*const vtable.ArchVTable = undefined;
        for (thinkOrderBuf(&order_buf)) |vt| {
            for (vt.flags.think_help.?) |c| {
                if (c == '\n') {
                    appendSlice(&think_buf, &think_pos, "\n");
                    appendSlice(&think_buf, &think_pos, think_indent);
                } else {
                    think_buf[think_pos] = c;
                    think_pos += 1;
                }
            }
        }
        replaceMarkerBuf(&help_text_buf, &len, think_marker, think_buf[0..think_pos]);
        help_text_len = len;
        help_text_ready.store(true, .release);
    }
    return help_text_buf[0..help_text_len];
}

fn helpDocuments(haystack: []const u8, flag: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, from, flag)) |at| : (from = at + 1) {
        const end = at + flag.len;
        const before_ok = at == 0 or haystack[at - 1] == ' ' or haystack[at - 1] == '\n';
        const after_ok = end == haystack.len or haystack[end] == ' ' or haystack[end] == ',' or haystack[end] == '\n';
        if (before_ok and after_ok) return true;
    }
    return false;
}

test "--help covers every LaunchFlag, arch_flags option, and settings_schema key" {
    const body = text();
    try std.testing.expect(std.mem.indexOf(u8, body, "{{") == null);
    inline for (std.meta.tags(flag_value.LaunchFlag)) |tag| {
        const spec = flag_value.launchFlagSpec(tag);
        if (spec.in_help) {
            try std.testing.expect(helpDocuments(body, spec.name));
            if (spec.short_alias) |alias| try std.testing.expect(helpDocuments(body, alias));
        }
    }
    var opts_buf: [flags.max_options]flags.Option = undefined;
    for (flags.collectOptions(&opts_buf)) |opt| {
        try std.testing.expect(helpDocuments(body, opt.name));
    }
    for (settings_schema.model_keys) |k| {
        if (k.cli_flag) |f| try std.testing.expect(helpDocuments(body, f));
        if (k.cli_neg_flag) |f| try std.testing.expect(helpDocuments(body, f));
    }
    for (settings_schema.server_keys) |k| {
        if (k.cli_flag) |f| try std.testing.expect(helpDocuments(body, f));
        if (k.cli_neg_flag) |f| try std.testing.expect(helpDocuments(body, f));
    }
    for (settings_schema.board_keys) |k| {
        if (k.cli_flag) |f| try std.testing.expect(helpDocuments(body, f));
        if (k.cli_neg_flag) |f| try std.testing.expect(helpDocuments(body, f));
    }
    var order_buf: [meta.enabled.len]*const vtable.ArchVTable = undefined;
    if (thinkOrderBuf(&order_buf).len > 0) try std.testing.expect(thinkValues().len > 0);
}

test "--help is byte for byte what it has always printed, every arch built" {
    if (std.meta.tags(meta.Tag).len != 4) return error.SkipZigTest;
    try std.testing.expectEqualStrings(@embedFile("fixtures/help.txt"), text());
}

test "the arch gate order and the packs' product names make the refusal lists" {
    if (std.meta.tags(meta.Tag).len != 4) return error.SkipZigTest;
    try std.testing.expectEqualStrings(
        "qwen4_exp (Qwen3.8-Flash-Next), deepseek_v41 (DeepSeek-V4.1-Flash), mistral5 (Mistral 5), and hy_v4_flash (Hy4.1-Flash)",
        packs.served_list,
    );
    try std.testing.expectEqualStrings("qwen4_exp, deepseek_v41, mistral5 or hy_v4_flash", packs.served_types_or);
    try std.testing.expectEqualStrings("Mistral 5 low|high|max, Hy4.1 Flash off|low|medium|high|xhigh|max, Qwen3.8FN off|low|medium|xhigh", thinkValues());
    try std.testing.expectEqualStrings("qwen3.8-flash-next[:tag], qwen4-35b-a3b[:tag], deepseek-v4.1-flash[:tag], nemochonk-nano[:tag], nemochonk-flash[:tag], hy4.1-flash[:tag]", packs.pull_short_names);
    try std.testing.expectEqualStrings("run, pull, list, launch, mcp, kld, bench, repack, memory-bill, update, or serve", knownCommands());
}

test "arch meta publishes every pack family with its pull short names" {
    if (comptime !meta.has("mistral5")) return error.SkipZigTest;
    try std.testing.expect(comptime meta.isPublished(.mistral5));
    try std.testing.expect(std.mem.indexOf(u8, meta.pull_short_names, "nemochonk-nano[:tag]") != null);
    try std.testing.expect(std.mem.indexOf(u8, meta.pull_short_names, "nemochonk-flash[:tag]") != null);
}

test "every serving and bento unit root enables allow_stack_tracing" {
    const t = std.testing;
    const io = t.io;
    const cwd = std.Io.Dir.cwd();
    const main_src = try cwd.readFileAlloc(io, "src/main.zig", t.allocator, .limited(1 << 20));
    defer t.allocator.free(main_src);
    try t.expect(std.mem.indexOf(u8, main_src, "allow_stack_tracing = true") != null);

    var checked: usize = 0;
    const checkUnitFile = struct {
        fn run(dir: std.Io.Dir, rel: []const u8, allow_main_forward: bool) !void {
            const bytes = try dir.readFileAlloc(std.testing.io, rel, std.testing.allocator, .limited(1 << 20));
            defer std.testing.allocator.free(bytes);
            const has_direct = std.mem.indexOf(u8, bytes, "allow_stack_tracing = true") != null;
            const has_forward = allow_main_forward and std.mem.indexOf(u8, bytes, "pub const std_options = main_mod.std_options;") != null;
            if (!has_direct and !has_forward) {
                std.debug.print("unit root missing allow_stack_tracing = true: {s}\n", .{rel});
                return error.MissingAllowStackTracing;
            }
        }
    }.run;

    var src_dir = try cwd.openDir(io, "src", .{ .iterate = true });
    defer src_dir.close(io);
    var src_it = src_dir.iterate();
    while (try src_it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, "_unit.zig")) continue;
        try checkUnitFile(src_dir, entry.name, std.mem.eql(u8, entry.name, "host_http_unit.zig"));
        checked += 1;
    }

    try checkUnitFile(cwd, "src/trellis/unit.zig", false);
    checked += 1;

    var bento_dir = try cwd.openDir(io, "src/bento", .{ .iterate = true });
    defer bento_dir.close(io);
    var bento_it = bento_dir.iterate();
    while (try bento_it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.eql(u8, entry.name, "unit.zig") and !std.mem.endsWith(u8, entry.name, "_unit.zig")) continue;
        try checkUnitFile(bento_dir, entry.name, false);
        checked += 1;
    }

    try t.expect(checked >= 20);
}
