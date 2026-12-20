//! `sushi --help`: the shared text with each enabled arch's flag lines, subcommand lines and `--think` words placed in it.
//! MLX-free, so a host test pins the whole text. The arch parts come from each arch's `flags` slot (`arch/flags.zig`).
const std = @import("std");
const settings_schema = @import("settings_schema.zig");
const registry = @import("arch/registry.zig");
const flags = @import("arch/flags.zig");
const flag_value = @import("flag_value.zig");
const packs = @import("arch/config.zig");
const model_settings = @import("model_settings.zig");

/// Where `--think`'s words go; the marker line's indent is the paragraph's.
const think_marker = "@@think@@";
const think_indent: []const u8 = &@as([22]u8, @splat(' '));

const shared =
    \\sushi — MLX inference server for Apple Silicon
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
    \\                      config without waking MLX or loading weights onto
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
    \\  --model <dir>       Path to MLX model directory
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
    \\                      default there, except for DeepSeek-V4.1, Hy4-Flash and
    \\                      Step-5: their weights come out of the expert cache)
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
    \\                        MLX allocates); use this if a load you know fits
    \\                        is being refused. A genuine over-commit can
    \\                        hard-crash the server.
    \\  --no-mtp-lookup     Turn off the prompt-lookup drafts inside MTP
    \\                        rounds and GLM DFlash2 (default: ON).
    \\  --no-mtp            Disable the native MTP head. Qwen and MiMo load it
    \\                        and run it by default; GLM's stays off. On
    \\                        DeepSeek-V4.1 it turns DSpark off, on Hy4-Flash
    \\                        DFly2, and on Step-5 MTP-3.
    \\  --mtp               Force the MTP head ON. Qwen and MiMo run it by
    \\                        default, GLM does not; an SSD-streamed pack
    \\                        that cannot stream its head refuses --mtp.
    \\  --drafter <dir>     Use the DFlash2 assistant stored in <dir>. GLM
    \\                        finds the pack's own dflash2/ folder or the
    \\                        released assistant folder beside the weights
    \\                        by itself; Qwen3.8-Flash-Next decodes with MTP
    \\                        unless this flag names the assistant.
    \\  --drafter-min-depth <n> Fewest verifier rows (t1 plus drafts) a DFlash2
    \\                        round carries, 2..16 (default 2). On
    \\                        Qwen3.8-Flash-Next the round picks its rows
    \\                        within --drafter-min-depth..--drafter-max-depth
    \\                        from the drafter's confidence; equal values
    \\                        pin one count. GLM only checks it.
    \\  --drafter-max-depth <n> Most verifier rows a DFlash2 round carries
    \\                        (default: 8; at most 8 on GLM, and on
    \\                        Qwen3.8-Flash-Next the assistant's block, at
    \\                        most 9).
    \\  --no-drafter        Never load the DFlash2 assistant (saves its memory).
    \\  --mtp-min-depth <n> Fewest tokens an MTP round drafts, 1..8
    \\                        (default 1). Every depth the planner picks
    \\                        stays inside --mtp-min-depth..--mtp-max-depth;
    \\                        equal values pin one depth. DeepSeek-V4.1:
    \\                        DSpark verifies depth + 1 rows (its block
    \\                        is 5 drafts); Step-5 MTP-3 caps at 3 drafts
    \\                        (4 verify rows); a min above 1 never takes a
    \\                        plain step.
    \\  --mtp-max-depth <n> Most tokens an MTP round drafts, 1..8 (default:
    \\                        adaptive — the EV controller plans depth
    \\                        per round up to 8 on eligible M5 NAX targets,
    \\                        otherwise 6, lower on silicon with a measured
    \\                        verify-width cliff; SUSHI_MTP_ADAPTIVE=0
    \\                        reverts to the fixed windowed controller,
    \\                        cap 3). A --mtp-min-depth above that default
    \\                        lifts it. Each machine finds its own range.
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
    \\  --kv-quant <mode>   KV-cache quantization scheme:
    \\                        8, 6 or 4 — affine group quant; default 8 on
    \\                          every model but DeepSeek-V4.1, which has no
    \\                          KV cache and refuses the flag (GLM refuses
    \\                          4). 16 (or `off` / 0)
    \\                          keeps dense bf16 KV. It outranks a
    \\                          model's model-settings.json `kv_quant`.
    \\                          Per-request override via the `kv_quant`
    \\                          body field.
    \\  --prefill-chunk-max <n>
    \\                      The widest prefill chunk any forward of this model runs:
    \\                        512, 1024, 2048, 4096, 8192 or 16384 rows (default: the
    \\                        width the model's own prefill starts at; Hy4-Flash
    \\                        and Step-5 fix 4096 at load). Any other value is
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
    \\                      LOSSY, streamed packs only (default: 0 = off,
    \\                        exact routing). A routed expert missing from the
    \\                        cache is replaced by the best cached expert the
    \\                        router did not pick, when that expert's probability
    \\                        is at least (1 - n) x the missed one's. 0..0.6;
    \\                        0.3 is a mild setting. A sigmoid router (MiMo)
    \\                        compares sigmoid probabilities.
    \\  --expert-cache-bias <level|n>
    \\                      LOSSY, DeepSeek-V4.1, Qwen (3.8 and 35B-A3B),
    \\                        Mistral 5, Hy4-Flash and Step-5 streamed packs only
    \\                        (default: off = exact routing).
    \\                        Accepts a calibrated preset (off, low, medium, high,
    \\                        max) or a raw flat router penalty (0..2); legacy
    \\                        `auto` aliases to `medium`. At decode widths the
    \\                        router scores an uncached expert lower so a cached
    \\                        near-tie wins; routing weights stay unbiased. Ignored
    \\                        when --expert-pick-tolerance is set.
    \\                        On DeepSeek-V4.1 STQ, Qwen 4 and Mistral 5, every
    \\                        active preset (low/medium/high/max) auto-calibrates
    \\                        per layer from top1/top2 router score gaps (512
    \\                        samples/layer, 1-in-8 staggered stride), caches
    \\                        normalized ratios (v3, mean 1.0) under
    \\                        ~/.sushi/cache/bias-auto/, and clamps to [0.25x, 3x]
    \\                        of the preset mean (DSv4.1: 0.35/0.70/1.10/1.50);
    \\                        switching presets reuses cached ratios immediately.
    \\  --record-expert-usage <name|path>
    \\                      DeepSeek-V4.1 STQ packs: count the experts the
    \\                        router picks during this prompting session, per
    \\                        layer, and write two recordings. A bare <name>
    \\                        records under ~/.sushi/expert-usage/<name>, so
    \\                        --expert-usage-ranking <name> finds it again —
    \\                        name one per domain (coding, reasoning). A path
    \\                        (with a '/') records beside it: <path>.usage.json
    \\                        — the ranking, in the pack's expert_usage.json
    \\                        shape, usable as a drop list or a warm ranking —
    \\                        and <path>.detail.json — per layer the pick
    \\                        counts, summed router weights, most-used-first
    \\                        rank and coverage curve, the data to name the
    \\                        all-round experts for a given budget. A recording
    \\                        is never consumed: reloads and later sessions
    \\                        accumulate onto it, and the files are rewritten
    \\                        every 1M picks and at unload. One recording
    \\                        belongs to one model: another model's recording
    \\                        is never overwritten, the load runs without
    \\                        recording.
    \\  --expert-usage-ranking <name|path>
    \\                      DeepSeek-V4.1 and Qwen 4 STQ streamed loads: rank the
    \\                        warm resident experts from
    \\                        this recording — a name given to
    \\                        --record-expert-usage, or a path to its
    \\                        .usage.json or .detail.json (or any
    \\                        expert_usage.json) — instead of the pack's
    \\                        calibration-tuned list. Each layer starts its
    \\                        cache holding the top n experts of the recorded
    \\                        ranking, n what --memory-budget-gb keeps warm per
    \\                        layer, so a session's own traffic — a coding
    \\                        session touches fewer experts than a calibration
    \\                        corpus — lets a big model run on a smaller
    \\                        budget. The recording stays whole: any number of
    \\                        loads can rank from it.
    \\  --expert-usage-allround <pct>
    \\                      Streamed loads, together with --expert-usage-ranking
    \\                        <name|path>: form each pool's warm team all-round
    \\                        instead of taking its top experts by pick count
    \\                        alone. The weakness floor comes first — the fewest
    \\                        most-used experts holding <pct> (1..99) of the
    \\                        pool's recorded picks — and the pool's remaining
    \\                        slots go to the experts carrying the most recorded
    \\                        router weight, best-of specialists a plain count
    \\                        ranking leaves out, so the team both keeps the
    \\                        session's traffic in cache in most cases and
    \\                        covers its heavy routes. Needs the recording's
    \\                        router weight sums (every --record-expert-usage
    \\                        recording has them; a calibration list does not,
    \\                        and the load warns and keeps the plain ranking).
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
    \\                        DeepSeek auto uses 1M rows and disk scales (~0.57 GB).
    \\                        Hy4 auto uses 1M rows (~0.84 GB), off below 48 GiB.
    \\  --ssd-prefetch <n>  Streamed-expert prefetch read cap (default: 0, off).
    \\                        The share, in percent (0..100), of this Mac's SSD
    \\                        read rate (measured at load) that the expert
    \\                        reads of a streamed load may use, the reads a
    \\                        route waits for and the prefetch's together.
    \\                        0 = no prefetch; 65 is the tuned cap on a fast
    \\                        SSD; lower it to leave the SSD to other programs.
    \\  --model-dir <dir>   Directory of MLX models to discover at startup.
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
    \\                        models. Default 'auto' = 80% of MLX wired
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
    \\                        and download routes from non-loopback peers
    \\                        while keeping inference keyless (unless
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
    \\  --no-update-check   Never ask GitHub for a newer release (a server
    \\                        otherwise checks at most once a day)
    \\  --version           Print version and exit
    \\  --help, -h          Show this help
    \\
;

fn flagsOf(comptime tag: registry.Tag) type {
    return registry.Mod(tag).flags;
}

fn insertBefore(comptime body: []const u8, comptime anchor: []const u8, comptime chunk: []const u8) []const u8 {
    const at = std.mem.indexOf(u8, body, "\n" ++ anchor) orelse @compileError("--help has no line starting \"" ++ anchor ++ "\"");
    return body[0 .. at + 1] ++ chunk ++ body[at + 1 ..];
}

/// The archs declaring `think_help` in `think_rank` order.
fn thinkOrder() []const registry.Tag {
    comptime {
        const tags = std.meta.tags(registry.Tag);
        var order: [tags.len]registry.Tag = undefined;
        var n: usize = 0;
        for (tags) |t| if (@hasDecl(flagsOf(t), "think_help")) {
            order[n] = t;
            n += 1;
        };
        for (0..n) |i| {
            var j = i;
            while (j > 0 and flagsOf(order[j]).think_rank < flagsOf(order[j - 1]).think_rank) : (j -= 1) {
                const a = order[j];
                order[j] = order[j - 1];
                order[j - 1] = a;
            }
        }
        const final = order[0..n].*;
        return &final;
    }
}

/// The archs' `--think` help paragraphs in `think_rank` order.
fn thinkHelpText() []const u8 {
    comptime {
        var out: []const u8 = "";
        for (thinkOrder()) |t| out = out ++ flagsOf(t).think_help;
        return out;
    }
}

/// Derives one arch's `--think` refusal phrase directly from `Chat(t).effort` for table-backed
/// archs, and validates `flagsOf(t).think_refusal` against `Chat(t).effort` for fixed-arm archs.
fn thinkRefusalFor(comptime t: registry.Tag) []const u8 {
    comptime {
        const offer = registry.Chat(t).effort;
        return switch (offer) {
            .table => |table| blk: {
                var out: []const u8 = table.label ++ " ";
                if (table.off_offerable) out = out ++ "off|";
                for (table.words, 0..) |w, i| {
                    if (i > 0) out = out ++ "|";
                    out = out ++ @tagName(w);
                }
                break :blk out;
            },
            .fixed => |arms| blk: {
                if (arms.len == 0 or arms[0].effort != .off) {
                    @compileError(@tagName(t) ++ ": fixed effort offer must begin with .off");
                }
                const words = flagsOf(t).think_refusal;
                if (std.mem.indexOf(u8, words, "off") == null) {
                    @compileError(@tagName(t) ++ ": fixed effort think_refusal must name 'off'");
                }
                break :blk words;
            },
        };
    }
}

fn thinkRefusalParts(comptime sep: []const u8) []const u8 {
    comptime {
        var out: []const u8 = "";
        for (thinkOrder(), 0..) |t, i| {
            out = out ++ (if (i == 0) "" else sep) ++ thinkRefusalFor(t);
        }
        return out;
    }
}

fn indentLines(comptime paragraph: []const u8) []const u8 {
    comptime {
        var out: []const u8 = "";
        for (paragraph) |c| out = out ++ (if (c == '\n') "\n" ++ think_indent else &[_]u8{c});
        return out;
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

/// What `sushi pull --help` and `sushi list --help` print; the rest of the text is `text`.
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
    \\  --ds41-mlx-engine         Price DeepSeek-V4.1 on MLX instead of Sushi Cooler
    \\  --qwen-mlx-engine         Price Qwen3.8 on MLX instead of Sushi Cooler
    \\
;

pub const memory_bill_usage =
    \\usage: sushi memory-bill <pack> [options]
    \\  Offline dry-load memory breakdown (reads config.json, shard headers, and any
    \\  cached .plan.bin envelope without waking MLX or loading weights onto GPU).
    \\  Exits 0 when the load fits, 1 on refusal (still printing the full breakdown).
    \\
    \\Options:
    \\
++ settings_schema.comptimeMemoryBillOptionsHelp(memory_bill_arch_options, "--drop-expert") ++
    \\  -h, --help                Show this help text
    \\
;

/// `--think`'s accepted words, derived at comptime from each arch's `Chat(t).effort`.
pub const think_values = thinkRefusalParts(", ");

/// The commands the launcher takes: its own, the archs', and the rest.
pub const known_commands = "run, pull, list, launch, mcp, kld, bench, repack, memory-bill, " ++ archCommands() ++ "update, or serve";

fn archCommands() []const u8 {
    comptime {
        var out: []const u8 = "";
        for (flags.commands) |c| out = out ++ c.name ++ ", ";
        return out;
    }
}

pub const text = blk: {
    @setEvalBranchQuota(20_000_000);
    var body: []const u8 = shared;
    for (packs.gate_order) |t| {
        if (@hasDecl(flagsOf(t), "help")) for (flagsOf(t).help) |chunk| {
            body = insertBefore(body, chunk.before, chunk.text);
        };
    }
    const pull_at = std.mem.indexOf(u8, body, pull_placeholder) orelse @compileError("--help has no " ++ pull_placeholder);
    body = body[0..pull_at] ++ pull_help ++ body[pull_at + pull_placeholder.len ..];
    const at = std.mem.indexOf(u8, body, think_marker) orelse @compileError("--help has no " ++ think_marker);
    break :blk body[0..at] ++ "--think <value>: " ++ indentLines(thinkHelpText()) ++ body[at + think_marker.len ..];
};

fn helpDocuments(comptime haystack: []const u8, comptime flag: []const u8) bool {
    var from: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, from, flag)) |at| : (from = at + 1) {
        const end = at + flag.len;
        const before_ok = at == 0 or haystack[at - 1] == ' ' or haystack[at - 1] == '\n';
        const after_ok = end == haystack.len or haystack[end] == ' ' or haystack[end] == ',' or haystack[end] == '\n';
        if (before_ok and after_ok) return true;
    }
    return false;
}

comptime {
    @setEvalBranchQuota(50_000_000);
    if (std.mem.indexOf(u8, text, "{{") != null) {
        @compileError("--help text contains an unexpanded '{{' format escape");
    }
    for (std.meta.tags(flag_value.LaunchFlag)) |tag| {
        const spec = flag_value.launchFlagSpec(tag);
        if (!spec.in_help) continue;
        if (!helpDocuments(text, spec.name)) {
            @compileError("LaunchFlag '" ++ spec.name ++ "' is marked in_help but missing from --help");
        }
        if (spec.short_alias) |alias| {
            if (!helpDocuments(text, alias)) {
                @compileError("LaunchFlag alias '" ++ alias ++ "' is marked in_help but missing from --help");
            }
        }
    }
    for (flags.options) |opt| {
        if (!helpDocuments(text, opt.name)) {
            @compileError("arch_flags option '" ++ opt.name ++ "' is missing from --help");
        }
    }
    for (settings_schema.model_keys) |k| {
        if (k.cli_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema model key flag missing from --help: " ++ f);
        if (k.cli_neg_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema model neg flag missing from --help: " ++ f);
    }
    for (settings_schema.server_keys) |k| {
        if (k.cli_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema server key flag missing from --help: " ++ f);
        if (k.cli_neg_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema server neg flag missing from --help: " ++ f);
    }
    for (settings_schema.board_keys) |k| {
        if (k.cli_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema board key flag missing from --help: " ++ f);
        if (k.cli_neg_flag) |f| if (!helpDocuments(text, f)) @compileError("settings_schema board neg flag missing from --help: " ++ f);
    }
    // Force comptime derivation & fixed-arm validation of `--think` refusal words.
    if (thinkOrder().len > 0 and think_values.len == 0) @compileError("think_values is empty");
}

test "--help is byte for byte what it has always printed, every arch built" {
    if (std.meta.tags(registry.Tag).len != 6) return error.SkipZigTest;
    try std.testing.expectEqualStrings(@embedFile("fixtures/help.txt"), text);
}

test "the arch gate order and the packs' product names make the refusal lists" {
    if (std.meta.tags(registry.Tag).len != 6) return error.SkipZigTest;
    try std.testing.expectEqualStrings(
        "qwen4_exp (Qwen3.8-Flash-Next), mimo_v2 (MiMo-V2.6-Flash), glm5_next (GLM-5.3-Flash), deepseek_v41 (DeepSeek-V4.1-Flash), hy_v4_flash (Hy4-Flash), and step5_vl (Step-5)",
        packs.served_list,
    );
    try std.testing.expectEqualStrings("qwen4_exp, mimo_v2, glm5_next, deepseek_v41, hy_v4_flash or step5_vl", packs.served_types_or);
    try std.testing.expectEqualStrings("GLM low|high|max, Hy4 off|high|max, Step-5 low|medium|high|xhigh|max, Qwen off|low|medium|xhigh, MiMo off or any level (on)", think_values);
    try std.testing.expectEqualStrings("qwen3.8-flash-next[:tag], qwen4-35b-a3b[:tag], glm-5.3-flash[:tag], deepseek-v4.1-flash[:tag], hy4-flash[:tag]", packs.pull_short_names);
    try std.testing.expectEqualStrings("run, pull, list, launch, mcp, kld, bench, repack, memory-bill, update, or serve", known_commands);
}
