#!/bin/bash
# sushi-test: tier=live boot=own pack=each boots=3
# Three cold, identical prompts should compute the long prefix once (non-streaming and SSE stream:true),
# even with no persistent tier.
set -euo pipefail
. "$(dirname "$0")/lib/boot.sh"
pack=$(sushi_pack "${SUSHI_PASS_MODEL:-qwen4}") || exit $?
extra_flags=()
if [ -n "${SUSHI_EXTRA_BOOT_FLAGS:-}" ]; then
    read -r -a extra_flags <<< "$SUSHI_EXTRA_BOOT_FLAGS"
fi

ask_json() {
    curl -fsS --connect-timeout 5 --max-time 360 -H 'Content-Type: application/json' \
        --data-binary "@$dir/prompt.json" "$SUSHI_URL/v1/chat/completions" > "$dir/$1.json"
}

ask_stream() {
    curl -fsS -N --connect-timeout 5 --max-time 360 -H 'Content-Type: application/json' \
        --data-binary "@$dir/prompt-stream.json" "$SUSHI_URL/v1/chat/completions" > "$dir/$1.sse"
}

check_log_window() {
    local tier="$1" mode="$2" expected="$3" start_off="$4"
    _sushi_tail_from "$SUSHI_LOG" "$start_off" > "$dir/window.log"
    awk -v tier="$expected" '
        /prompt tokens from nothing/ && !producer { producer = $NF }
        /prompt tokens from/ && (index($0, "from " tier ",") || (tier == "SSD" && /from a held restore point \(RAM\),/)) { hits++ }
        /producer resuming after shared prefill/ && $NF == producer { before = hits }
        END { exit !(before == 2) }
    ' "$dir/window.log" || {
        printf '%s (%s): expected one cold prefill and two prompt-end restores in log window\n' "$tier" "$mode" >&2
        grep -E 'prompt tokens from|producer resuming' "$dir/window.log" >&2 || true
        return 1
    }
}

check_json() {
    python3 -I - "$dir"/{1,2,3}.json <<'PY'
import difflib, json, sys
rows = []
texts = []
for path in sys.argv[1:]:
    with open(path, "r", encoding="utf-8") as fh:
        obj = json.load(fh)
    usage = obj.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    rows.append((usage["prompt_tokens"], cached))
    msg = ((obj.get("choices") or [{}])[0]).get("message") or {}
    texts.append((msg.get("reasoning_content") or "") + (msg.get("content") or ""))
rows.sort()
ok = (
    len(rows) == 3
    and len({r[0] for r in rows}) == 1
    and rows[0][0] > 4096
    and rows[0][1] == 0
    and all(r[1] >= r[0] - 64 and r[1] < r[0] for r in rows[1:])
    and all(len(t) > 0 for t in texts)
    and all(difflib.SequenceMatcher(None, texts[0], t).ratio() >= 0.85 for t in texts[1:])
)
if not ok:
    print(f"JSON check failed: usage={rows} texts={texts!r}", file=sys.stderr)
    sys.exit(1)
PY
}

check_sse() {
    python3 -I - "$dir"/s{1,2,3}.sse <<'PY'
import difflib, json, sys
rows = []
texts = []
for path in sys.argv[1:]:
    text = []
    usage = None
    saw_done = False
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("reasoning_content"):
                    text.append(delta["reasoning_content"])
                if delta.get("content"):
                    text.append(delta["content"])
    if not saw_done or usage is None:
        print(f"SSE incomplete for {path}: saw_done={saw_done} usage={usage}", file=sys.stderr)
        sys.exit(1)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    rows.append((usage["prompt_tokens"], cached))
    texts.append("".join(text))
rows.sort()
ok = (
    len(rows) == 3
    and len({r[0] for r in rows}) == 1
    and rows[0][0] > 4096
    and rows[0][1] == 0
    and all(r[1] >= r[0] - 64 and r[1] < r[0] for r in rows[1:])
    and all(len(t) > 0 for t in texts)
    and all(difflib.SequenceMatcher(None, texts[0], t).ratio() >= 0.85 for t in texts[1:])
)
if not ok:
    print(f"SSE check failed: usage={rows} texts={texts!r}", file=sys.stderr)
    sys.exit(1)
PY
}

rc=0
for tier in mixed ssd ram; do
    disk=4GB; mem=2GB
    if [ "$tier" = ssd ]; then mem=off; fi
    if [ "$tier" = ram ]; then disk=off; fi
    expected=SSD
    if [ "$tier" = ram ]; then expected=RAM; fi
    sushi_boot "shared-$tier" "$pack" --max-concurrent 4 --ctx-size 16384 --no-vision \
        --log-level debug --prefill-chunk-max 2048 --prefix-cache-disk "$disk" --prefix-cache-mem "$mem" \
        ${extra_flags[@]+"${extra_flags[@]}"} || exit $?
    dir="$SUSHI_RUN_DIR/shared-$tier.home"
    model=$(curl -fsS --max-time 10 "$SUSHI_URL/v1/models" | jq -er '[.data[] | select(.loaded) | .id][0]')

    # Non-streaming wave (distinct cold word: amber)
    off=$(_sushi_size "$SUSHI_LOG")
    jq -nc --arg model "$model" '{model:$model,temperature:0,stream:false,max_tokens:16,
        messages:[{role:"user",content:("Recall the last word of the following notes. " + ("red blue green gray " * 2304) + "amber")}]}' > "$dir/prompt.json"
    ask_json 1 & first=$!
    deadline=$((SECONDS + 90))
    until _sushi_tail_from "$SUSHI_LOG" "$off" > "$dir/poll.log" && grep -Fq 'prompt tokens from nothing' "$dir/poll.log"; do
        if [ "$SECONDS" -ge "$deadline" ] || ! kill -0 "$first" 2>/dev/null; then
            printf '%s (non-stream): producer did not enter cold prefill\n' "$tier" >&2
            exit 1
        fi
        sleep 0.02
    done
    ask_json 2 & second=$!
    ask_json 3 & third=$!
    for pid in "$first" "$second" "$third"; do wait "$pid"; done
    if ! check_log_window "$tier" non-stream "$expected" "$off" || ! check_json; then
        printf '%s (non-stream): expected one cold prefill, two prompt-end restores, and matching non-empty text\n' "$tier" >&2
        rc=1
    fi

    # SSE streaming wave (distinct cold word: cobalt)
    off=$(_sushi_size "$SUSHI_LOG")
    jq -nc --arg model "$model" '{model:$model,temperature:0,stream:true,stream_options:{include_usage:true},max_tokens:16,
        messages:[{role:"user",content:("Recall the last word of the following notes. " + ("violet orange teal sand " * 2304) + "cobalt")}]}' > "$dir/prompt-stream.json"
    ask_stream s1 & first=$!
    deadline=$((SECONDS + 90))
    until _sushi_tail_from "$SUSHI_LOG" "$off" > "$dir/poll.log" && grep -Fq 'prompt tokens from nothing' "$dir/poll.log"; do
        if [ "$SECONDS" -ge "$deadline" ] || ! kill -0 "$first" 2>/dev/null; then
            printf '%s (stream): producer did not enter cold prefill\n' "$tier" >&2
            exit 1
        fi
        sleep 0.02
    done
    ask_stream s2 & second=$!
    ask_stream s3 & third=$!
    for pid in "$first" "$second" "$third"; do wait "$pid"; done
    if ! check_log_window "$tier" stream "$expected" "$off" || ! check_sse; then
        printf '%s (stream): expected one cold prefill, two prompt-end restores, and identical SSE text\n' "$tier" >&2
        rc=1
    fi

    sushi_stop "$rc"
done
exit "$rc"
