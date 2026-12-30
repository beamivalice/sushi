#!/bin/bash
# sushi-test: tier=live boot=own pack=each boots=3
# Three cold, identical prompts should compute the long prefix once, even with no persistent tier.
set -euo pipefail
. "$(dirname "$0")/lib/boot.sh"
pack=$(sushi_pack "${SUSHI_PASS_MODEL:-qwen4}") || exit $?

ask() {
    curl -fsS --connect-timeout 5 --max-time 360 -H 'Content-Type: application/json' \
        --data-binary "@$dir/prompt.json" "$SUSHI_URL/v1/chat/completions" > "$dir/$1.json"
}

rc=0
for tier in mixed ssd ram; do
    disk=4GB; mem=2GB
    if [ "$tier" = ssd ]; then mem=off; fi
    if [ "$tier" = ram ]; then disk=off; fi
    expected=SSD
    if [ "$tier" = ram ]; then expected=RAM; fi
    sushi_boot "shared-$tier" "$pack" --max-concurrent 4 --ctx-size 16384 --no-vision \
        --log-level debug --prefill-chunk-max 2048 --prefix-cache-disk "$disk" --prefix-cache-mem "$mem" || exit $?
    dir="$SUSHI_RUN_DIR/shared-$tier.home"
    model=$(curl -fsS --max-time 10 "$SUSHI_URL/v1/models" | jq -er '[.data[] | select(.loaded) | .id][0]')
    jq -nc --arg model "$model" '{model:$model,temperature:0,stream:false,max_tokens:16,
        messages:[{role:"user",content:("Recall the last word of the following notes. " + ("red blue green gray " * 2304) + "amber")}]}' > "$dir/prompt.json"
    ask 1 & first=$!
    deadline=$((SECONDS + 30))
    until grep -Fq 'prompt tokens from nothing' "$SUSHI_LOG"; do
        if [ "$SECONDS" -ge "$deadline" ] || ! kill -0 "$first" 2>/dev/null; then
            printf '%s: producer did not enter cold prefill\n' "$tier" >&2
            exit 1
        fi
        sleep 0.02
    done
    ask 2 & second=$!
    ask 3 & third=$!
    for pid in "$first" "$second" "$third"; do wait "$pid"; done
    if ! awk -v tier="$expected" '
        /prompt tokens from nothing/ && !producer { producer = $NF }
        /prompt tokens from/ && (index($0, "from " tier ",") || (tier == "SSD" && /from a held restore point \(RAM\),/)) { hits++ }
        /producer resuming after shared prefill/ && $NF == producer { before = hits }
        END { exit !(before == 2) }
    ' "$SUSHI_LOG" || ! jq -es 'map(.usage | [.prompt_tokens, .prompt_tokens_details.cached_tokens]) | sort |
        length == 3 and (map(.[0]) | unique | length) == 1 and .[0][0] > 4096 and .[0][1] == 0 and
        all(.[1:][]; .[1] >= .[0] - 64 and .[1] < .[0])' "$dir"/{1,2,3}.json >/dev/null; then
        printf '%s: expected one cold prefill and two prompt-end restores\n' "$tier" >&2
        jq -c '.usage' "$dir"/{1,2,3}.json >&2
        rc=1
    fi
    sushi_stop "$rc"
done
exit "$rc"
