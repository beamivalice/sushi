#!/bin/bash
# sushi-test: tier=live boot=own pack=NemoChonk-Nano-95B-A7B-Preview boots=1
# Mistral 5's prompt over HTTP is the one mistral_common encodes: for request-shaped conversations of
# src/mistral5/fixtures/mistral5_template_cases.json (effort omitted, low and high, tools, consecutive user turns, a
# tool round with reasoning, parallel calls, results out of call order), `usage.prompt_tokens` equals the count of
# ids mistral_common gave the same messages (tests/dump_mistral5_template.py). Boots the release checkpoint under
# $SUSHI_MODELS_DIR, else MISTRAL5_TINY; SKIPs without one, or when its tekken.json is not the release vocabulary
# the counts were taken with.
set -euo pipefail
. "$(dirname "$0")/lib/boot.sh"

CASES="$SUSHI_ROOT/src/mistral5/fixtures/mistral5_template_cases.json"
RELEASE_TEKKEN_SHA256=27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c
LABELS=(
    "system and user, effort omitted"
    "effort low without system"
    "effort high without system"
    "tools with a user turn"
    "client tool without description, keys reordered, strict"
    "consecutive user turns join"
    "assistant history with reasoning and a tool round"
    "parallel tool calls with a preamble"
    "tool results out of call order"
)

MODEL_DIR="${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/NemoChonk-Nano-95B-A7B-Preview"
[ -d "$MODEL_DIR" ] || MODEL_DIR="${MISTRAL5_TINY:-}"
if [ -z "$MODEL_DIR" ] || [ ! -d "$MODEL_DIR" ]; then
    echo "SKIP $(basename "$0"): no Mistral 5 checkpoint (NemoChonk-Nano-95B-A7B-Preview under SUSHI_MODELS_DIR, or MISTRAL5_TINY)"
    exit 3
fi
if [ ! -f "$MODEL_DIR/tekken.json" ] || [ "$(shasum -a 256 < "$MODEL_DIR/tekken.json" | cut -d' ' -f1)" != "$RELEASE_TEKKEN_SHA256" ]; then
    echo "SKIP $(basename "$0"): $MODEL_DIR has no release tekken.json, the vocabulary of the expected counts"
    exit 3
fi

sushi_boot m5-prompt-tokens "$MODEL_DIR" || exit $?
MODEL_ID=$(curl --connect-timeout 2 --max-time 10 -fsS "$SUSHI_URL/v1/models" | jq -er '[.data[] | select(.loaded == true) | .id][0]')

failed=0
for label in "${LABELS[@]}"; do
    want=$(jq -er --arg label "$label" '.cases[] | select(.label == $label) | .ids | length' "$CASES")
    req=$(jq -ce --arg label "$label" --arg model "$MODEL_ID" '.cases[] | select(.label == $label)
        | {model: $model, max_tokens: 1, temperature: 0, stream: false,
           messages: [.messages[] | {role, content}
             + (if .reasoning_content then {reasoning_content} else {} end)
             + (if .tool_calls then {tool_calls: [.tool_calls[] | {id, type: "function", function: {name, arguments}}]} else {} end)
             + (if .tool_call_id then {tool_call_id} else {} end)]}
          + (if .tools then {tools} else {} end)
          + (if .effort then {reasoning_effort: .effort} else {} end)' "$CASES")
    reply=$(curl --connect-timeout 5 --max-time 600 -sS -w '\n%{http_code}' -H 'Content-Type: application/json' -d "$req" "$SUSHI_URL/v1/chat/completions")
    code=${reply##*$'\n'}
    body=${reply%$'\n'*}
    if [ "$code" != 200 ]; then
        echo "[$label] answered $code: $body" >&2
        failed=1
        continue
    fi
    got=$(jq -r '.usage.prompt_tokens' <<<"$body")
    if [ "$got" != "$want" ]; then
        echo "[$label] usage.prompt_tokens is $got, mistral_common encodes $want" >&2
        failed=1
    fi
done
exit "$failed"
