#!/bin/bash
# sushi-test: tier=live boot=exact
# test_batched_features.sh — heterogeneous requests in ONE batched decode group.
# Every per-request feature is tested alone somewhere; none of them is tested
# beside the others in the same tick. Six requests with different contracts
# fire at once on a batching arch and each must keep ITS OWN: the tool call
# carries its own planted code, the schema request parses, the thinking
# request splits, the penalised request answers on the serial path, the stop request cuts, and the
# short/long caps finish by their own max_tokens. The log must show the group
# actually formed (`[batched] ... engaged (slots=N)`, N >= 2) or the run
# proves nothing.
set -uo pipefail
. "$(dirname "$0")/lib/boot.sh"
sushi_attach
sushi_require batching

BASE="$SUSHI_URL"
WORK=$(mktemp -d)
# warm the load so the group forms on the first tick of the burst
curl -s -m 300 "$BASE/v1/chat/completions" -d '{"model":"sushi","messages":[{"role":"user","content":"hi"}],"max_tokens":3}' >/dev/null

PASS=0; FAIL=0
ok()  { PASS=$((PASS+1)); echo "  PASS $1"; }
bad() { FAIL=$((FAIL+1)); echo "  FAIL $1 — ${2:-}"; }
J() { python3 -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
post() { curl -s -m 600 -N "$BASE$1" -H 'Content-Type: application/json' --data-binary "$2"; }

CODE="ZQ7K$RANDOM"
N="$SUSHI_NONCE"
TOOLS='[{"type":"function","function":{"name":"save_note","parameters":{"type":"object","properties":{"text":{"type":"string"},"tag":{"type":"string"}},"required":["text","tag"]}}}]'
SCHEMA='{"type":"json_schema","json_schema":{"name":"p","strict":true,"schema":{"type":"object","properties":{"animal":{"type":"string","enum":["cat","dog","owl"]},"legs":{"type":"integer"}},"required":["animal","legs"],"additionalProperties":false}}}'
LONG="$N Write a 250-word essay about the ocean."
# GLM's template has no thinking-off mode: low effort and a cap that leaves room for content after the thought.
case "$SUSHI_ARCH" in
    glm5_next) LP_THINK='"reasoning_effort":"low"'; LP_MAX=600 ;;
    *) LP_THINK='"enable_thinking":false'; LP_MAX=60 ;;
esac

echo "=== burst: six contracts in one group ==="
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$N Save a note with tag $CODE and text 'batched'. Use the save_note tool now.\"}],\"tools\":$TOOLS,\"stream\":true,\"max_tokens\":200,\"temperature\":0}" > "$WORK/tools.sse" & P1=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$N Describe an owl.\"}],\"response_format\":$SCHEMA,\"max_tokens\":80,\"temperature\":0}" > "$WORK/schema.json" & P2=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$N What is 12*12? Answer briefly.\"}],\"enable_thinking\":true,\"stream\":true,\"max_tokens\":400,\"temperature\":0}" > "$WORK/think.sse" & P3=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$LONG\"}],\"presence_penalty\":0.5,$LP_THINK,\"max_tokens\":$LP_MAX,\"temperature\":0}" > "$WORK/penalty.json" & P4=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$N Count from one to twenty in words, comma separated.\"}],\"stop\":[\"seven\"],\"stream\":true,\"max_tokens\":200,\"temperature\":0}" > "$WORK/stop.sse" & P5=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$LONG\"}],\"max_tokens\":5,\"temperature\":0.7}" > "$WORK/cap5.json" & P6=$!
post /v1/chat/completions "{\"model\":\"sushi\",\"messages\":[{\"role\":\"user\",\"content\":\"$LONG\"}],\"max_tokens\":300,\"temperature\":0}" > "$WORK/cap300.json" & P7=$!
wait $P1 $P2 $P3 $P4 $P5 $P6 $P7

# engagement: the group really formed
# Engagement lines are logged once per process, so an earlier script on this boot may have logged it: read the whole log.
if [ "$SUSHI_ARCH" = glm5_next ]; then
    # GLM logs no engagement line; its batched path ends a request with `path=batch`.
    SLOTS=$(grep -c "path=batch" "$SUSHI_LOG")
else
    SLOTS=$(grep -oE "\[batched\] .*engaged \(slots=[0-9]+" "$SUSHI_LOG" | grep -oE "[0-9]+$" | sort -n | tail -1)
fi
[[ -n "$SLOTS" && "$SLOTS" -ge 2 ]] && ok "batched decode engaged ($SLOTS)" || bad "batched decode engaged" "no [batched] engaged line with slots>=2"

# tools (stream): the call carries its own code, args valid JSON
ARGS=$(grep '^data: {' "$WORK/tools.sse" | sed 's/^data: //' | python3 -c '
import sys,json
name=None; args=""
for line in sys.stdin:
    try: d=json.loads(line)
    except Exception: continue
    for tc in (d["choices"][0]["delta"].get("tool_calls") or []):
        f=tc.get("function",{}); name=f.get("name") or name; args+=f.get("arguments") or ""
print(name or ""); print(args)')
TNAME=$(echo "$ARGS" | sed -n 1p); TARGS=$(echo "$ARGS" | tail -n +2)
if [[ "$TNAME" == save_note ]]; then
    ok "tools: call names the declared tool"
    echo "$TARGS" | python3 -c 'import sys,json; json.load(sys.stdin)' 2>/dev/null && ok "tools: arguments valid JSON" || bad "tools: arguments valid JSON" "${TARGS:0:120}"
    [[ "$TARGS" == *"$CODE"* ]] && ok "tools: arguments carry this request's own code" || bad "tools: own code in arguments" "${TARGS:0:120}"
else
    bad "tools: call fired" "$(head -c 300 "$WORK/tools.sse")"
fi
grep -q '"finish_reason":"tool_calls"' "$WORK/tools.sse" && ok "tools: finish_reason tool_calls" || bad "tools: finish_reason tool_calls"
grep -q '^data: \[DONE\]' "$WORK/tools.sse" && ok "tools: [DONE]" || bad "tools: [DONE]"

# schema (non-stream): parses and conforms
C=$(J 'd["choices"][0]["message"]["content"]' < "$WORK/schema.json")
echo "$C" | python3 -c 'import sys,json; d=json.load(sys.stdin); assert d["animal"] in ("cat","dog","owl") and isinstance(d["legs"],int) and set(d)=={"animal","legs"}' 2>/dev/null \
    && ok "schema: content conforms in the group" || bad "schema: content conforms" "${C:0:160}"

# thinking (stream): reasoning and content both arrive, no tag leak in either
python3 - "$WORK/think.sse" <<'EOF' && ok "thinking: reasoning_content deltas + content, no tag leak" || bad "thinking: split in the group" "$(grep -c reasoning_content "$WORK/think.sse") reasoning chunks"
import sys,json
r=c=""
for line in open(sys.argv[1]):
    if not line.startswith("data: {"): continue
    d=json.loads(line[6:]); dl=d["choices"][0]["delta"]
    r+=dl.get("reasoning_content") or ""; c+=dl.get("content") or ""
assert r, "no reasoning"
assert "<think>" not in c and "</think>" not in c and "</think>" not in r, "tag leak"
EOF

# penalised (non-stream): the serial-path slot beside the batched ones answers with content
python3 - "$WORK/penalty.json" <<'EOF' && ok "penalty: a serial-path slot in the group answers its own content" || bad "penalty: in the group" "$(head -c 200 "$WORK/penalty.json")"
import sys,json
d=json.load(open(sys.argv[1])); ch=d["choices"][0]
assert ch["message"]["content"].strip(), "no content"
assert ch["finish_reason"] in ("stop","length"), ch["finish_reason"]
EOF

# stop (stream): content excludes the stop, finish stop
SC=$(grep '^data: {' "$WORK/stop.sse" | sed 's/^data: //' | python3 -c '
import sys,json; out=""
for l in sys.stdin:
    try: out+=json.loads(l)["choices"][0]["delta"].get("content") or ""
    except Exception: pass
print(out)')
[[ "$SC" == *six* && "$SC" != *seven* ]] && ok "stop: cut before the stop sequence in the group" || bad "stop: cut" "${SC:0:120}"
grep -q '"finish_reason":"stop"' "$WORK/stop.sse" && ok "stop: finish_reason stop" || bad "stop: finish_reason stop"

# caps: each finishes by its OWN max_tokens
[[ "$(J 'd["usage"]["completion_tokens"]' < "$WORK/cap5.json")" -le 5 && "$(J 'd["choices"][0]["finish_reason"]' < "$WORK/cap5.json")" =~ ^(length|stop)$ ]] && ok "cap 5: <=5 tokens" || bad "cap 5" "$(head -c 200 "$WORK/cap5.json")"
N300=$(J 'd["usage"]["completion_tokens"]' < "$WORK/cap300.json")
[[ -n "$N300" && "$N300" -gt 100 && "$N300" -le 300 ]] && ok "cap 300: long answer ($N300 tokens)" || bad "cap 300" "$(head -c 200 "$WORK/cap300.json")"

echo "=== after: alive, no error ==="
curl -sf -m 5 "$BASE/health" >/dev/null && ok "server alive" || bad "server alive"
grep -qE "\[mlx\] error|panic|Segmentation" <<< "$(sushi_log_since)" && bad "no MLX error / crash line" || ok "no MLX error / crash line"

echo
echo "batched-features: $PASS passed, $FAIL failed  (artifacts: $WORK)"
[[ "$FAIL" -eq 0 ]] && rm -rf "$WORK"
[[ "$FAIL" -eq 0 ]]
