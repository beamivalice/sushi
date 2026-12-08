#!/bin/bash
# sushi-test: tier=live boot=api
# Integration test: `sushi launch <agent>` (issue #188) — configures and
# launches a third-party coding agent against the local server, ollama-style.
#
# Pins:
#   [1] unknown agent → error naming the choices
#   [2] no server → instructions to start one, exit 1
#   [3] launch omp --print against a live server: script exports the pi-spelled
#       agent dir var, targets the served model, and the written models.yml
#       carries the server's ADVERTISED context (never a hardcoded one)
#   [4] launch codex --print: config.toml targets our /v1/responses
#       (wire_api = "responses") with the advertised context
#   [5] launch claude --print: env-only script, no config file, ADVERTISED
#       context declared verbatim (CLAUDE_CODE_MAX_CONTEXT_TOKENS — without it
#       Claude Code assumes 200k and auto-compacts there) + the derived output
#       budget
#   [6] extra args after -- ride the agent invocation line
#
# The configs land in dedicated ~/.sushi/<agent>/ dirs (never a user's
# real agent config) — asserted per agent.

set -u

. "$(dirname "$0")/lib/boot.sh"; sushi_attach
BASE=$SUSHI_URL
PASS=0
FAIL=0
TOTAL=0

run_test() {
    TOTAL=$((TOTAL+1))
    if [ "$2" = PASS ]; then PASS=$((PASS+1)); echo "  PASS: $1"
    else FAIL=$((FAIL+1)); echo "  FAIL: $1 — $3"; fi
}

# ── [1] unknown agent ──
OUT=$(sushi_cli launch not-an-agent 2>&1)
if [ $? -ne 0 ] && echo "$OUT" | grep -q "claude" && echo "$OUT" | grep -q "grok" && ! echo "$OUT" | grep -q "aider"; then
    run_test "unknown agent errors naming the choices" PASS
else
    run_test "unknown agent errors naming the choices" FAIL "$OUT"
fi

# ── [2] no server ──
OUT=$(sushi_cli launch omp --url http://127.0.0.1:59999 2>&1)
if [ $? -ne 0 ] && echo "$OUT" | grep -qi "sushi serve"; then
    run_test "dead server instructs how to start one" PASS
else
    run_test "dead server instructs how to start one" FAIL "$OUT"
fi

MODEL_ID=$(curl -s "$BASE/v1/models" | python3 -c '
import sys, json
print(json.loads(sys.stdin.read())["data"][0]["id"])
')
ADV_CTX=$(curl -s "$BASE/v1/models" | python3 -c '
import sys, json
r = json.loads(sys.stdin.read())
print((r["data"][0].get("meta") or {}).get("context_length") or 0)
')

# ── [3] omp --print ──
OUT=$(sushi_cli launch omp --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'export PI_CODING_AGENT_DIR="$HOME/.sushi/omp"' || OK=0
echo "$OUT" | grep -q "omp --model 'sushi/$MODEL_ID'" || OK=0
grep -q "contextWindow: $ADV_CTX" ~/.sushi/omp/models.yml || OK=0
grep -q "baseUrl: \"$BASE/v1\"" ~/.sushi/omp/models.yml || OK=0
grep -q "requiresEffort: false" ~/.sushi/omp/models.yml || OK=0
if [ "$OK" = 1 ]; then
    run_test "omp script + models.yml carry the advertised context" PASS
else
    run_test "omp script + models.yml carry the advertised context" FAIL "$OUT"
fi

# ── [4] codex --print ──
OUT=$(sushi_cli launch codex --print --url "$BASE" 2>&1)
OK=1
echo "$OUT" | grep -q 'export CODEX_HOME="$HOME/.sushi/codex"' || OK=0
# desktop-app fallback: the ChatGPT/Codex app bundles the CLI off PATH
echo "$OUT" | grep -q '/Applications/ChatGPT.app' || OK=0
echo "$OUT" | grep -q 'Contents/Resources/codex' || OK=0
grep -q 'wire_api = "responses"' ~/.sushi/codex/config.toml || OK=0
grep -q "model_context_window = $ADV_CTX" ~/.sushi/codex/config.toml || OK=0
grep -q "base_url = \"$BASE/v1\"" ~/.sushi/codex/config.toml || OK=0
grep -q "^model_instructions_file = \"$HOME/.sushi/codex/model-instructions.md\"" ~/.sushi/codex/config.toml || OK=0
grep -q 'exec_command' ~/.sushi/codex/model-instructions.md || OK=0
if [ "$OK" = 1 ]; then
    run_test "codex config targets /v1/responses with the advertised context" PASS
else
    run_test "codex config targets /v1/responses with the advertised context" FAIL "$OUT"
fi

# ── [5] claude --print ──
OUT=$(sushi_cli launch claude --print --url "$BASE" 2>&1)
EXPECT_OUT=$(python3 -c "print(min(65536, max(1024, $ADV_CTX // 2)))")
OK=1
echo "$OUT" | grep -q "export ANTHROPIC_BASE_URL='$BASE'" || OK=0
echo "$OUT" | grep -q "export CLAUDE_CODE_MAX_OUTPUT_TOKENS=$EXPECT_OUT" || OK=0
# Without this, Claude Code assumes 200k for an off-catalog model and
# auto-compacts there — a 786k server driven as a 200k one.
echo "$OUT" | grep -q "export CLAUDE_CODE_MAX_CONTEXT_TOKENS=$ADV_CTX" || OK=0
echo "$OUT" | grep -q "claude --model '$MODEL_ID'" || OK=0
if [ "$OK" = 1 ]; then
    run_test "claude script is env-only with the advertised context + derived output budget" PASS
else
    run_test "claude script is env-only with the advertised context + derived output budget" FAIL "$OUT"
fi

# ── [6] passthrough args ──
OUT=$(sushi_cli launch codex --print --url "$BASE" -- resume 2>&1)
if echo "$OUT" | grep -q "\"\$CODEX_BIN\" 'resume'"; then
    run_test "extra args after -- ride the agent invocation" PASS
else
    run_test "extra args after -- ride the agent invocation" FAIL "$OUT"
fi

# ── [7] pi --print: every thinking level reaches the server as a word it accepts ──
OUT=$(sushi_cli launch pi --print --url "$BASE" 2>&1)
WORDS=$(python3 - "$BASE" ~/.sushi/pi/models.json <<'PY'
import json, sys, urllib.request
rows = {r["id"]: r for r in json.load(urllib.request.urlopen(sys.argv[1] + "/v1/models"))["data"]}
p = json.load(open(sys.argv[2]))["providers"]["sushi"]
bad = []
if "thinkingFormat" in p["compat"]: bad.append("thinkingFormat present")
words = set()
for m in p["models"]:
    accepted = rows.get(m["id"], {}).get("reasoning_efforts")
    for lvl, w in m["thinkingLevelMap"].items():
        # A null word is a level the model does not offer (GLM has no off).
        if w and accepted is not None and w not in accepted: bad.append(f"{m['id']}:{lvl}->{w}")
        if w: words.add(w)
print("BAD " + " ".join(bad) if bad else " ".join(sorted(words)))
PY
)
OK=1
echo "$OUT" | grep -q 'export PI_CODING_AGENT_DIR="$HOME/.sushi/pi"' || OK=0
case "$WORDS" in BAD*|"") OK=0 ;; esac
for w in $WORDS; do
    [ "$OK" = 1 ] || break
    CODE=$(curl -s -o /dev/null -w '%{http_code}' "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"sushi\",\"max_tokens\":1,\"reasoning_effort\":\"$w\",\"messages\":[{\"role\":\"user\",\"content\":\"$SUSHI_NONCE hi\"}]}")
    [ "$CODE" = 200 ] || { OK=0; WORDS="$WORDS ($w -> $CODE)"; }
done
if [ "$OK" = 1 ]; then
    run_test "pi models.json maps every thinking level to an accepted effort word" PASS
else
    run_test "pi models.json maps every thinking level to an accepted effort word" FAIL "$WORDS"
fi

echo ""
echo "=== Result: $PASS/$TOTAL passed ==="
[ "$FAIL" -eq 0 ]
