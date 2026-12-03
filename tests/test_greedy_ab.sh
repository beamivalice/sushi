#!/bin/bash
# sushi-test: tier=hermetic
# Regression guard for tests/greedy_ab.sh (M-75): failing arms or empty outputs must fail loudly
# instead of silently diffing two 0-byte failures as "IDENTICAL (0 bytes)".
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
PASS=0
FAIL=0
ok() {
  if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL $1 — expected [$3], got [$2]"; fi
}
has() {
  if printf '%s' "$2" | grep -qF -- "$3"; then PASS=$((PASS + 1)); echo "  PASS $1"
  else FAIL=$((FAIL + 1)); echo "  FAIL $1 — [$3] missing from: $(printf '%s' "$2" | tail -5)"; fi
}
lacks() {
  if printf '%s' "$2" | grep -qF -- "$3"; then FAIL=$((FAIL + 1)); echo "  FAIL $1 — unexpected [$3] in: $(printf '%s' "$2" | tail -5)"
  else PASS=$((PASS + 1)); echo "  PASS $1"; fi
}

PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
HOME_DIR="$TMP/home"
mkdir -p "$HOME_DIR" "$TMP/model"
OUT_OFF="$TMP/off.txt"
OUT_ON="$TMP/on.txt"

# Stub 1: binary that exits immediately (both arms fail before server boots)
cat > "$TMP/bin-crash" << 'EOF'
#!/bin/bash
echo "boom" >&2
exit 1
EOF

# Stub 2: mock HTTP server driven by STUB_MODE=500|badjson|identical|diverge
cat > "$TMP/bin-server" << 'EOF'
#!/usr/bin/env python3
import http.server, json, os, sys

port = int(sys.argv[sys.argv.index("--port") + 1])
mode = os.environ.get("STUB_MODE", "identical")
switch_val = os.environ.get("TEST_KILL_SWITCH", "")

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        length = int(self.headers.get("content-length", "0"))
        _ = self.rfile.read(length)
        if mode == "500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"internal error")
            return
        if mode == "badjson":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"not-json")
            return
        content = "arm-off" if (mode == "diverge" and switch_val == "1") else "same-reply"
        body = json.dumps({
            "choices": [{"message": {"content": content, "reasoning_content": ""}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 3},
        }).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(body)

http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
EOF
chmod +x "$TMP/bin-crash" "$TMP/bin-server"

run_ab() {
  local bin="$1"; shift
  local vars=()
  while [ "$#" -gt 0 ] && [ "$1" != -- ]; do vars+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  OUT="$(env HOME="$HOME_DIR" PORT="$PORT" BIN="$bin" GREEDY_AB_OFF="$OUT_OFF" GREEDY_AB_ON="$OUT_ON" \
    ${vars[@]+"${vars[@]}"} bash "$ROOT/tests/greedy_ab.sh" "$TMP/model" TEST_KILL_SWITCH 1 8 "hi" 2>&1)"
  RC=$?
}

echo "── double-failure: crashing binary ──"
# Pre-populate stale identical outputs to prove greedy_ab.sh wipes them before running.
printf 'stale' > "$OUT_OFF"
printf 'stale' > "$OUT_ON"
run_ab "$TMP/bin-crash"
ok "crashing binary exits non-zero" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
lacks "  never reports IDENTICAL" "$OUT" "IDENTICAL"
has "  reports arm readiness failure" "$OUT" "failed to become ready"

echo "── double-failure: HTTP 500 from both arms ──"
run_ab "$TMP/bin-server" STUB_MODE=500
ok "HTTP 500 exits non-zero" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
lacks "  never reports IDENTICAL" "$OUT" "IDENTICAL"
has "  reports request/parse failure" "$OUT" "request/parse failed"

echo "── double-failure: invalid JSON 200 from both arms ──"
run_ab "$TMP/bin-server" STUB_MODE=badjson
ok "invalid JSON exits non-zero" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
lacks "  never reports IDENTICAL" "$OUT" "IDENTICAL"
has "  reports request/parse failure" "$OUT" "request/parse failed"

echo "── valid identical arms ──"
run_ab "$TMP/bin-server" STUB_MODE=identical
ok "identical arms exit 0" "$RC" "0"
has "  reports IDENTICAL with non-zero bytes" "$OUT" "IDENTICAL (17 bytes)"

echo "── valid diverging arms ──"
run_ab "$TMP/bin-server" STUB_MODE=diverge
ok "diverging arms exit non-zero" "$([ "$RC" -ne 0 ] && echo yes || echo no)" "yes"
has "  reports DIVERGED" "$OUT" "DIVERGED"

echo
TOTAL=$((PASS + FAIL))
if [ "$FAIL" -eq 0 ]; then echo "PASS $TOTAL/$TOTAL"; exit 0
else echo "FAIL $FAIL/$TOTAL"; exit 1; fi
