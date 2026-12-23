#!/bin/bash
# sushi-test: tier=host
# test_units_runtime_smoke.sh — fast, hermetic `-Dunits=true` artifact smoke & ABI guard:
#   1. `zig-out/bin/sushi --version` and `--help` exit 0 cleanly.
#   2. `zig-out/bin/bento --version` and `--help` exit 0 cleanly.
#   3. `nm -gU zig-out/lib/libsushi_engine.dylib` exports ONLY `_sushi_engine_v1`
#      (zero leaked internal `_sushi_*` symbols).
#   4. `nm -m zig-out/units/*.o` verifies the sole TLS owner (`host_net_tls.o` when split,
#      else `host_http.o`) carries >0 `crypto.tls` / `http.Client` symbols (non-vacuous
#      positive sanity check) while every other unit (incl. `host_cli_ops`, `mcp`,
#      `server_api*`, and `host_http` once `host_net_tls` exists) carries 0.
#   5. `nm -g zig-out/units/*.o` verifies every `_sushi_shared_*` symbol has an exact
#      single-owner `T` definition, every `U` reference resolves, and every hashed cell
#      has 0 layout-hash mismatches across units.
#   6. `strings zig-out/units/text_chat.o` contains 0 test-fixture leakage (`qwen38_flash_next`).
#
# Usage: ./tests/test_units_runtime_smoke.sh [--no-build]

set -u
cd "$(dirname "$0")/.." || exit 1
. "$(dirname "$0")/private_cache.sh"

ZIG="${ZIG:-$PWD/.zig-toolchain/zig}"
PYTHON="${SUSHI_GATE_PYTHON:-python3}"
QUIET="$HOME/.sushi/runs/QUIET"
NO_BUILD="${SUSHI_NO_BUILD:-0}"

for arg in "$@"; do
    case "$arg" in
        --no-build) NO_BUILD=1 ;;
        -h | --help)
            sed -n '3,17p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "test_units_runtime_smoke: unknown argument '$arg'" >&2
            exit 2
            ;;
    esac
done

PASS=0
FAIL=0
ok()   { PASS=$((PASS + 1)); echo "  PASS: $1"; }
fail() { FAIL=$((FAIL + 1)); echo "  FAIL: $1"; }

if [ "$NO_BUILD" -eq 0 ]; then
    while [ -e "$QUIET" ]; do sleep 5; done
    # Remove stale pre-split `.o` files (e.g. legacy `host.o`) before installing fresh units.
    rm -f zig-out/units/*.o
    TMP_BUILD=$(mktemp)
    trap 'rm -f "$TMP_BUILD"' EXIT
    if ! taskpolicy -a "$ZIG" build sushi bento engine-dylib units -Doptimize=ReleaseFast -Dunits=true >"$TMP_BUILD" 2>&1; then
        echo "  FAIL: zig build sushi bento engine-dylib units -Doptimize=ReleaseFast -Dunits=true failed"
        tail -25 "$TMP_BUILD" | sed 's/^/    /'
        exit 1
    fi
fi

echo "== [1/6] CLI smoke (sushi & bento) =="
for bin in zig-out/bin/sushi zig-out/bin/bento; do
    if [ ! -x "$bin" ]; then
        fail "$bin missing"
        continue
    fi
    name=$(basename "$bin")
    ver_out=$("$bin" --version 2>&1)
    ver_rc=$?
    if [ "$ver_rc" -eq 0 ] && echo "$ver_out" | grep -q "^${name} " && echo "$ver_out" | grep -q "^engine cooler$"; then
        ok "$name --version exits 0 and reports $name + engine cooler"
    else
        fail "$name --version failed (rc=$ver_rc): $(echo "$ver_out" | tr '\n' ' ')"
    fi
    help_out=$("$bin" --help 2>&1)
    help_rc=$?
    if [ "$help_rc" -eq 0 ] && echo "$help_out" | grep -qi "usage:"; then
        ok "$name --help exits 0 with usage"
    else
        fail "$name --help failed (rc=$help_rc)"
    fi
done

echo "== [2/6] libsushi_engine.dylib export surface =="
DYLIB="zig-out/lib/libsushi_engine.dylib"
if [ ! -f "$DYLIB" ]; then
    fail "$DYLIB missing"
else
    EXPORT_CHECK=$("$PYTHON" - "$DYLIB" <<'PY'
import subprocess, sys
out = subprocess.check_output(["nm", "-gU", sys.argv[1]], text=True)
linker_syms = {"___dso_handle", "__mh_dylib_header"}
exported = []
for line in out.splitlines():
    parts = line.split(None, 2)
    if len(parts) == 3:
        sym = parts[2].strip()
        if sym not in linker_syms:
            exported.append(sym)
if exported != ["_sushi_engine_v1"]:
    print(f"expected ['_sushi_engine_v1'], got {exported!r}")
    sys.exit(1)
print("OK: sole export _sushi_engine_v1")
PY
    )
    if [ $? -eq 0 ]; then
        ok "libsushi_engine.dylib exports ONLY _sushi_engine_v1"
    else
        fail "libsushi_engine.dylib export leak: $EXPORT_CHECK"
    fi
fi

echo "== [3/6] TLS / http.Client isolation across units =="
count_tls_hits() {
    local obj="$1"
    local nm_out
    if ! nm_out=$(nm -m "$obj" 2>/dev/null); then
        echo "-1"
        return 1
    fi
    printf '%s\n' "$nm_out" | grep -ciE 'crypto\.tls|http\.Client' || true
}

if [ -f "zig-out/units/host_net_tls.o" ]; then
    TLS_OWNER="host_net_tls.o"
    ISO_UNITS="host_http host_cli_ops mcp server_api_infer server_api_admin"
else
    TLS_OWNER="host_http.o"
    ISO_UNITS="host_cli_ops mcp server_api"
fi

TLS_OWNER_OBJ="zig-out/units/${TLS_OWNER}"
if [ ! -f "$TLS_OWNER_OBJ" ]; then
    fail "$TLS_OWNER_OBJ missing"
else
    OWNER_TLS_HITS=$(count_tls_hits "$TLS_OWNER_OBJ")
    if [ "$OWNER_TLS_HITS" -gt 0 ]; then
        ok "${TLS_OWNER} carries TLS/http.Client symbols ($OWNER_TLS_HITS hits; non-vacuous check)"
    else
        fail "${TLS_OWNER} has $OWNER_TLS_HITS TLS/http.Client symbols (unexpectedly stripped, unreadable, or missing TLS)"
    fi
fi

for iso_unit in $ISO_UNITS; do
    obj="zig-out/units/${iso_unit}.o"
    if [ ! -f "$obj" ]; then
        fail "$obj missing"
        continue
    fi
    hits=$(count_tls_hits "$obj")
    if [ "$hits" -eq 0 ]; then
        ok "${iso_unit}.o has 0 crypto.tls / http.Client symbols"
    else
        fail "${iso_unit}.o leaked $hits crypto.tls / http.Client symbol(s) (or nm failed)"
    fi
done

TLS_LEAKERS=""
UNIT_COUNT=0
for obj in zig-out/units/*.o; do
    [ -f "$obj" ] || continue
    UNIT_COUNT=$((UNIT_COUNT + 1))
    base=$(basename "$obj")
    [ "$base" = "$TLS_OWNER" ] && continue
    hits=$(count_tls_hits "$obj")
    if [ "$hits" -ne 0 ]; then
        TLS_LEAKERS="${TLS_LEAKERS} ${base}(${hits})"
    fi
done
if [ "$UNIT_COUNT" -lt 10 ]; then
    fail "expected >=10 unit objects in zig-out/units/, found $UNIT_COUNT"
elif [ -z "$TLS_LEAKERS" ]; then
    ok "all $((UNIT_COUNT - 1)) non-${TLS_OWNER} units have 0 crypto.tls / http.Client symbols"
else
    fail "TLS/http.Client leaked outside ${TLS_OWNER}:${TLS_LEAKERS}"
fi

echo "== [4/6] Cross-unit _sushi_shared_* single-owner & layout-hash invariant =="
SHARED_CHECK=$("$PYTHON" - zig-out/units/*.o <<'PY'
import os, re, subprocess, sys

objs = sorted(p for p in sys.argv[1:] if os.path.isfile(p))
if len(objs) < 10:
    print(f"too few unit objects: {len(objs)}")
    sys.exit(1)

defs = {}
non_text_defs = {}
refs = {}
hash_re = re.compile(r"^(_sushi_shared_.+)_([0-9a-f]{16})$")

for obj in objs:
    unit = os.path.basename(obj)
    out = subprocess.check_output(["nm", "-g", obj], text=True)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "U":
            sym = parts[1]
            if sym.startswith("_sushi_shared_"):
                refs.setdefault(sym, []).append(unit)
        elif len(parts) >= 3:
            sym_type, sym = parts[1], parts[2]
            if sym.startswith("_sushi_shared_"):
                if sym_type == "T":
                    defs.setdefault(sym, []).append(unit)
                else:
                    non_text_defs.setdefault(sym, []).append((sym_type, unit))

errs = []
if not defs:
    errs.append("0 _sushi_shared_* T definitions found across units")
for sym, owners in sorted(defs.items()):
    if len(owners) != 1:
        errs.append(f"multi-owner def {sym}: {owners}")
for sym, entries in sorted(non_text_defs.items()):
    errs.append(f"non-T _sushi_shared_* def {sym}: {entries}")
for sym, users in sorted(refs.items()):
    if sym not in defs:
        errs.append(f"unresolved _sushi_shared_* ref {sym} from {users}")

by_base = {}
for sym in set(defs) | set(refs):
    m = hash_re.match(sym)
    if m:
        by_base.setdefault(m.group(1), set()).add(m.group(2))
for base, hashes in sorted(by_base.items()):
    if len(hashes) > 1:
        errs.append(f"layout-hash skew for {base}: {sorted(hashes)}")

if errs:
    print("; ".join(errs[:8]))
    sys.exit(1)
print(f"{len(objs)} units, {len(defs)} single-owner T defs, {len(refs)} resolved U refs, 0 hash skew")
PY
)
if [ $? -eq 0 ]; then
    ok "_sushi_shared_* invariant holds ($SHARED_CHECK)"
else
    fail "_sushi_shared_* violation: $SHARED_CHECK"
fi

echo "== [5/6] text_chat.o test-fixture leakage check =="
TEXT_CHAT_OBJ="zig-out/units/text_chat.o"
if [ ! -f "$TEXT_CHAT_OBJ" ]; then
    fail "$TEXT_CHAT_OBJ missing"
else
    if ! STR_OUT=$(strings "$TEXT_CHAT_OBJ" 2>/dev/null); then
        fail "strings failed on $TEXT_CHAT_OBJ"
    else
        FIXTURE_HITS=$(printf '%s\n' "$STR_OUT" | grep -c "qwen38_flash_next" || true)
        if [ "$FIXTURE_HITS" -eq 0 ]; then
            ok "text_chat.o has 0 embedded test-fixture strings (qwen38_flash_next)"
        else
            fail "text_chat.o leaked test fixture (qwen38_flash_next hits=$FIXTURE_HITS)"
        fi
    fi
fi

echo "== [6/6] summary =="
echo "PASS: $PASS  FAIL: $FAIL"
[ "$FAIL" -eq 0 ]
