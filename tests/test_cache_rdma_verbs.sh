#!/bin/bash
# sushi-test: tier=hermetic
# Exercise the shipped verbs shim against a process-local TB5 provider.
set -euo pipefail

[[ $(uname -s) == Darwin ]] || exit 0

root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/sushi-cache-rdma.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp"
cc_flags=(-Wall -Wextra -Werror -O1 -g)
compile() {
    cc "${cc_flags[@]}" "$@" >"$tmp/compiler.log" 2>&1 || {
        cat "$tmp/compiler.log" >&2
        return 1
    }
}
compile -dynamiclib "$root/tests/cache_rdma/fake_rdma.c" \
    -install_name @rpath/librdma.dylib -o "$tmp/librdma.dylib"
compile -I"$root/src/tp" "$root/tests/cache_rdma/harness.c" \
    "$root/src/tp/ibv_shim.c" "$tmp/librdma.dylib" -Wl,-rpath,@loader_path -o "$tmp/check"
DYLD_LIBRARY_PATH="$tmp" "$tmp/check"
