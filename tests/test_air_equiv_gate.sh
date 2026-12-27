#!/bin/bash
# sushi-test: tier=hermetic
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/scripts" "$tmp/zig-out/bin" "$tmp/zig-out/lib"
cp scripts/air_equiv_gate.sh "$tmp/scripts/"
cd "$tmp"
touch zig-out/lib/sushi.metallib{,.base}
echo '{"gen_metallib":"../bin/gen-metallib"}' > zig-out/lib/sushi.metallib.manifest.json
# Stop at the first generation request. Neither Metal nor Insight is needed.
printf '%s\n' '#!/bin/bash' '[[ $1 == --single-kernel ]] && exit 42' 'exit 1' > zig-out/bin/gen-metallib
chmod +x zig-out/bin/gen-metallib
rc=0
env -i PATH="$PATH" INSIGHT_BIN=/usr/bin/true bash scripts/air_equiv_gate.sh >out 2>&1 || rc=$?
if [ "$rc" != 42 ]; then
    echo "expected the installed generator to run, got exit $rc" >&2
    cat out >&2
    exit 1
fi
