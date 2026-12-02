#!/bin/bash
# sushi-test: tier=hermetic
# Repo-hygiene gate: every tests/<file> path that docs/, CLAUDE.md, README.md, CONTRIBUTING.md, src/, .github/ or
# tests/CLAUDE.md names exists. A directory mention (tests/lib/) has no extension and is not a link.
# And every file the File column of docs/source-map.md names exists under src/: as written, or beside the entry
# before it in its cell. A name with a placeholder (`<arch>`) or a glob is not a path.
# Prints file:line and the path; silent when clean.
set -euo pipefail
cd "$(dirname "$0")/.."

hits=$(git grep -n -o -I -E 'tests/[A-Za-z0-9_./-]+\.(sh|py|cjs|mjs|json|md|jinja|txt|csv)' -- \
    docs CLAUDE.md AGENTS.md README.md CONTRIBUTING.md src .github tests/CLAUDE.md || true)

status=0
while IFS=: read -r file line path; do
    [ -n "$path" ] || continue
    [ -e "$path" ] && continue
    echo "$file:$line: $path does not exist"
    status=1
done <<< "$hits"

map=docs/source-map.md
n=0
while IFS= read -r line; do
    n=$((n + 1))
    case "$line" in '| `'*) ;; *) continue ;; esac
    cell=${line#| }
    cell=${cell%%|*}
    prev=""
    while [[ "$cell" == *'`'*'`'* ]]; do
        cell=${cell#*\`}
        name=${cell%%\`*}
        cell=${cell#*\`}
        base=${name##*/}
        case "$name" in *'<'* | *'*'*) continue ;; esac
        case "$base" in *.*) ;; *) continue ;; esac
        if [ -e "src/$name" ]; then
            prev=$(dirname "src/$name")
        elif [ -z "$prev" ] || [ "$name" != "$base" ] || [ ! -e "$prev/$name" ]; then
            echo "$map:$n: src/$name does not exist"
            status=1
        fi
    done
done < "$map"
exit "$status"
