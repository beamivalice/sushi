#!/usr/bin/env bash
# start-loop.sh — Interactive launcher for the standalone DeepSeek-V4.1-Flash
# looped decoder pre-release (`sushi-ds41-loop`).
#
# Checks installed STQ packs in ~/.sushi/models/ (or $SUSHI_MODELS_DIR), lets
# you choose 1.75bpw or 2.7bpw, pulls the chosen pack if not yet downloaded,
# and launches the server with the bundled loop adapter (default depth=2).
#
# Extra arguments are forwarded to sushi-ds41-loop, e.g.:
#   ./start-loop.sh --loop-depth 3
#   ./start-loop.sh --no-loop
#   ./start-loop.sh --port 8080 --host 0.0.0.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -x "$SCRIPT_DIR/sushi-ds41-loop" ]; then
  BIN="$SCRIPT_DIR/sushi-ds41-loop"
elif [ -x "$SCRIPT_DIR/sushi" ]; then
  BIN="$SCRIPT_DIR/sushi"
else
  echo "error: sushi-ds41-loop binary not found in $SCRIPT_DIR" >&2
  exit 1
fi

MODELS_DIR="${SUSHI_MODELS_DIR:-$HOME/.sushi/models}"

PACK_175_ALIAS="deepseek-v4.1-flash:1.75bpw"
PACK_175_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
PACK_175_NAME="DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"

PACK_270_ALIAS="deepseek-v4.1-flash:2.7bpw"
PACK_270_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"
PACK_270_NAME="DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"

find_pack_dir() {
  local repo="$1" name="$2"
  if [ -f "$MODELS_DIR/$repo/config.json" ]; then
    printf '%s\n' "$MODELS_DIR/$repo"
    return 0
  fi
  if [ -f "$MODELS_DIR/$name/config.json" ]; then
    printf '%s\n' "$MODELS_DIR/$name"
    return 0
  fi
  return 1
}

RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB="$(( RAM_BYTES / 1073741824 ))"
DEFAULT_CHOICE=1
if [ "$RAM_GB" -ge 256 ]; then
  DEFAULT_CHOICE=2
fi

DIR_175="$(find_pack_dir "$PACK_175_REPO" "$PACK_175_NAME" || true)"
DIR_270="$(find_pack_dir "$PACK_270_REPO" "$PACK_270_NAME" || true)"

STATUS_175="not downloaded"
[ -n "$DIR_175" ] && STATUS_175="installed"
STATUS_270="not downloaded"
[ -n "$DIR_270" ] && STATUS_270="installed"

echo ""
echo "DeepSeek-V4.1-Flash Looped Decoder (Experimental)"
if [ "$RAM_GB" -gt 0 ]; then
  echo "Detected Mac memory: ${RAM_GB} GB"
fi
echo ""
echo "  1) DeepSeek-V4.1-Flash 1.75bpw (recommended for 64-192 GB Macs) [$STATUS_175]"
echo "  2) DeepSeek-V4.1-Flash 2.7bpw (recommended for 256 GB+ Macs)    [$STATUS_270]"
echo ""

CHOICE="$DEFAULT_CHOICE"
if [ -t 0 ]; then
  read -r -p "Select pack [1/2] (default: ${DEFAULT_CHOICE}): " REPLY || true
  if [ -n "${REPLY:-}" ]; then
    CHOICE="$REPLY"
  fi
fi

case "$CHOICE" in
  1|1.75|1.75bpw)
    CHOSEN_ALIAS="$PACK_175_ALIAS"
    CHOSEN_REPO="$PACK_175_REPO"
    CHOSEN_NAME="$PACK_175_NAME"
    MODEL_DIR="$DIR_175"
    ;;
  2|2.7|2.7bpw)
    CHOSEN_ALIAS="$PACK_270_ALIAS"
    CHOSEN_REPO="$PACK_270_REPO"
    CHOSEN_NAME="$PACK_270_NAME"
    MODEL_DIR="$DIR_270"
    ;;
  *)
    echo "error: invalid selection '$CHOICE' (choose 1 or 2)" >&2
    exit 1
    ;;
esac

if [ -z "$MODEL_DIR" ]; then
  echo ""
  echo "Downloading ${CHOSEN_ALIAS} into ${MODELS_DIR}..."
  "$BIN" pull "$CHOSEN_ALIAS"
  MODEL_DIR="$(find_pack_dir "$CHOSEN_REPO" "$CHOSEN_NAME" || true)"
  if [ -z "$MODEL_DIR" ]; then
    echo "error: failed to locate downloaded pack under $MODELS_DIR" >&2
    exit 1
  fi
fi

ADAPTER_DIR=""
if [ -f "$SCRIPT_DIR/adapters/r5a-000300/loop.json" ]; then
  ADAPTER_DIR="$SCRIPT_DIR/adapters/r5a-000300"
elif [ -f "$SCRIPT_DIR/loop-adapter/loop.json" ]; then
  ADAPTER_DIR="$SCRIPT_DIR/loop-adapter"
fi

echo ""
echo "Starting server with model: $MODEL_DIR"
if [ -n "$ADAPTER_DIR" ]; then
  echo "Bundled loop adapter:       $ADAPTER_DIR (auto-loaded at depth=2; pass --no-loop or --loop-depth <T> to override)"
else
  echo "Note: no bundled loop adapter found beside $BIN (pass --loop <dir> to enable looping)"
fi
echo ""

exec "$BIN" --serve --model-dir "$MODELS_DIR" --model "$MODEL_DIR" "$@"
