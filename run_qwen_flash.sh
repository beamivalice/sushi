#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_BIN="$SCRIPT_DIR/zig-out/bin/sushi"
OFFICIAL_BIN="$(which sushi 2>/dev/null || echo "/opt/homebrew/bin/sushi")"

# 支持命令行参数指定，如:
#   ./run_qwen_flash.sh stq-4-uncensored --local --perf --256k
#   ./run_qwen_flash.sh stq-4 --official --perf --clean --public --500k
#   ./run_qwen_flash.sh 2.75-v2 --local --cool --256k
#   ./run_qwen_flash.sh 2.75-v2-uncensored --local --perf --256k
CLEAR_CACHE=false
THERMAL_MODE=""
BIN_CHOICE=""
BIND_ALL=""
CTX_SIZE=""
FILTERED_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --clean|--clear-cache)
            CLEAR_CACHE=true
            ;;
        --cool|--eco)
            THERMAL_MODE="cool"
            ;;
        --perf|--performance)
            THERMAL_MODE="perf"
            ;;
        --local|--dev)
            BIN_CHOICE="local"
            ;;
        --official|--brew|--system)
            BIN_CHOICE="official"
            ;;
        --public|--lan|--0.0.0.0|--host-all)
            BIND_ALL=true
            ;;
        --localhost|--local-only|--127.0.0.1)
            BIND_ALL=false
            ;;
        --256k|--256K)
            CTX_SIZE=262144
            ;;
        --500k|--500K)
            CTX_SIZE=500000
            ;;
        --128k|--128K)
            CTX_SIZE=131072
            ;;
        --ctx|--ctx-size)
            if [ -n "$2" ]; then
                CTX_SIZE="$2"
                shift
            fi
            ;;
        --ctx=*|--ctx-size=*)
            CTX_SIZE="${1#*=}"
            ;;
        *)
            FILTERED_ARGS+=("$1")
            ;;
    esac
    shift
done
set -- "${FILTERED_ARGS[@]}"

case "$CTX_SIZE" in
    256k|256K) CTX_SIZE=262144 ;;
    500k|500K) CTX_SIZE=500000 ;;
    128k|128K) CTX_SIZE=131072 ;;
esac

QUANT_CHOICE="$1"
if [ -n "$QUANT_CHOICE" ]; then
    shift # 移除位置参数，把后续其他参数留给 sushi serve
fi

if [ -z "$QUANT_CHOICE" ]; then
    echo "=========================================="
    echo "请选择要启动的 Qwen3.8-Flash-Next 版本:"
    echo "  1) STQ-4bpw                (新版 4bpw，Cooler 原生支持，96GB+ 机器)"
    echo "  2) STQ-4bpw-uncensored     (新版 STQ-4bpw + 去除审查向量 china-v1)"
    echo "  3) 2.75bpw v2.0            (STQ，需要 Sushi 1.5.1 或更新版本)"
    echo "  4) 2.75bpw v2.0            (STQ + 去除审查向量 china-v1)"
    echo "=========================================="
    read -rp "输入选项 [1–4，默认 4]: " USER_INPUT
    case "$USER_INPUT" in
        1|stq-4|stq-4bpw)
            QUANT_CHOICE="stq-4"
            ;;
        2|stq-4-uncensored)
            QUANT_CHOICE="stq-4-uncensored"
            ;;
        3|2.75|2.75bpw|2.75-v2|2.75bpw-v2)
            QUANT_CHOICE="2.75-v2"
            ;;
        4|2.75-v2-uncensored|"")
            QUANT_CHOICE="2.75-v2-uncensored"
            ;;
        *)
            QUANT_CHOICE="2.75-v2-uncensored"
            ;;
    esac

    if [ "$CLEAR_CACHE" = false ]; then
        read -rp "是否清空 SSD 前缀缓存 (~/.sushi/kv-cache)？[y/N，默认 N]: " USER_CACHE_INPUT
        case "$USER_CACHE_INPUT" in
            [Yy]*) CLEAR_CACHE=true ;;
        esac
    fi

    if [ -z "$THERMAL_MODE" ]; then
        echo "------------------------------------------"
        echo "请选择温控运行模式:"
        echo "  1) 低温护机模式 (推荐日常: 降温省电, 限制MTP深度, Prefill保持2048满速)"
        echo "  2) 极致性能模式 (满血全开, 深度投机~50-58 tok/s, 发热与风扇较大)"
        echo "------------------------------------------"
        read -rp "输入模式选项 [1 或 2，默认 2]: " THERMAL_CHOICE
        case "$THERMAL_CHOICE" in
            2|perf|performance|"")
                THERMAL_MODE="perf"
                ;;
            1|cool|eco|*)
                THERMAL_MODE="cool"
                ;;
        esac
    fi

    if [ -z "$BIN_CHOICE" ]; then
        echo "------------------------------------------"
        echo "请选择运行的 Sushi 程序内核:"
        echo "  1) 本地自编译版 (推荐: ./zig-out/bin/sushi, 含最新WebUI、联网搜索与统计面板)"
        echo "  2) 官方正式版   (Homebrew: $OFFICIAL_BIN)"
        echo "------------------------------------------"
        read -rp "输入内核选项 [1 或 2，默认 1]: " BIN_INPUT
        case "$BIN_INPUT" in
            2|official|brew|system)
                BIN_CHOICE="official"
                ;;
            1|local|dev|*)
                BIN_CHOICE="local"
                ;;
        esac
    fi

    if [ -z "$CTX_SIZE" ]; then
        echo "------------------------------------------"
        echo "请选择最大上下文大小 (Context Size):"
        echo "  1) 256K (262,144 tokens, 默认推荐: 显存充裕, Prefill维持宽Chunk满血)"
        echo "  2) 500K (500,000 tokens, 极限超长上下文)"
        echo "  3) 128K (131,072 tokens, 轻量级日常开发)"
        echo "------------------------------------------"
        read -rp "输入上下文选项 [1, 2 或 3，默认 1]: " CTX_INPUT
        case "$CTX_INPUT" in
            2|500|500k|500K)
                CTX_SIZE=500000
                ;;
            3|128|128k|128K)
                CTX_SIZE=131072
                ;;
            1|256|256k|256K|"")
                CTX_SIZE=262144
                ;;
            *)
                if [[ "$CTX_INPUT" =~ ^[0-9]+$ ]]; then
                    CTX_SIZE="$CTX_INPUT"
                else
                    CTX_SIZE=262144
                fi
                ;;
        esac
    fi

    if [ -z "$BIND_ALL" ]; then
        echo "------------------------------------------"
        read -rp "是否绑定到 0.0.0.0 开放局域网访问？[y/N，默认 N (仅限本机 127.0.0.1)]: " USER_BIND_INPUT
        case "$USER_BIND_INPUT" in
            [Yy]*) BIND_ALL=true ;;
            *) BIND_ALL=false ;;
        esac
    fi
fi

THERMAL_MODE="${THERMAL_MODE:-perf}"

MODEL_ROOT="$HOME/.sushi/models"
STQ_V2=false
CVECTOR_FLAG=()
case "$QUANT_CHOICE" in
    stq-4|stq-4bpw|4|4bpw|stq-4-uncensored|4-uncensored|4bpw-uncensored)
        TARGET_LIMIT=88000
        MODEL_NAME="Qwen3.8-Flash-Next-Sushi-STQ-4bpw"
        case "$QUANT_CHOICE" in
            stq-4-uncensored|4-uncensored|4bpw-uncensored)
                CVECTOR_FLAG=(--control-vector "$HOME/.lmstudio/models/zjj1993/Qwen3.8-Flash-Next-uncensored-china/china-v1.safetensors")
                ;;
        esac
        ;;
    2.75|2.75bpw|2.75-v2|2.75bpw-v2|2.75-v2-uncensored|*)
        TARGET_LIMIT=69000
        MODEL_NAME="Qwen3.8-Flash-Next-Sushi-STQ-2.75bpw"
        STQ_V2=true
        case "$QUANT_CHOICE" in
            2.75-v2-uncensored)
                CVECTOR_FLAG=(--control-vector "$HOME/.lmstudio/models/zjj1993/Qwen3.8-Flash-Next-uncensored-china/china-v1.safetensors")
                ;;
        esac
        ;;
esac

MODEL_PATH="$MODEL_ROOT/beamster/$MODEL_NAME"
MODEL_LABEL="$MODEL_NAME"
if [ "$STQ_V2" = true ]; then
    MODEL_LABEL="$MODEL_NAME v2.0"
fi

echo "📦 当前选择模型: $MODEL_LABEL"

# 1. 检查模型目录是否存在
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ 错误: 未找到模型目录: $MODEL_PATH" >&2
    exit 1
fi

# 2. 解析选择的 Sushi 二进制程序
BIN_CHOICE="${BIN_CHOICE:-local}"
if [ "$BIN_CHOICE" = "official" ]; then
    SUSHI_BIN="$OFFICIAL_BIN"
    BIN_DESC="官方正式版 ($OFFICIAL_BIN)"
else
    if [ -x "$LOCAL_BIN" ]; then
        SUSHI_BIN="$LOCAL_BIN"
        BIN_DESC="本地自编译版 ($LOCAL_BIN)"
    else
        echo "⚠️ 未在本地检测到编译好的程序 ($LOCAL_BIN)，回退至官方正式版 ($OFFICIAL_BIN)"
        SUSHI_BIN="$OFFICIAL_BIN"
        BIN_DESC="官方正式版 (自动回退)"
    fi
fi

if [ "$STQ_V2" = true ]; then
    min_minor=5
    min_patch=1
else
    min_minor=7
    min_patch=0
fi
supports_pack_version() {
    local version=$1 minor=$2 patch=$3
    [[ "$version" =~ ^sushi[[:blank:]]+([0-9]+)\.([0-9]+)\.([0-9]+)(-?) ]] || return 1
    if (( BASH_REMATCH[1] != 1 )); then
        (( BASH_REMATCH[1] > 1 ))
    elif (( BASH_REMATCH[2] != minor )); then
        (( BASH_REMATCH[2] > minor ))
    elif (( BASH_REMATCH[3] != patch )); then
        (( BASH_REMATCH[3] > patch ))
    else
        [[ -z "${BASH_REMATCH[4]}" ]]
    fi
}
SUSHI_VERSION=$("$SUSHI_BIN" --version 2>/dev/null) || SUSHI_VERSION=""
if ! supports_pack_version "$SUSHI_VERSION" "$min_minor" "$min_patch"; then
    echo "❌ $MODEL_LABEL 需要 Sushi 1.$min_minor.$min_patch 或更新版本。请使用兼容的内核（本机可用 --local）。" >&2
    exit 1
fi

SUSHI_HELP=$("$SUSHI_BIN" serve --help) || exit 1
if [[ "$SUSHI_HELP" == *"--prefill-chunk-max "* ]]; then
    PREFILL_FLAG=--prefill-chunk-max
elif [[ "$SUSHI_HELP" == *"--prefill-chunk "* ]]; then
    PREFILL_FLAG=--prefill-chunk
else
    echo "❌ 当前内核无法设置 prefill chunk，请使用 --local。" >&2
    exit 1
fi
if (( ${#CVECTOR_FLAG[@]} )) && [[ "$SUSHI_HELP" != *"--control-vector "* ]]; then
    echo "❌ 所选模型需要 --control-vector，请使用支持该参数的本地内核（--local）。" >&2
    exit 1
fi

# 3. 检查并按需设置 macOS 显存上限 (wired_limit_mb)
CURRENT_LIMIT=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)

if [ "$CURRENT_LIMIT" -lt "$TARGET_LIMIT" ]; then
    echo "⚙️ 当前 iogpu.wired_limit_mb 为 ${CURRENT_LIMIT}MB，需要设置为 ${TARGET_LIMIT}MB..."
    sudo sysctl iogpu.wired_limit_mb=$TARGET_LIMIT
else
    echo "✅ iogpu.wired_limit_mb 已就绪 (${CURRENT_LIMIT}MB >= ${TARGET_LIMIT}MB)，无需重复设置"
fi

# 4. 按需清理 SSD 前缀缓存
if [ "$CLEAR_CACHE" = true ]; then
    CACHE_DIR="$HOME/.sushi/kv-cache"
    if [ -d "$CACHE_DIR" ]; then
        echo "🧹 正在清理 SSD 前缀缓存 ($CACHE_DIR/*)..."
        rm -rf "$CACHE_DIR"/*
        echo "✨ 缓存已清空"
    fi
fi

CTX_SIZE="${CTX_SIZE:-262144}"
echo "🚀 启动 sushi 服务 ($MODEL_LABEL | 内核: $BIN_DESC)..."
echo "🧠 上下文容量: $((CTX_SIZE / 1024))K (${CTX_SIZE} tokens)"

# 5. 组装网络绑定参数
BIND_ALL="${BIND_ALL:-false}"
HOST_FLAGS=()
if [ "$BIND_ALL" = true ]; then
    HOST_FLAGS=(--host 0.0.0.0)
    echo "🌐 网络绑定: 0.0.0.0 (局域网设备可访问)"
else
    echo "🔒 网络绑定: 127.0.0.1 (仅限本机访问)"
fi

# 6. 组装温控与启动参数
THERMAL_FLAGS=()
RUN_CMD=("$SUSHI_BIN" serve)

if [ "$THERMAL_MODE" = "cool" ]; then
    echo "❄️ 温控模式: 低温护机已激活 (MTP深度限3, Prefill上限2048, 关闭GPU空闲保温)"
    THERMAL_FLAGS+=(
        --mtp-max-depth 3
        "$PREFILL_FLAG" 2048
        --gpu-warm-secs 0
    )
else
    echo "🔥 运行模式: 极致性能已激活 (全频调度, 深度投机)"
    RUN_CMD=(taskpolicy -a "$SUSHI_BIN" serve)
    THERMAL_FLAGS+=(
        "$PREFILL_FLAG" 2048
    )
fi

exec "${RUN_CMD[@]}" \
  --model "$MODEL_PATH" \
  ${HOST_FLAGS[@]+"${HOST_FLAGS[@]}"} \
  --qwen-gdn 16 \
  ${CVECTOR_FLAG[@]+"${CVECTOR_FLAG[@]}"} \
  --mtp \
  --kv-quant 8 \
  --mtp-head-kv-quant \
  --ctx-size "$CTX_SIZE" \
  "${THERMAL_FLAGS[@]}" \
  --max-tokens 64000 \
  --prefix-cache-disk 20GB \
  --temp 1 "$@"
