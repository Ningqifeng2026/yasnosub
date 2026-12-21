#!/bin/sh
# ============================================================================
#  Yasno · 俄语实时双语字幕 —— 启动器（Linux）
#
#      chmod +x 启动字幕.sh && ./启动字幕.sh
#      ./启动字幕.sh 你的音频.mp3
#
#  和 启动字幕.command 一样：这里只负责找到自带 uv 并交给 Python，
#  真正的逻辑（装 Python、建环境、下模型、判断抓什么音频）在
#  tools/setup_env.py 里 —— 因为 shell 方言差异太坑，本文件只用 POSIX sh，
#  并用 dash 校验过。
# ============================================================================
cd "$(dirname "$0")" || exit 1

ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|amd64) UV="./bin/uv-linux-x64" ;;
    aarch64|arm64) UV="./bin/uv-linux-x64" ;;
    *) UV="./bin/uv-linux-x64" ;;
esac

if [ ! -f "$UV" ]; then
    echo "  [!] 找不到 $UV"
    echo "      包可能没解压完整，请重新解压一次。"
    printf '按回车退出'; read -r _dummy
    exit 1
fi

chmod +x "$UV" 2>/dev/null

exec "$UV" run --python 3.12 --no-project tools/setup_env.py "$@"
