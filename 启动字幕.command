#!/bin/sh
# ============================================================================
#  Yasno · 俄语实时双语字幕 —— 启动器（macOS）
#
#  双击本文件即可（.sh 在 macOS 上不能双击，所以用 .command 后缀）。
#
#  这里**只做一件事**：找到包里自带的 uv，把控制权交给 tools/setup_env.py。
#
#  为什么把逻辑全放到 Python 里：shell 的方言差异太坑。macOS 自带的是
#  bash 3.2（Apple 因为 GPLv3 一直没升到 4+），Linux 上更是各种 /bin/sh。
#  只要用到一点 bash 专有语法 —— 最典型的就是数组 `A+=(x)` —— 换个 shell
#  就报「未知的记号不能跟在标识符之后」这种完全看不出所以然的错，
#  而且是在真机上才炸。所以本文件刻意**只用 POSIX sh 语法**，
#  并且用 dash（严格 POSIX shell）校验过。
#
#  uv run 会在需要时装好 Python —— 所以这台机器上可以完全没有 Python。
# ============================================================================
cd "$(dirname "$0")" || exit 1

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    UV="./bin/uv-mac-arm64"
else
    UV="./bin/uv-mac-x64"
fi

if [ ! -f "$UV" ]; then
    echo "  [!] 找不到 $UV"
    echo "      包可能没解压完整，请重新解压一次。"
    printf '按回车退出'; read -r _dummy
    exit 1
fi

# zip 解压不保证保留执行位
chmod +x "$UV" 2>/dev/null

exec "$UV" run --python 3.12 --no-project tools/setup_env.py "$@"
