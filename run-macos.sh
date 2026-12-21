#!/bin/sh
# ============================================================================
#  Yasno · 俄语实时双语字幕 —— 离线启动器（macOS / Linux）
#
#      ./run-macos.sh                     # 用 sampleaudio/ 里的样例
#      ./run-macos.sh 你的音频.mp3         # 或用你自己的文件
#      ./run-macos.sh --mic               # 抓麦克风
#
#  这里只负责把参数转交给 tools/setup_env.py —— 逻辑都在 Python 里。
#
#  ⚠️ 本文件以前用的是 bash 数组 `EXTRA+=("$a")`。那在 bash 里没问题，
#  但换个 shell（dash、某些 /bin/sh）就会报「未知的记号不能跟在标识符之后」
#  这类完全看不出所以然的错。现在改用 POSIX sh 的写法，
#  并用 dash 校验过 —— 任何 shell 都能跑。
# ============================================================================
cd "$(dirname "$0")" || exit 1

# 找 uv（找不到就直接用已有的 .venv，至少能跑）
UV=""
for cand in ./bin/uv-mac-arm64 ./bin/uv-mac-x64 ./bin/uv-linux-x64; do
    if [ -f "$cand" ]; then UV="$cand"; break; fi
done

if [ -n "$UV" ]; then
    chmod +x "$UV" 2>/dev/null
    PY="$("$UV" python find 3.12 2>/dev/null | head -1)"
    if [ -n "$PY" ] && [ -x "$PY" ]; then
        exec "$PY" tools/setup_env.py "$@"
    fi
fi

# 退回用已经建好的虚拟环境
if [ -x ./.venv/bin/python ]; then
    exec ./.venv/bin/python tools/setup_env.py "$@"
fi

echo "  [!] 还没准备好环境。请先双击或运行 启动字幕.command / 启动字幕.sh。"
exit 1
