#!/usr/bin/env bash
# ============================================================================
#  Yasno · 俄语实时双语字幕 —— macOS 安装脚本
#
#  ⚠️ 在 macOS 上能做什么、不能做什么
#
#     ✅ 语音识别 + 翻译      —— 跨平台，正常用
#     ✅ 悬浮字幕窗 / 外观设置 —— tkinter 跨平台，正常用
#     ❌ 实时音频采集          —— Windows WASAPI loopback 独有，
#                               macOS 上抓不到系统声音和麦克风
#
#     所以 macOS 上请用**离线模式**试听效果：
#         ./run-macos.sh                       # 自动用 sampleaudio/ 里的样例
#         ./run-macos.sh 你的音频.mp3 --realtime
#
#  用法：
#     chmod +x install-macos.sh
#     ./install-macos.sh
# ============================================================================
set -e
cd "$(dirname "$0")"

echo "================================================================"
echo "  Yasno · 俄语实时双语字幕 —— macOS 环境安装"
echo "================================================================"
echo ""
echo "  提示：macOS 上无法做实时采集（WASAPI 是 Windows 专有）。"
echo "        本脚本装好后可用离线模式试听识别与翻译效果。"
echo ""

# ---------------------------------------------------------------- 1. Python
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then
        v=$("$c" -c 'import sys; print(sys.version_info[0]*100+sys.version_info[1])' 2>/dev/null || echo 0)
        if [ "$v" -ge 310 ] 2>/dev/null; then PY="$c"; break; fi
    fi
done
if [ -z "$PY" ]; then
    echo "❌ 找不到 Python 3.10+。请先安装："
    echo "     brew install python@3.12"
    echo "   或从 https://www.python.org/downloads/macos/ 下载"
    exit 1
fi
echo "[1/5] Python: $("$PY" --version 2>&1)"

# tkinter 是 macOS 上最容易缺的一块：Homebrew 的 python 默认不带，
# 等装完 2GB 依赖才发现窗口起不来就太亏了，所以这里先查。
if ! "$PY" -c "import tkinter" >/dev/null 2>&1; then
    echo ""
    echo "❌ 这个 Python 没有 tkinter，悬浮字幕窗会起不来。"
    echo ""
    echo "   用 Homebrew 的 Python 的话，补一下："
    echo "       brew install python-tk"
    echo ""
    echo "   或者换 python.org 的官方安装包（自带 tkinter）重来一次。"
    echo ""
    exit 1
fi
echo "      tkinter OK"

# ------------------------------------------------------------------ 2. venv
if [ -x ".venv/bin/python" ]; then
    echo "[2/5] 虚拟环境已存在，复用 .venv"
else
    echo "[2/5] 创建虚拟环境 .venv ..."
    "$PY" -m venv .venv
fi
VPY=".venv/bin/python"

# --------------------------------------------------------------- 3. 依赖
# 注意：**不装 pyaudiowpatch** —— 它只有 Windows 版，装了会失败
#
# pip 源默认官方。国内慢的话指定镜像重跑：
#     PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./install-macos.sh
PIP_INDEX="${PIP_INDEX:-https://pypi.org/simple}"
echo "[3/5] 安装依赖（约 2-3 GB，视网速几分钟到十几分钟）..."
echo "      pip 源: $PIP_INDEX"
"$VPY" -m pip install --quiet --upgrade pip -i "$PIP_INDEX"
"$VPY" -m pip install --quiet -i "$PIP_INDEX" \
    numpy soundfile \
    sherpa-onnx onnxruntime \
    faster-whisper "onnx-asr[cpu,hub]" \
    transformers sentencepiece torch zhconv
echo "      依赖装完"

# --------------------------------------------------------------- 4. 模型
# 下载源不写死：国内直连 huggingface.co 基本不通，海外反过来嫌国内镜像慢。
# 自己设了 HF_ENDPOINT 就完全听你的。
if [ -n "$HF_ENDPOINT" ]; then
    echo "[4/5] 预下载模型（用指定的源）..."
else
    HF_ENDPOINT="https://huggingface.co"
    if ! curl -sIf --max-time 6 -o /dev/null "$HF_ENDPOINT" 2>/dev/null; then
        HF_ENDPOINT="https://hf-mirror.com"
    fi
    echo "[4/5] 预下载模型（自动选源）..."
fi
echo "      HF 源: $HF_ENDPOINT"
export HF_ENDPOINT

# 先下到 .part、校验大小、再改名。
# 不这么做的话：curl 中途失败会在目标路径留个半截文件，下次跑看到
# 「文件已存在」就跳过，然后拿着残缺的 onnx 抛一个完全看不出原因的错。
fetch() {
    local _url="$1" _dest="$2" _min="${3:-1024}" _tmp _size
    _tmp="$_dest.part"
    if curl -fL --retry 3 --retry-delay 2 --max-time 1800 -o "$_tmp" "$_url"; then
        # 文件可能压根没建出来（比如 curl 崩了），wc 会报错并吐空值，
        # 那样后面 [ -ge ] 会嚷嚷 integer expected —— 所以兜个底。
        _size=$(wc -c < "$_tmp" 2>/dev/null | tr -d ' ')
        : "${_size:=0}"
        if [ "$_size" -ge "$_min" ]; then
            mv "$_tmp" "$_dest"
            return 0
        fi
        echo "          文件只有 ${_size}B，明显不对，当失败处理"
    fi
    rm -f "$_tmp"
    return 1
}

mkdir -p models/vad models/sensevoice

if [ -f models/vad/silero_vad.onnx ]; then
    echo "      OK  silero_vad.onnx（已存在）"
elif fetch "$HF_ENDPOINT/istupakov/silero-vad-onnx/resolve/main/silero_vad.onnx" \
           models/vad/silero_vad.onnx 100000; then
    echo "      OK  silero_vad.onnx"
else
    echo "      !! silero_vad.onnx 下载失败，请手动放到 models/vad/"
fi

SB="$HF_ENDPOINT/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main"
if [ -f models/sensevoice/model.int8.onnx ]; then
    echo "      OK  SenseVoice（已存在）"
elif fetch "$SB/model.int8.onnx" models/sensevoice/model.int8.onnx 100000000; then
    echo "      OK  SenseVoice（约 228MB）"
else
    echo "      !! SenseVoice 下载失败"
fi

if [ -f models/sensevoice/tokens.txt ]; then
    :
elif fetch "$SB/tokens.txt" models/sensevoice/tokens.txt 1000; then
    echo "      OK  tokens.txt"
else
    echo "      !! tokens.txt 下载失败"
fi

export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
"$VPY" - <<'PYEOF'
import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
print("      源: " + os.environ.get("HF_ENDPOINT", "(默认)"))
from huggingface_hub import snapshot_download
for r in ["Systran/faster-whisper-tiny",
          "Systran/faster-whisper-small",
          "utrobinmv/t5_translate_en_ru_zh_small_1024",
          "Helsinki-NLP/opus-mt-tr-en"]:
    try:
        snapshot_download(r)
        print("      OK  " + r)
    except Exception as e:
        print("      !!  " + r + ": " + type(e).__name__)
try:
    import onnx_asr
    onnx_asr.load_model("gigaam-v3-e2e-rnnt")
    print("      OK  gigaam-v3-e2e-rnnt")
except Exception as e:
    print("      !!  gigaam: " + str(e)[:90])
PYEOF

# --------------------------------------------------------------- 5. 样例+自检
echo "[5/5] 生成示例音频 + 自检 ..."

# 用 macOS 自带的 say 合成中/英/俄样例。俄语语音（Milena）不是所有机器都装了，
# 缺了就跳过——这里必须容错，别让整个安装因为"少个语音"而失败。
"$VPY" tools/benchmarks/build_sample.py || true

echo ""
if ! "$VPY" - <<'PYEOF'
import glob
import sys
mods = ["numpy", "soundfile", "sherpa_onnx", "onnxruntime",
        "faster_whisper", "onnx_asr", "transformers", "torch", "zhconv"]
bad = []
for m in mods:
    try:
        __import__(m)
        print("      OK   " + m)
    except Exception as e:
        print("      FAIL " + m + "  " + type(e).__name__)
        bad.append(m)
try:
    import sherpa_onnx
    c = sherpa_onnx.VadModelConfig()
    c.silero_vad.model = "models/vad/silero_vad.onnx"
    c.sample_rate = 16000
    sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=10)
    print("      OK   VAD 模型加载")
except Exception as e:
    print("      FAIL VAD: " + str(e)[:80])
    bad.append("vad")

samples = sorted(glob.glob("sampleaudio/*.wav"))
if samples:
    print("      OK   示例音频 " + ", ".join(s.split("/")[-1] for s in samples))
else:
    print("      --   没有示例音频（不影响，用 --file 指你自己的文件）")
    print("           macOS 上装个语音就能生成：系统设置 → 辅助功能 →")
    print("           朗读内容 → 系统声音 → 管理声音 → 加一个俄语(Milena)")

print("")
print("      Python " + sys.version.split()[0])
if bad:
    print("      有 " + str(len(bad)) + " 项失败: " + ", ".join(bad))
sys.exit(1 if bad else 0)
PYEOF
then
    echo ""
    echo "❌ 自检没过（上面标 FAIL 的那几项）。"
    echo ""
    echo "   常见原因和办法："
    echo "     - 某个模型没下全（网络中途断了）"
    echo "         rm -rf models && ./install-macos.sh"
    echo "     - torch / onnxruntime 装失败"
    echo "         .venv/bin/python -m pip install torch onnxruntime"
    echo "       （国内慢就加 -i https://pypi.tuna.tsinghua.edu.cn/simple）"
    echo ""
    exit 1
fi

echo ""
echo "================================================================"
echo "  装好了。macOS 上请这样用（离线模式）："
echo ""
echo "      ./run-macos.sh                    # 用 sampleaudio/ 里的样例"
echo "      ./run-macos.sh 你的音频.mp3        # 或用你自己的文件"
echo ""
echo "  第一次跑要加载模型，等十几秒出现悬浮窗是正常的。"
echo "  字幕窗可以用鼠标拖，右键有外观设置（字号/颜色/行数）。"
echo ""
echo "  实时采集（抓系统声音/麦克风）只在 Windows 上可用，"
echo "  原因见 README 的「macOS / Linux」一节。"
echo "================================================================"
