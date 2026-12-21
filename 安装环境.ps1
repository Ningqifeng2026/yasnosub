# ============================================================================
#  中英俄实时双语字幕 —— 环境安装（在**新机器**上首次运行时执行一次）
#
#  用法：右键本文件 → 「使用 PowerShell 运行」
#        若被策略拦住，先在 PowerShell 里执行：
#          Set-ExecutionPolicy -Scope Process Bypass -Force
#
#  会做的事：
#    1. 检查 Python（需 3.10+）
#    2. 建虚拟环境 .venv
#    3. 从清华镜像装依赖
#    4. 从 hf-mirror 预下载模型（约 1.5 GB）
#    5. 自检
#
#  网络说明：本脚本已把 pip 和 HuggingFace 都指向国内镜像，
#            因此不翻墙也能装完。
# ============================================================================

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

chcp 65001 > $null
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:HF_HUB_DISABLE_XET = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"

function Step($n, $t) { Write-Host ""; Write-Host "[$n] $t" -ForegroundColor Cyan }
function OK($t) { Write-Host "    OK  $t" -ForegroundColor Green }
function Warn($t) { Write-Host "    !!  $t" -ForegroundColor Yellow }

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  中英俄实时双语字幕 —— 环境安装" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan

# ---------- 1. Python ----------
Step "1/5" "检查 Python"
$pyCmd = $null
foreach ($c in @("python", "py")) {
    try {
        $v = & $c --version 2>&1
        if ($v -match "Python (\d+)\.(\d+)") {
            $maj = [int]$Matches[1]; $min = [int]$Matches[2]
            if ($maj -eq 3 -and $min -ge 10) { $pyCmd = $c; OK "$v"; break }
            else { Warn "$v 版本过低（需 3.10+）" }
        }
    } catch {}
}
if (-not $pyCmd) {
    Write-Host ""
    Write-Host "  找不到合适的 Python。请先安装 Python 3.10+：" -ForegroundColor Red
    Write-Host "    winget install Python.Python.3.12" -ForegroundColor Yellow
    Write-Host "  或用国内镜像：https://mirrors.huaweicloud.com/python/" -ForegroundColor Yellow
    Read-Host "按回车退出"; exit 1
}

# ---------- 2. venv ----------
Step "2/5" "创建虚拟环境 .venv"
if (Test-Path ".venv\Scripts\python.exe") {
    OK "已存在，跳过"
} else {
    & $pyCmd -m venv .venv
    if (-not (Test-Path ".venv\Scripts\python.exe")) { Write-Host "  创建失败" -ForegroundColor Red; Read-Host; exit 1 }
    OK "创建完成"
}
$py = Join-Path $here ".venv\Scripts\python.exe"

# ---------- 3. 依赖 ----------
Step "3/5" "安装依赖（清华镜像，约 1.5 GB，需几分钟）"
& $py -m pip install --quiet --upgrade pip -i $MIRROR
$pkgs = @(
    "numpy", "soundfile", "pyaudiowpatch", "zhconv",
    "sherpa-onnx", "onnxruntime",
    "faster-whisper", "onnx-asr[cpu,hub]",
    "transformers", "sentencepiece", "torch"
)
& $py -m pip install -i $MIRROR @pkgs
if ($LASTEXITCODE -ne 0) { Write-Host "  依赖安装失败" -ForegroundColor Red; Read-Host; exit 1 }
OK "依赖装完"

# ---------- 4. 模型 ----------
Step "4/5" "预下载模型（走 hf-mirror）"
New-Item -ItemType Directory -Force -Path "models\vad" | Out-Null

if (-not (Test-Path "models\vad\silero_vad.onnx")) {
    $ok = $false
    foreach ($u in @(
        "https://hf-mirror.com/istupakov/silero-vad-onnx/resolve/main/silero_vad.onnx",
        "https://hf-mirror.com/deepghs/silero-vad-onnx/resolve/main/silero_vad.onnx"
    )) {
        try { Invoke-WebRequest -Uri $u -OutFile "models\vad\silero_vad.onnx" -TimeoutSec 120; $ok = $true; break } catch {}
    }
    if ($ok) { OK "silero_vad.onnx" } else { Warn "VAD 模型下载失败，请手动放到 models\vad\silero_vad.onnx" }
} else { OK "silero_vad.onnx 已存在" }

# SenseVoice —— 中/英/日/韩/粤的识别模型，比 whisper-small 快约 14 倍（关键）
New-Item -ItemType Directory -Force -Path "models\sensevoice" | Out-Null
if (-not (Test-Path "models\sensevoice\model.int8.onnx")) {
    $sb = "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main"
    foreach ($f in @("model.int8.onnx", "tokens.txt")) {
        try {
            Invoke-WebRequest -Uri "$sb/$f" -OutFile "models\sensevoice\$f" -TimeoutSec 900
        } catch {
            Warn "SenseVoice $f 下载失败"
        }
    }
    if (Test-Path "models\sensevoice\model.int8.onnx") { OK "SenseVoice（约 228MB）" }
    else { Warn "SenseVoice 缺失 —— 中/英会回退 whisper-small，慢约 14 倍" }
} else { OK "SenseVoice 已存在" }

$dl = @"
import os
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import snapshot_download
repos = ['Systran/faster-whisper-tiny',
         'Systran/faster-whisper-small',
         'utrobinmv/t5_translate_en_ru_zh_small_1024',
         'Helsinki-NLP/opus-mt-tr-en']
for r in repos:
    try:
        snapshot_download(r)
        print('    OK  ' + r)
    except Exception as e:
        print('    !!  ' + r + ': ' + type(e).__name__ + ' ' + str(e)[:80])
try:
    import onnx_asr
    onnx_asr.load_model('gigaam-v3-e2e-rnnt')
    print('    OK  gigaam-v3-e2e-rnnt')
except Exception as e:
    print('    !!  gigaam: ' + str(e)[:100])
"@
$dl | Out-File -FilePath "_dl.py" -Encoding utf8
& $py "_dl.py"
Remove-Item "_dl.py" -Force -ErrorAction SilentlyContinue
OK "模型下载阶段结束"

# ---------- 5. 自检 ----------
Step "5/5" "自检"
$chk = @"
import sys
mods = {}
for m in ['numpy','soundfile','pyaudiowpatch','zhconv','sherpa_onnx','onnxruntime',
          'faster_whisper','onnx_asr','transformers','torch']:
    try:
        __import__(m); mods[m] = 'OK'
    except Exception as e:
        mods[m] = 'FAIL ' + type(e).__name__
for k, v in mods.items():
    print(f'    {k:18s} {v}')
import sherpa_onnx
cfg = sherpa_onnx.VadModelConfig()
cfg.silero_vad.model = 'models/vad/silero_vad.onnx'
cfg.sample_rate = 16000
sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=10)
print('    VAD 模型加载     OK')
print('    Python', sys.version.split()[0])
"@
$chk | Out-File -FilePath "_chk.py" -Encoding utf8
& $py "_chk.py"
Remove-Item "_chk.py" -Force -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "================================================================" -ForegroundColor Green
Write-Host "  安装完成！以后双击「启动字幕.bat」即可使用。" -ForegroundColor Green
Write-Host "================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "  要调整行为，编辑 run_live.ps1 顶部的【设置】区。" -ForegroundColor DarkGray
Write-Host ""
Read-Host "按回车关闭"
