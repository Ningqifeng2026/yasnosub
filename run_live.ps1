# ============================================================================
#  Yasno · 俄语实时双语字幕  ——  启动器
#
#  双击「启动字幕.bat」即可。启动时会先弹出选择界面（语种 / 音频来源），
#  选择会被记住，下次自动带上。
#
#  下面的设置是「首次运行时的默认值」，以及一些不受界面控制的参数。
#  注意：本文件必须保存为 UTF-8 with BOM，否则 PowerShell 5.1 会把中文当 GBK 解，
#        导致引号被破坏、脚本静默失败。
# ============================================================================

# ---------------------------- 默认值 ----------------------------
$Source = "loopback"     # loopback = 系统声音 | mic = 麦克风 | both = 两者
$Langs  = "zh,en,ru"     # 首次运行时的默认勾选
$Extra  = @()            # 额外参数，例如 @("--vad-threshold", "0.2")
$ShowDialog = $true      # 启动时是否弹出选择界面；改成 $false 可跳过
# --------------------------------------------------------------

$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

chcp 65001 > $null
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host ""
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  Yasno · 俄语实时双语字幕" -ForegroundColor Cyan
Write-Host "  本地运行 · 纯 CPU · 只被动采集，绝不播放任何声音" -ForegroundColor Cyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host ""

# ---- 环境自检：缺就自动装，不让用户自己去找别的脚本 ----
# 注意要同时看**两个**标记：
#   .env_ready     = Python 环境和依赖装好了
#   .bootstrap_done = 模型也下好了
# 只看前者的话，模型下载失败（但依赖装成了）时会被当成"已就绪"，
# 直接启动应用 -> 撞一个 VAD 模型不存在的 traceback。
$py = Join-Path $here ".venv\Scripts\python.exe"
$stampEnv = Join-Path $here ".env_ready"
$stampModels = Join-Path $here ".bootstrap_done"
$ready = (Test-Path $py) -and (Test-Path $stampEnv) -and (Test-Path $stampModels)
if (-not $ready) {
    $boot = Join-Path $here "bootstrap_env.ps1"
    if (-not (Test-Path $boot)) {
        Write-Host "  [错误] 找不到运行环境，也没有找到 bootstrap_env.ps1。" -ForegroundColor Red
        Write-Host "         包可能没解压完整，请重新解压一次。" -ForegroundColor Red
        Read-Host "按回车关闭"
        exit 1
    }
    if (Test-Path $py) {
        Write-Host "  环境在，但模型还没下完 —— 接着上次继续。" -ForegroundColor Yellow
    } else {
        Write-Host "  检测到是第一次运行，先自动准备环境。" -ForegroundColor Yellow
    }
    Write-Host "  （要联网，会下载 Python + 依赖 + 模型，合计约 2~3 GB）" -ForegroundColor Yellow
    Write-Host ""
    & powershell -NoProfile -ExecutionPolicy Bypass -File $boot
    if (-not (Test-Path $py)) {
        Write-Host ""
        Write-Host "  [错误] 环境准备没有成功，请把上面的信息截图反馈。" -ForegroundColor Red
        Read-Host "按回车关闭"
        exit 1
    }
    Write-Host ""
    Write-Host "  环境就绪，开始启动。" -ForegroundColor Green
    Write-Host ""
}
if (-not (Test-Path (Join-Path $here "live_subtitle.py"))) {
    Write-Host "  [错误] 找不到 live_subtitle.py" -ForegroundColor Red
    Read-Host "按回车关闭"
    exit 1
}

$argv = @("live_subtitle.py", "--source", $Source, "--langs", $Langs, "--log", "live_log.txt")
if ($ShowDialog) { $argv += "--ask" }
$argv += $Extra

& $py @argv 2> live_err.txt

Write-Host ""
Write-Host "已退出。" -ForegroundColor Yellow
Write-Host "  日志 : live_log.txt" -ForegroundColor DarkGray
Write-Host "  错误 : live_err.txt" -ForegroundColor DarkGray
Write-Host ""
Read-Host "按回车关闭窗口"
