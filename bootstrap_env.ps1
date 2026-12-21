# Yasno · 俄语实时双语字幕 —— 环境引导（Windows）
#
# 由 启动字幕.bat 调用。这一步必须在「机器上还没有 Python」的前提下工作，
# 所以只能用包里自带的 uv 二进制：
#     bin\uv-win-x64.exe
# uv 是一个独立单文件可执行程序，**不依赖系统装了任何东西**，
# 而且它能自己下载一个 Python 出来。所以用户不需要去 python.org 下载、
# 不需要管理员权限、也不需要先装好任何环境。
#
# 整体顺序：
#     装 Python 3.12 -> 建 .venv -> 装依赖 -> 交给 tools\bootstrap.py 下模型
#
# 设计要点：
#   · 可重复运行：已经装好的跳过，中断了重跑接着来
#   · 失败要说人话，不要甩一屏红的让人不知所措
#   · 全程显示进度 —— 首次要下 2~3 GB，没进度会让人以为死机了

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Say([string]$m) { Write-Host $m }
function Rule { Write-Host ("-" * 66) }

$uvName = "uv-win-x64.exe"
$uv = Join-Path $root "bin\$uvName"
$vp = ".venv\Scripts\python.exe"
$stamp = ".env_ready"
$stampModels = ".bootstrap_done"

# ---------------------------------------------------------------- 已就绪
# 必须**两个**标记都在才算完：.env_ready 只表示依赖装好了，
# .bootstrap_done 才表示模型也下好了。只看前者的话，模型下载失败
# （但依赖装成了）时会被当成已完成直接跳过，然后启动应用时撞
# "VAD 模型不存在"的 traceback。
if ((Test-Path $vp) -and (Test-Path $stamp) -and (Test-Path $stampModels)) {
    exit 0
}

Rule
Say "  Yasno · 俄语实时双语字幕 —— 首次运行准备"
Say ""
Say "  这一步会自动完成："
Say "    · 下载一个独立的 Python（不用你去装，也不用管理员权限）"
Say "    · 建立运行环境并安装依赖"
Say "    · 下载识别与翻译模型"
Say ""
Say "  需要联网，合计约 2~3 GB。中断了直接重跑本窗口，已下好的会跳过。"
Rule
Say ""

if (-not (Test-Path $uv)) {
    Say "  [!] 找不到 $uvName"
    Say "      包可能没解压完整，请重新解压一次。"
    Read-Host "按回车退出"
    exit 1
}

# ---------------------------------------------------------------- 选源
# 网络各处分区不同：国内直连 pypi.org 慢，海外走清华镜像也慢。
# 谁通用谁。也可以自己设 PIP_INDEX 强制指定。
$index = $env:PIP_INDEX
if (-not $index) {
    $probe = Test-NetConnection -ComputerName "pypi.org" -Port 443 `
             -InformationLevel Quiet -WarningAction SilentlyContinue
    if ($probe) { $index = "https://pypi.org/simple" }
    else        { $index = "https://pypi.tuna.tsinghua.edu.cn/simple" }
}
Say "  依赖源: $index"
Say ""

# ---------------------------------------------------------------- 1. Python
Say "[1/3] 准备 Python 3.12 ..."
$t = Get-Date
$py = $null
try {
    & $uv python install 3.12
    if ($LASTEXITCODE -eq 0) {
        $py = (& $uv python find 3.12 2>$null | Select-Object -First 1)
        if ($py) { $py = $py.Trim() }
    }
} catch { $py = $null }

if (-not $py -or -not (Test-Path $py)) {
    # uv 默认从 GitHub 取 Python。网络到不了 GitHub 时换 npmmirror 镜像重试。
    Say "      直连没成功，改用国内镜像重试 ..."
    $env:UV_PYTHON_INSTALL_MIRROR = `
        "https://registry.npmmirror.com/-/binary/python-build-standalone"
    & $uv python install 3.12
    $py = (& $uv python find 3.12 2>$null | Select-Object -First 1)
    if ($py) { $py = $py.Trim() }
}

if (-not $py -or -not (Test-Path $py)) {
    Say ""
    Say "  [!] Python 下载失败。请检查网络后重新双击 启动字幕.bat。"
    Read-Host "按回车退出"
    exit 1
}
Say "      完成：$py  （用时 $([int]((Get-Date) - $t).TotalSeconds) 秒）"
Say ""

# ---------------------------------------------------------------- 2. venv
Say "[2/3] 建立运行环境 ..."
if (-not (Test-Path $vp)) {
    & $uv venv --python "$py" .venv
    if ($LASTEXITCODE -ne 0) {
        Say "  [!] 创建 .venv 失败。"
        Read-Host "按回车退出"
        exit 1
    }
}
Say "      完成"
Say ""

# ---------------------------------------------------------------- 3. 依赖
Say "[3/3] 安装依赖（约 1.3 GB，请耐心等）..."
& $uv pip install --python "$vp" -r requirements.txt -i $index
if ($LASTEXITCODE -ne 0) {
    Say ""
    Say "  [!] 依赖安装失败。可尝试换源后重跑："
    Say "        `$env:PIP_INDEX='https://mirrors.cloud.tencent.com/pypi/simple'"
    Say "        然后重新双击 启动字幕.bat"
    Read-Host "按回车退出"
    exit 1
}
Say "      完成"
Say ""

New-Item -ItemType File -Path $stamp -Force | Out-Null
Say "  环境就绪。接下来下载模型 ..."
Say ""

& $vp "tools\bootstrap.py"
if ($LASTEXITCODE -ne 0) {
    Read-Host "模型准备没完全成功，按回车退出（下次启动会接着来）"
    exit 1
}
exit 0
