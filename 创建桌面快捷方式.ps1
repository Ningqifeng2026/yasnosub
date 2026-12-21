# ============================================================================
#  在桌面创建一个「中英俄实时字幕」快捷方式
#  用法：右键本文件 → 「使用 PowerShell 运行」
# ============================================================================

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$target = Join-Path $here "启动字幕.bat"
if (-not (Test-Path $target)) {
    Write-Host "  找不到 启动字幕.bat，请确认本脚本放在程序目录内。" -ForegroundColor Red
    Read-Host "按回车退出"; exit 1
}

$desktop = [Environment]::GetFolderPath('Desktop')
$lnkPath = Join-Path $desktop "中英俄实时字幕.lnk"

$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut($lnkPath)
$lnk.TargetPath = $target
$lnk.WorkingDirectory = $here
$lnk.Description = "中英俄实时双语字幕（本地运行，纯 CPU）"
# 用系统自带的一个「对话/字幕」风格的图标，没有则用默认
$lnk.IconLocation = "$env:SystemRoot\System32\imageres.dll, 262"
$lnk.Save()

Write-Host ""
Write-Host "  已创建快捷方式：" -ForegroundColor Green
Write-Host "    $lnkPath" -ForegroundColor Green
Write-Host ""
Write-Host "  双击桌面图标即可启动。" -ForegroundColor DarkGray
Write-Host ""
Read-Host "按回车关闭"
