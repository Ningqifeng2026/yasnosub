# -*- coding: utf-8 -*-
"""macOS 音频环境助手：让"没有任何技术背景"的人也能一次点好。

为什么是"下载安装"而不是"打包内置"：
    BlackHole 的许可证写着 —— 源代码是 GPL-3.0，但 **由 Existential Audio
    官方发布的编译好的安装包是 "Copyright ... All rights reserved"**，而且
    明确禁止第三方在未获书面许可时使用其名称、logo、品牌进行分发。
    所以把官方 pkg 打进我们的发行包里是不合规的。
    改成首次运行时替他下载安装：是他自己机器上下自己用的软件，不构成我们转发。

可以自动完成的部分：
    1. 判断 BlackHole 装没装（看系统里有没有那个输入设备 / HAL 插件）
    2. 没有就下载官方 pkg（用**官方公布的 SHA256** 校验）并用系统原生的
       管理员密码弹窗安装 —— 不需要他开终端、不需要他懂 sudo
    3. 重启 coreaudiod 让驱动生效
    4. 再检查一遍，并把剩下需要他点的地方讲成人话

用法（由 启动字幕.command 自动调用，也可手动跑）：
    python tools/macos_audio_setup.py check
    python tools/macos_audio_setup.py install
    python tools/macos_audio_setup.py fix        # check -> 需要就 install -> 再 check
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import urllib.request

# 本文件在 tools/ 下，直接跑的话 sys.path[0] 是 tools/，
# import live_subtitle 会找不到 —— 把项目根目录补进去。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 官方发布的地址与校验值（取自 Homebrew cask 的权威记录，与官网一致）
PKG_URL = "https://existential.audio/downloads/BlackHole2ch-0.7.1.pkg"
PKG_SHA256 = "57b540f27a3e29c37e310e01bee0fdfab76733087e47f997ef9dccf851400dcf"
PKG_SIZE = 103021

HAL_PLUGIN = "/Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver"
HINTS = ("blackhole",)


def say(m=""):
    print(m, flush=True)


def rule():
    say("-" * 66)


def _reconfigure():
    for s in ("stdout", "stderr"):
        st = getattr(sys, s, None)
        if st is not None and hasattr(st, "reconfigure"):
            try:
                st.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


# ---------------------------------------------------------------- 检查

def virtual_devices():
    """系统里现有哪些"像虚拟声卡"的输入设备。"""
    try:
        import sounddevice as sd
        import live_subtitle as ls
    except Exception:
        return None
    out = []
    try:
        for i, d in enumerate(sd.query_devices()):
            if int(d.get("max_input_channels") or 0) <= 0:
                continue
            low = str(d["name"]).lower()
            if any(h in low for h in getattr(ls, "_VIRTUAL_HINTS", HINTS)):
                out.append((i, str(d["name"])))
    except Exception:
        return None
    return out


def blackhole_installed() -> bool:
    return os.path.exists(HAL_PLUGIN)


def has_blackhole_device(devs) -> bool:
    return bool(devs) and any("blackhole" in n.lower() for _, n in devs)


def default_output_name() -> str:
    """当前系统默认输出设备的名字。"""
    try:
        import sounddevice as sd
        return str(sd.query_devices(kind="output")["name"])
    except Exception:  # noqa: BLE001
        return ""


def output_warning() -> str:
    """检查一个最容易踩的坑：把系统输出**直接**选成 BlackHole。

    BlackHole 是虚拟声卡，作用是"把声音喂给程序"，它自己不出声。
    所以直接选它 = 自己什么都听不见。必须用**多输出设备**
    （扬声器 + BlackHole 都勾上），声音才会复制一份给扬声器。

    这个状态本身没有任何损坏，改一下输出设备就回来了 —— 但用户不知道，
    会以为装坏了。所以检测到就直说。
    """
    name = default_output_name()
    if not name:
        return ""
    low = name.lower()
    if "blackhole" in low:
        return (
            "  ⚠️ 你把「系统输出」直接选成了 BlackHole —— 所以你自己听不到声音。\n"
            "     BlackHole 是虚拟声卡，只负责把声音喂给程序，它自己不出声。\n"
            "\n"
            "     要同时「听得到」和「程序抓得到」，得用**多输出设备**\n"
            "     （把 扬声器 和 BlackHole 2ch 都勾上），然后输出选那个。\n"
            "\n"
            "     急着恢复声音：系统设置 → 声音 → 输出，先选回你的扬声器。\n"
        )
    if "多输出" in name or "multi-output" in low or "multi output" in low:
        return "  ✓ 当前输出是多输出设备 —— 你听得到，程序也抓得到。\n"
    return ""


def cmd_check() -> int:
    rule()
    say("  macOS 音频环境检查")
    rule()
    say("")
    say("  BlackHole 驱动文件 : %s" % ("已安装 ✅" if blackhole_installed()
                                     else "未安装 ❌"))
    devs = virtual_devices()
    if devs is None:
        say("  输入设备列表       : 取不到（sounddevice 或本项目模块不可用）")
    else:
        if devs:
            say("  虚拟声卡           : 找到了 ✅")
            for i, n in devs:
                say("      [%d] %s" % (i, n))
        else:
            say("  虚拟声卡           : 没找到 ❌")
    out = default_output_name()
    if out:
        say("  系统输出设备       : %s" % out)
    warn = output_warning()
    if warn:
        say("")
        say(warn)
    say("")
    return 0


# ---------------------------------------------------------------- 安装

def download(dest: str) -> bool:
    say("  正在下载 BlackHole（约 100 KB，官方源）…")
    say("    %s" % PKG_URL)
    try:
        req = urllib.request.Request(
            PKG_URL,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            while True:
                b = r.read(1 << 16)
                if not b:
                    break
                f.write(b)
    except Exception as exc:  # noqa: BLE001
        say("  [!] 下载失败：%s: %s" % (type(exc).__name__, str(exc)[:90]))
        return False

    got = os.path.getsize(dest)
    digest = hashlib.sha256(open(dest, "rb").read()).hexdigest()
    say("    大小 %d 字节（应为 %d）" % (got, PKG_SIZE))
    say("    SHA256 %s…" % digest[:16])
    if digest.lower() != PKG_SHA256:
        say("  [!] 校验不通过 —— 文件可能被篡改或下载不完整，已放弃安装。")
        return False
    say("    校验通过 ✅")
    return True


def _install_script(path: str) -> str:
    """生成喂给 osascript 的 AppleScript。

    这里有两层引号/转义，必须分开想清楚：

      第一层（shell）：给 installer 的路径要加引号防空格，
                       路径里若本身有 " 或 \\ 要先在 shell 层转义。
      第二层（AppleScript）：上面整条 shell 命令要嵌进 AppleScript 的
                       字符串字面量，里面的 " 和 \\ 还要再转义一次。

    我第一版把第一层的引号直接塞进字面量，结果字符串被提前截断，
    osascript 报「92:105：syntax error：未知的记号不能跟在标识符之后」——
    完全看不出跟引号有关。已加测试钉住（tools/_test_applescript.py）。
    """
    shell_path = path.replace("\\", "\\\\").replace('"', '\\"')
    content = '/usr/sbin/installer -pkg "%s" -target /' % shell_path
    return ('do shell script "%s" with administrator privileges'
            % _as_escaped(content))


def install_pkg(path: str) -> bool:
    """用 macOS 原生的管理员密码弹窗安装 —— 不让用户碰终端。"""
    say("  正在安装（会弹出系统密码框，输入你的开机密码即可）…")
    script = _install_script(path)
    try:
        r = subprocess.run(["osascript", "-e", script],
                           capture_output=True, text=True, timeout=600)
    except Exception as exc:  # noqa: BLE001
        say("  [!] 调不起安装界面：%s" % str(exc)[:90])
        return False
    if r.returncode != 0:
        msg = (r.stderr or "").strip()[:150]
        if "User canceled" in msg or "-128" in msg:
            say("  已取消。不装也能用，只是抓不到系统声音（只能抓麦克风）。")
        else:
            say("  [!] 安装未成功：%s" % msg)
        return False
    say("    安装完成 ✅")
    return True


def _as_escaped(p: str) -> str:
    """转义成 **AppleScript 字符串字面量内部**能用的形式。

    注意这不是给 shell 加引号 —— 加引号是外层的事（见 install_pkg）。
    这里是：反斜杠要写成 \\\\，双引号要写成 \\"。
    """
    return p.replace("\\", "\\\\").replace('"', '\\"')


def reload_coreaudio() -> None:
    say("  重启系统音频服务以加载驱动 …")
    script = ('do shell script "/usr/bin/killall coreaudiod" '
              'with administrator privileges')
    try:
        subprocess.run(["osascript", "-e", script],
                       capture_output=True, text=True, timeout=120)
        say("    完成")
    except Exception:
        say("    （跳过；不重启的话重启一次电脑也一样）")


def cmd_install() -> int:
    rule()
    say("  macOS 抓系统声音需要先装一个虚拟声卡：BlackHole")
    rule()
    say("")
    say("  为什么要装：macOS 不像 Windows 那样有系统级的回环接口，")
    say("  要抓会议里别人说话的声音，必须先把系统声音变成一个")
    say("  「普通输入设备」。BlackHole 就是干这个的，免费、开源。")
    say("")
    say("  下面由脚本替你下载并安装（官方源 + 官方公布的 SHA256 校验），")
    say("  安装时会弹一个系统密码框 —— 那是 macOS 要求的，")
    say("  装驱动必须管理员权限。")
    say("")

    if blackhole_installed():
        say("  已经从系统里看到 BlackHole 驱动文件（%s），" % HAL_PLUGIN)
        say("  **跳过安装** —— 所以你不会看到密码框。这是正常的。")
        say("  如果系统里还是找不到它的输入设备，重启一次电脑即可。")
        return 0

    tmp = os.path.join(tempfile.gettempdir(), "BlackHole2ch.pkg")
    if not download(tmp):
        say("")
        say("  也可以自己装，三步：")
        say("    1. 打开 https://existential.audio/blackhole/")
        say("    2. 下载 BlackHole 2ch 的安装包，双击装完")
        say("    3. 回来再双击一次启动脚本")
        return 1

    if not install_pkg(tmp):
        return 1
    reload_coreaudio()
    return 0


# ---------------------------------------------------------------- 后续引导

def print_next_steps() -> None:
    devs = virtual_devices()
    say("")
    rule()
    if has_blackhole_device(devs):
        say("  BlackHole 已就绪 ✅")
        rule()
        say("")
        say("  还差最后一步（只做一次）：让「你听到的」和「程序听到的」")
        say("  是同一个声音。macOS 需要建一个「多输出设备」：")
        say("")
        say("    1. 按 Command + 空格，输入「音频 MIDI 设置」，回车")
        say("    2. 点左下角的 + 号，选「创建多输出设备」")
        say("    3. 右边会出现一个叫「多输出设备」的新设备")
        say("    4. 在它的设备列表里，把这两个都打勾：")
        say("         · BlackHole 2ch")
        say("         · 你平时出声的那个（如「MacBook Pro 扬声器」）")
        say("    5. 右键那个「多输出设备」→ 选「将此设备用作系统输出」")
        say("       （或者：系统设置 → 声音 → 输出 → 选「多输出设备」）")
        say("")
        say("  做完之后再双击一次启动脚本，就会自动切到实时模式。")
        say("")
        say("  提示：如果做完之后听不到声音，回到「声音 → 输出」")
        say("  选回你原来的设备即可，不会弄坏任何东西。")
    else:
        say("  还没检测到 BlackHole 输入设备")
        rule()
        say("")
        say("  如果刚刚装了，重启一次电脑通常就好了。")
        say("  然后重新双击启动脚本。")
    say("")


def cmd_fix() -> int:
    # 先把"检测到什么"打出来 —— 否则用户只会看到"什么都没发生"，
    # 完全分不清是"已经装好了所以跳过"还是"脚本压根没走到这里"。
    inst = blackhole_installed()
    devs = virtual_devices()
    dev_txt = "取不到" if devs is None else (
        "、".join(n for _, n in devs) if devs else "无")
    say("")
    say("  ── 音频环境检测 ──────────────────────────────")
    say("  BlackHole 驱动 : %s" % ("已安装" if inst else "未安装"))
    say("  虚拟声卡设备   : %s" % dev_txt)
    say("  ─────────────────────────────────────────────")
    say("")

    if not inst and not has_blackhole_device(devs):
        rc = cmd_install()
        if rc != 0:
            print_next_steps()
            return rc
    elif inst and not has_blackhole_device(devs):
        say("  驱动文件在，但系统还没把它当成输入设备 —— 通常重启一次就好了。")
        say("  这次不重复安装（重复装也会让你再输一遍密码）。")
    else:
        say("  BlackHole 已经就绪，不需要安装。")
    print_next_steps()
    return 0


def main() -> int:
    _reconfigure()
    ap = argparse.ArgumentParser(description="macOS 音频环境助手")
    ap.add_argument("cmd", choices=["check", "install", "fix"], nargs="?",
                    default="check")
    a = ap.parse_args()
    # 平台判断放在解析参数之后，这样 --help 在别的系统上也能看
    if sys.platform != "darwin":
        say("这个脚本只在 macOS 上有意义（当前平台：%s）。" % sys.platform)
        return 0
    return {"check": cmd_check, "install": cmd_install, "fix": cmd_fix}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
