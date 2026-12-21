# -*- coding: utf-8 -*-
"""第一阶段引导：装 Python -> 建 venv -> 装依赖 -> 交给 bootstrap.py -> 启动。

为什么用 Python 而不是 shell 写这段：
    macOS 自带的是 bash 3.2（Apple 因为 GPLv3 一直没升到 4+），Linux 上更是
    什么 /bin/sh 都有。写 shell 就得照顾一堆方言，而实测只要出现一点 bash
    专有语法（最典型的是数组 `A+=(x)`），换个 shell 就报
    「未知的记号不能跟在标识符之后」这种完全看不出所以然的错。

    所以入口脚本只剩几行 POSIX sh（唯一的动作是找到 uv 并把控制权交给本文件），
    真正的逻辑全在这里 —— 跨平台，而且能在本机用测试验证。

入口脚本长这样：
    #!/bin/sh
    cd "$(dirname "$0")" || exit 1
    case "$(uname -m)" in
      arm64|aarch64) UV=./bin/uv-mac-arm64 ;;
      *)             UV=./bin/uv-mac-x64 ;;
    esac
    chmod +x "$UV" 2>/dev/null
    exec "$UV" run --python 3.12 --no-project tools/setup_env.py "$@"

`uv run` 会在需要时装好 Python —— 所以这台机器上可以完全没有 Python。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV_STAMP = os.path.join(ROOT, ".env_ready")
MODEL_STAMP = os.path.join(ROOT, ".bootstrap_done")

UV_CANDIDATES = {
    "darwin": {"arm64": "uv-mac-arm64", "x86_64": "uv-mac-x64"},
    "linux": {"x86_64": "uv-linux-x64", "aarch64": "uv-linux-x64"},
    "win32": {"AMD64": "uv-win-x64.exe", "x86_64": "uv-win-x64.exe"},
}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def rule(ch: str = "-", n: int = 66) -> None:
    say(ch * n)


def _utf8_stdout() -> None:
    for s in ("stdout", "stderr"):
        st = getattr(sys, s, None)
        if st is not None and hasattr(st, "reconfigure"):
            try:
                st.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def find_uv() -> str:
    """找到本平台自带的 uv 二进制。"""
    import platform
    plat = sys.platform
    machine = platform.machine()
    table = UV_CANDIDATES.get(plat) or {}
    name = table.get(machine)
    if name is None:
        # 兜底：按平台挑第一个
        if table:
            name = list(table.values())[0]
    path = os.path.join(ROOT, "bin", name) if name else ""
    if path and os.path.exists(path):
        try:
            os.chmod(path, 0o755)
        except OSError:
            pass
        return path
    # 再兜底：环境里有没有 uv
    from shutil import which
    found = which("uv")
    if found:
        return found
    say("  [!] 找不到 bin/ 下的 uv（%s/%s）—— 包可能没解压完整。" % (plat, machine))
    say("      也可以自己装一个：https://docs.astral.sh/uv/")
    return ""


def run(argv, env=None, quiet=False) -> int:
    e = dict(os.environ)
    if env:
        e.update(env)
    if quiet:
        return subprocess.call(argv, env=e)
    return subprocess.call(argv, env=e)


def ensure_python(uv: str) -> str:
    """让 uv 准备一个 Python 3.12，返回解释器路径。"""
    say("[1/3] 准备 Python 3.12 ...")
    t = time.time()

    def try_find():
        try:
            out = subprocess.run([uv, "python", "find", "3.12"],
                                 capture_output=True, text=True, timeout=120)
            if out.returncode == 0:
                p = (out.stdout or "").strip().split("\n")[0].strip()
                if p and os.path.exists(p):
                    return p
        except Exception:  # noqa: BLE001
            pass
        return ""

    py = try_find()
    if not py:
        # uv 默认从 GitHub 取 Python；连不上就换 npmmirror 镜像重试
        for env in (None, {"UV_PYTHON_INSTALL_MIRROR":
                           "https://registry.npmmirror.com/-/binary/"
                           "python-build-standalone"}):
            run([uv, "python", "install", "3.12"], env=env, quiet=True)
            py = try_find()
            if py:
                break
    if not py:
        say("  [!] Python 下载失败。检查网络后重新双击启动脚本。")
        return ""
    say("      完成：%s  （%.0f 秒）" % (py, time.time() - t))
    return py


def ensure_venv(uv: str, py: str) -> str:
    """建立虚拟环境，返回其中的 python 路径。"""
    say("[2/3] 建立运行环境 ...")
    vpy = os.path.join(ROOT, ".venv", "Scripts" if sys.platform == "win32"
                       else "bin",
                       "python.exe" if sys.platform == "win32" else "python")
    if os.path.exists(vpy):
        say("      已存在，跳过")
        return vpy
    rc = run([uv, "venv", "--python", py, os.path.join(ROOT, ".venv")], quiet=True)
    if rc != 0 or not os.path.exists(vpy):
        say("  [!] 创建 .venv 失败。")
        return ""
    say("      完成")
    return vpy


def pick_index() -> str:
    """挑一个能用的 pip 源。"""
    forced = os.environ.get("PIP_INDEX")
    if forced:
        return forced
    import socket
    try:
        socket.create_connection(("pypi.org", 443), timeout=2.5).close()
        return "https://pypi.org/simple"
    except OSError:
        return "https://pypi.tuna.tsinghua.edu.cn/simple"


def install_deps(uv: str, vpy: str) -> bool:
    say("[3/3] 安装依赖（约 1.3 GB，请耐心等）...")
    req = ("requirements.txt" if sys.platform == "win32"
           else "requirements-macos.txt")
    req_path = os.path.join(ROOT, req)
    if not os.path.exists(req_path):
        say("  [!] 找不到 %s" % req)
        return False
    index = pick_index()
    say("      依赖源: %s" % index)
    rc = run([uv, "pip", "install", "--python", vpy, "-r", req_path,
              "-i", index])
    if rc != 0:
        say("")
        say("  [!] 依赖安装失败。可以换个源重跑：")
        say("        PIP_INDEX=https://mirrors.cloud.tencent.com/pypi/simple \\")
        say("            ./启动字幕.command")
        return False
    say("      完成")
    return True


def already_ready(vpy: str) -> bool:
    """环境和模型都好了才算就绪。只看前者的话，模型下载失败时会被当成
    已完成直接跳过，然后应用启动时撞「VAD 模型不存在」。"""
    return (os.path.exists(vpy)
            and os.path.exists(ENV_STAMP)
            and os.path.exists(MODEL_STAMP))


def main() -> int:
    _utf8_stdout()
    os.chdir(ROOT)
    vpy = os.path.join(ROOT, ".venv", "Scripts" if sys.platform == "win32"
                       else "bin",
                       "python.exe" if sys.platform == "win32" else "python")

    if not already_ready(vpy):
        uv = find_uv()
        if not uv:
            return 1

        rule("=")
        say("  Yasno · 俄语实时双语字幕 —— 首次运行准备")
        say("")
        say("  这一步会自动完成：")
        say("    · 下载一个独立的 Python（不用你装，也不用管理员权限）")
        say("    · 建立运行环境并安装依赖")
        say("    · 下载识别与翻译模型")
        say("")
        say("  需要联网，合计约 2~3 GB。中断了直接重跑本文件，已下好的会跳过。")
        rule("=")
        say("")

        if not os.path.exists(vpy) or not os.path.exists(ENV_STAMP):
            py = ensure_python(uv)
            if not py:
                return 1
            vpy = ensure_venv(uv, py)
            if not vpy:
                return 1
            if not install_deps(uv, vpy):
                return 1
            with open(ENV_STAMP, "w", encoding="utf-8") as f:
                f.write("ok\n")
        else:
            say("  环境已就绪，只差模型，继续。")
            say("")

        say("  接下来下载模型 ...")
        say("")
        rc = subprocess.call([vpy, os.path.join(ROOT, "tools", "bootstrap.py")])
        if rc != 0:
            say("")
            say("  模型没全部准备好（多半是网络抖动）。")
            say("  直接再双击一次就会接着来。")
            return 1

    # 环境齐了，决定怎么启动并交给应用
    return launch(vpy)


def launch(vpy: str) -> int:
    """有虚拟声卡就实时抓，没有就先用样例演示。"""
    argv = sys.argv[1:]

    if argv and os.path.isfile(argv[0]):
        say("")
        say("  离线模式：按真实速度播放音频，识别/翻译/字幕窗与实时模式一致。")
        say("  音频: %s" % argv[0])
        say("")
        return subprocess.call(
            [vpy, "live_subtitle.py", "--file", argv[0], "--realtime"])

    # 看有没有虚拟声卡（list_audio_devices 会把它们标出来）
    try:
        out = subprocess.run([vpy, "live_subtitle.py", "--list-audio-devices"],
                             capture_output=True, text=True, timeout=120)
        devlist = (out.stdout or "") + (out.stderr or "")
    except Exception:  # noqa: BLE001
        devlist = ""
    has_virt = "像虚拟声卡" in devlist

    say("")
    if has_virt:
        say("  [检测] 已经找到虚拟声卡，跳过安装。")
    else:
        say("  [检测] 没找到虚拟声卡。")
        for line in devlist.split("\n")[1:10]:
            if line.strip():
                say("         " + line.strip())

    if sys.platform == "darwin":
        # macOS：没虚拟声卡就引导装 BlackHole（会弹系统密码框）
        if not has_virt and (not argv or argv[0] != "--mic"):
            say("")
            say("  接下来尝试准备 BlackHole")
            say("  （若已装过会自动跳过，不会让你重复输密码）")
            say("")
            subprocess.call([vpy, os.path.join("tools", "macos_audio_setup.py"),
                             "fix"], cwd=ROOT)
            try:
                out = subprocess.run(
                    [vpy, "live_subtitle.py", "--list-audio-devices"],
                    capture_output=True, text=True, timeout=120)
                has_virt = "像虚拟声卡" in ((out.stdout or "") + (out.stderr or ""))
            except Exception:  # noqa: BLE001
                pass

    say("")
    rule("=")
    if has_virt:
        say("  实时模式：抓系统声音")
        rule("=")
        say("")
        return subprocess.call([vpy, "live_subtitle.py", "--source", "loopback",
                                "--langs", "zh,en,ru", "--log", "live_log.txt",
                                "--ask"])

    if argv and argv[0] == "--mic":
        rule("=")
        say("  实时模式：抓麦克风")
        rule("=")
        say("")
        return subprocess.call([vpy, "live_subtitle.py", "--source", "mic",
                                "--langs", "zh,en,ru", "--log", "live_log.txt",
                                "--ask"])

    say("  暂时只能抓麦克风 —— 上面若给了安装步骤，做完再双击一次即可")
    say("")
    say("  现在先用 sampleaudio 里的样例演示一遍效果。")
    rule("=")
    say("")
    for c in ("sampleaudio/mixed.wav", "sampleaudio/zh.wav",
              "sampleaudio/en.wav"):
        p = os.path.join(ROOT, c)
        if os.path.exists(p):
            return subprocess.call(
                [vpy, "live_subtitle.py", "--file", p, "--realtime"])
    say("  没找到样例音频。用法：./启动字幕.command 你的音频.mp3")
    return 1


if __name__ == "__main__":
    sys.exit(main())
