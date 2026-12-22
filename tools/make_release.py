# -*- coding: utf-8 -*-
"""按平台打发布包。

为什么不再出一个"全平台合体包"：
    里面同时有 启动字幕.bat / .command / .sh / 一堆 .ps1，一个不懂技术的人
    根本分不清该双击哪个 —— 实测就有人去点 .ps1（macOS 上打不开，因为
    那需要 PowerShell）。按平台分开，包里**只有该平台能用的东西**，
    想点错都难。

用法：
    python tools/make_release.py            # 两个平台都打
    python tools/make_release.py macos
    python tools/make_release.py windows
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.dirname(ROOT)
PKG = "yasnosub"  # 发行包文件名前缀 / 解压后的根目录名

# ---------------------------------------------------------------- 文件划分

# 只有 Windows 用得到的
WIN_ONLY = {
    "启动字幕.bat",
    "bootstrap_env.ps1",
    "run_live.ps1",
    "安装环境.ps1",
    "创建桌面快捷方式.ps1",
    "requirements.txt",              # Windows 依赖清单（含 pyaudiowpatch）
    "bin/uv-win-x64.exe",
}

# 只有 macOS / Linux 用得到的
MAC_ONLY = {
    "启动字幕.command",
    "启动字幕.sh",
    "run-macos.sh",
    "install-macos.sh",
    "requirements-macos.txt",
    "bin/uv-mac-arm64",
    "bin/uv-mac-x64",
    "bin/uv-linux-x64",
    "tools/macos_audio_setup.py",
}

# 需要 Unix 执行位的文件。
# ⚠️ zipfile.write() 在 Windows 上取不到执行位 —— 不显式写的话，
#   .command / .sh 到 macOS 上就不可执行，双击直接报错。
NEED_EXEC = {
    "启动字幕.command",
    "启动字幕.sh",
    "run-macos.sh",
    "install-macos.sh",
    "bin/uv-mac-arm64",
    "bin/uv-mac-x64",
    "bin/uv-linux-x64",
}

FIRST_READ = {
    "windows": """Windows 版 —— 怎么用
============================================================
1. 把整个文件夹解压到桌面或「文档」里。
   （别放在微信/QQ 的临时目录里，那些地方会被自动清理）

2. 双击   启动字幕.bat

3. 第一次运行会自动准备环境并下载模型，约 2~3 GB，等几分钟。
   中途断了就**再双击一次**，已经下好的部分会跳过、接着来。

不用你装任何东西 —— 不需要 Python、不需要管理员权限。

------------------------------------------------------------
退出：在悬浮字幕窗上点右键，或按 Esc。
字号/颜色不满意：右键有外观设置。
------------------------------------------------------------
出问题就把那个黑色窗口里的文字截图发回来。
（提示：看到 OK 就是成功；中间的黄色文字多半只是警告）
""",
    "macos": """macOS 版 —— 怎么用
============================================================
1. 把整个文件夹解压到桌面或「文档」里。
   （别放在微信/QQ 的临时目录里，那些地方会被自动清理）

   ⚠️ 建议用 tar.gz 那个包（yasnosub-macos.tar.gz）：
      双击就能解压，权限会保留。
      如果用 zip 那个解压后双击报「无法执行 因为没有正确的访问权限」，
      见下面「万一双击没反应」。

2. 双击  启动字幕.command

   注意是 .command，不是 .sh 也不是 .ps1。
   （macOS 上 .sh 不能双击；.ps1 是 Windows 专用的，这里没有）

3. 第一次运行会自动准备环境并下载模型，约 2~3 GB，等几分钟。
   中途断了就**再双击一次**，已经下好的部分会跳过、接着来。

不用你装任何东西 —— 不需要 Python、不需要 Homebrew、不要管理员权限。

------------------------------------------------------------
万一双击 启动字幕.command 报「无法执行 因为没有正确的访问权限」
   说明解压时把执行权限弄丢了（换个解压工具常见）。两个办法：

   办法一（推荐）：改用 tar.gz 那个包重新解压一次。

   办法二：打开「终端」（Command+空格，输入 Terminal，回车），
           依次粘这三行，每行回车：

               cd ~/Desktop/yasnosub
               chmod +x 启动字幕.command
               ./启动字幕.command

           （第一行的路径按你实际解压的位置改）

------------------------------------------------------------
想抓「会议里的声音」（而不只是麦克风）：
   第一次启动时会自动帮你装一个叫 BlackHole 的小驱动，
   会弹一个**系统密码框**（装驱动必须管理员权限），输入开机密码即可。
   装完屏幕上会告诉你最后几步怎么点，照着做就行。

   如果做完之后听不到声音：系统设置 → 声音 → 输出，选回你原来的设备，
   不会弄坏任何东西。

------------------------------------------------------------
退出：在悬浮字幕窗上点右键，或按 Esc。
字号/颜色不满意：右键有外观设置。
------------------------------------------------------------
出问题就把终端窗口里的文字截图发回来。
（提示：看到 OK 就是成功；带 [W:] 的都是警告，不是错误）
""",
}


def build_targz(files: list[str], dest: str) -> None:
    """给 macOS 用的 tar.gz。

    **为什么不用 zip：** zip 里虽然能写 Unix 权限位（external_attr），
    但 macOS 自带的解压工具 Archive Utility 对**第三方生成的 zip**
    经常不认那个位 —— 结果 .command 解出来没有执行位，双击就报
    「无法执行 因为没有正确的访问权限」。用户就是这么撞上的。

    tar 原生带权限信息，Archive Utility 解压时会保留，所以这条路稳。
    目录条目也显式写进去（有些解压器不会自己补中间目录）。
    """
    import tarfile
    import time

    dirs = set()
    for f in files:
        parts = f.split("/")[:-1]
        for i in range(len(parts)):
            dirs.add("/".join(parts[:i + 1]))

    now = int(time.time())
    with tarfile.open(dest, "w:gz") as t:
        root = tarfile.TarInfo(PKG)
        root.type, root.mode, root.mtime = tarfile.DIRTYPE, 0o755, now
        t.addfile(root)
        for d in sorted(dirs):
            ti = tarfile.TarInfo(PKG + "/" + d)
            ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, now
            t.addfile(ti)
        for f in files:
            path = os.path.join(ROOT, f.replace("/", os.sep))
            if not os.path.exists(path):
                continue
            ti = tarfile.TarInfo(PKG + "/" + f)
            ti.size = os.path.getsize(path)
            ti.mtime = now
            ti.mode = 0o755 if f in NEED_EXEC else 0o644
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            with open(path, "rb") as src:
                t.addfile(ti, src)
        # 先看我.txt
        data = FIRST_READ["macos"].encode("utf-8")
        ti = tarfile.TarInfo(PKG + "/先看我.txt")
        ti.size, ti.mode, ti.mtime = len(data), 0o644, now
        import io as _io
        t.addfile(ti, _io.BytesIO(data))


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files"],
                         cwd=ROOT, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
    return [f for f in (out.stdout or "").split("\n") if f.strip()]


def build(platform: str) -> str:
    if platform == "windows":
        drop = MAC_ONLY
        prefix = PKG + "-windows"
    else:
        drop = WIN_ONLY
        prefix = PKG + "-macos"

    # 仓库里同时存了两套平台的「先看我」文档和一个入口索引；
    # 发行包里的 先看我.txt 由 FIRST_READ 现场生成，这三份都不进包
    # （否则会出现同名重复条目，且包里混进另一个平台的说明）。
    docs = {"先看我.txt", "先看我-Windows.txt", "先看我-macOS.txt"}

    # 开发用文件不进发行包：单元测试、语料库抓取脚本与缓存目录
    dev_prefixes = ("corpus/tests/", "yasno_reader/tests/")

    files = [
        f for f in tracked_files()
        if f not in drop and f not in docs
        and not f.startswith(dev_prefixes)
        and not f.startswith("corpus/dist/")
        and not f.startswith("corpus/sources/")
    ]
    dest = os.path.join(OUT_DIR, prefix + ".zip")
    if os.path.exists(dest):
        os.remove(dest)

    total = 0
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            path = os.path.join(ROOT, f.replace("/", os.sep))
            if not os.path.exists(path):
                continue
            arc = PKG + "/" + f
            if f in NEED_EXEC:
                # 显式写执行位（0o100755 = 普通文件 + rwxr-xr-x）
                zi = zipfile.ZipInfo.from_file(path, arc)
                # ⚠️ from_file 在 Windows 上把「版本来源」写成 0（MS-DOS/FAT）。
                #   解压器只在来源为 UNIX(3) 时才认 external_attr 里的权限位，
                #   所以不钉死它，上面那行 external_attr 等于白写。
                zi.create_system = 3
                zi.external_attr = 0o100755 << 16
                zi.compress_type = zipfile.ZIP_DEFLATED
                with open(path, "rb") as src, z.open(zi, "w") as dst:
                    dst.write(src.read())
            else:
                z.write(path, arc)
            total += os.path.getsize(path)
        # 先看我.txt 放在最外层文件夹里，解压后第一眼就能看到
        zi = zipfile.ZipInfo(PKG + "/先看我.txt")
        zi.external_attr = 0o100644 << 16
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, FIRST_READ[platform].encode("utf-8"))

    # macOS 额外出一个 tar.gz —— zip 的权限位 macOS 常常不认，见 build_targz
    if platform == "macos":
        tgz = os.path.join(OUT_DIR, prefix + ".tar.gz")
        if os.path.exists(tgz):
            os.remove(tgz)
        build_targz(files, tgz)
    return dest


def main() -> int:
    want = sys.argv[1] if len(sys.argv) > 1 else "all"
    plats = ["windows", "macos"] if want == "all" else [want]
    for p in plats:
        if p not in ("windows", "macos"):
            print("未知平台:", p)
            return 1
        dest = build(p)
        note = os.path.splitext(dest)[0] + ".zip"
        with zipfile.ZipFile(note) as z:
            n = len(z.namelist())
        print("%-10s -> %s   %d 条目  %.1f MB"
              % (p, dest, n, os.path.getsize(dest) / 1048576))
    return 0


if __name__ == "__main__":
    sys.exit(main())
