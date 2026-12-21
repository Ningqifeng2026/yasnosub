# -*- coding: utf-8 -*-
"""首次运行引导（第二阶段）：下载模型 → 生成示例音频 → 自检。

为什么分两个阶段？
    第一阶段要装 Python 本身，那时候这台机器上**还没有 Python 可用**，
    所以只能在启动脚本（.bat / .command / .sh）里用自带的 uv 二进制完成：
        装 Python → 建 venv → 装依赖
    等到这个文件跑起来的时候，Python 和依赖都已经就位了。

    ┌─ 启动字幕.bat / 启动字幕.command
    │     └─ bin/uv-*        （自带二进制，不需要系统有 Python）
    │          装 Python → 建 .venv → 装依赖
    └─ .venv/bin/python tools/bootstrap.py     ← 这个文件
          └─ 下模型 → 生成样例 → 自检 → 启动 live_subtitle.py

设计上要满足三条：
  1. **可重复运行**：已经下好的东西跳过，中断了重跑能接着来（约 3GB，断了很痛）
  2. **进度可见**：首次要跑十几分钟，必须让人看得出在动 —— 否则像死机
  3. **失败要说人话**：告诉用户发生了什么、下一步怎么办，不要甩 traceback
"""

from __future__ import annotations

import argparse
import io
import os
import socket
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
DONE = os.path.join(ROOT, ".bootstrap_done")

# --- 降噪 ---
# 这些必须在**任何 HuggingFace / onnxruntime 相关 import 之前**设好。
# 1) onnxruntime 默认会把 W 级刷屏打出来，最典型的是
#      [W:onnxruntime:, coreml_execution_provider.cc] CoreMLExecutionProvider::
#      GetCapability, number of partitions supported by CoreML: 257 ...
#    它只是"加载时评估"，不是出错，但一屏 W 看起来就像崩了。
# 2) HF 的 Xet 后端会打 "Reconstruction complete" 之类，容易和失败混淆。
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")     # 3 = 只报 ERROR
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

HF_ENDPOINTS = (("https://huggingface.co", "huggingface.co"),
                ("https://hf-mirror.com", "hf-mirror.com"))

# 直接下载的文件：(相对路径, 大小下限, HF 仓库路径)
FILES = [
    ("models/vad/silero_vad.onnx", 100_000,
     "istupakov/silero-vad-onnx/resolve/main/silero_vad.onnx"),
    ("models/sensevoice/model.int8.onnx", 100_000_000,
     "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
     "/resolve/main/model.int8.onnx"),
    ("models/sensevoice/tokens.txt", 1_000,
     "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
     "/resolve/main/tokens.txt"),
]

HF_REPOS = [
    ("Systran/faster-whisper-tiny", "语种识别 + 兜底识别", 75),
    ("Systran/faster-whisper-small", "通用语种识别", 480),
    ("utrobinmv/t5_translate_en_ru_zh_small_1024", "英/俄 → 中 翻译", 340),
    ("Helsinki-NLP/opus-mt-tr-en", "土耳其语中转", 300),
]

CHECKS = ["numpy", "soundfile", "sherpa_onnx", "onnxruntime",
          "faster_whisper", "onnx_asr", "transformers", "torch", "zhconv"]


# ---------------------------------------------------------------- 输出

def _utf8_stdout() -> None:
    """Windows 控制台默认 GBK，不重设的话所有中文都是乱码。"""
    for stream in ("stdout", "stderr"):
        s = getattr(sys, stream, None)
        if s is not None and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def say(msg: str = "") -> None:
    print(msg, flush=True)


def rule(ch: str = "─", n: int = 66) -> None:
    say(ch * n)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return "%.1f %s" % (n, unit) if unit != "B" else "%d B" % n
        n /= 1024.0
    return "%.1f GB" % n


def bar(done: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return "?" * width
    k = max(0.0, min(1.0, done / total))
    full = int(k * width)
    return "█" * full + "░" * (width - full)


# ---------------------------------------------------------------- 网络

def probe_endpoint(explicit: str | None) -> str:
    """挑一个能连上的 HF 源。显式指定就不探测。"""
    if explicit:
        return explicit.rstrip("/")
    for url, host in HF_ENDPOINTS:
        try:
            socket.create_connection((host, 443), timeout=2.5).close()
            return url
        except OSError:
            continue
    return HF_ENDPOINTS[0][0]


def fetch(url: str, dest: str, min_bytes: int, label: str) -> bool:
    """流式下载到 .part，校验大小，再改名。

    直接写目标路径的话，中途失败会留个半截文件，下次跑看到「已存在」就跳过，
    然后拿着残缺的 onnx 抛一个完全看不出原因的错。
    """
    full = os.path.join(ROOT, dest)
    if os.path.exists(full) and os.path.getsize(full) >= min_bytes:
        say("   %-34s 已存在，跳过" % label)
        return True

    os.makedirs(os.path.dirname(full), exist_ok=True)
    tmp = full + ".part"
    got = 0
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "yasnosub"})
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            last = 0.0
            while True:
                chunk = r.read(1 << 18)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last > 0.3:
                    last = now
                    spd = got / max(1e-6, now - t0)
                    if total:
                        sys.stdout.write(
                            "\r   %-34s %s %5.1f%%  %s / %s  %s/s   "
                            % (label, bar(got, total), got / total * 100,
                               human(got), human(total), human(spd)))
                    else:
                        # 有些 CDN 不给 Content-Length（hf-mirror 就是），
                        # 那就别装模作样显示百分比 —— 直接报已下载量和速度。
                        # 假进度条比没有进度条更糟：看着满格其实才刚开始。
                        sys.stdout.write(
                            "\r   %-34s 已下载 %s  %s/s        "
                            % (label, human(got), human(spd)))
                    sys.stdout.flush()
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        say("")
        say("   %-34s 失败：%s" % (label, str(exc)[:70]))
        _rm(tmp)
        return False

    if got < min_bytes:
        say("")
        say("   %-34s 只下到 %s，明显不对，当失败" % (label, human(got)))
        _rm(tmp)
        return False

    os.replace(tmp, full)
    sys.stdout.write("\r   %-34s %s完成 %s%s\n"
                     % (label, "" if not total else bar(1, 1) + " ",
                        human(got), " " * 14))
    sys.stdout.flush()
    return True


def _rm(p: str) -> None:
    try:
        os.remove(p)
    except OSError:
        pass


# ---------------------------------------------------------------- 各阶段

def stage_models(endpoint: str) -> list[str]:
    failed = []
    say("[1/3] 下载模型（约 1.6 GB，断了下次重跑会接着来）")
    say("      HF 源: %s" % endpoint)
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    for dest, mn, path in FILES:
        if not fetch("%s/%s" % (endpoint, path), dest, mn,
                     os.path.basename(dest)):
            failed.append(dest)

    say("")
    say("      预取 HF 仓库（用于免等待首次识别）")
    say("      · 首次会真的下载；**已经有缓存的会显示 0 字节，那是正常的**")
    say("      · 中间出现的 onnxruntime / Xet 提示只是警告，不影响成败")
    say("      · 每个仓库成不成，看下面每行开头的 OK 还是 !!")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        say("      !! huggingface_hub 不可用：%s" % exc)
        return failed + ["huggingface_hub"]

    for repo, purpose, approx_mb in HF_REPOS:
        if _hf_repo(repo, purpose, endpoint, snapshot_download):
            continue
        failed.append(repo)

    # GigaAM 是俄语主力引擎（这个项目的卖点之一），必须拿到。
    # 以前失败时只打截断的错误、也不换源 —— 在 Mac 上就是这样失败过一次，
    # 而且看不出原因。现在：换另一个 HF 源重试一次，并且把完整错误打出来。
    if not _load_gigaam(endpoint):
        failed.append("gigaam")
    return failed


def _hf_repo(repo, purpose, endpoint, snapshot_download) -> bool:
    """下载一个 HF 仓库；失败时换个源再试一次。"""
    for ep in _endpoint_order(endpoint):
        os.environ["HF_ENDPOINT"] = ep
        try:
            snapshot_download(repo)
            say("      OK  %-44s %s" % (repo, purpose))
            return True
        except Exception as exc:  # noqa: BLE001
            say("      .. %-44s 从 %s 失败：%s"
                % (repo, ep.split("//")[-1], _short(exc)))
    say("      !!  %-44s %s 没下成功" % (repo, purpose))
    return False


def _load_gigaam(endpoint) -> bool:
    """把 GigaAM 拉下来并真正加载一次。失败换源重试。"""
    try:
        import onnx_asr
    except ImportError as exc:
        say("      !! onnx-asr 没装上：%s" % _short(exc))
        return False
    # onnxruntime 的日志级别也在这里再钉一次（环境变量要在 import 前设，
    # 这里补一道，免得被别处提前导入过 onnxruntime 而失效）
    try:
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)   # 3 = 只报 ERROR
    except Exception:  # noqa: BLE001
        pass
    for ep in _endpoint_order(endpoint):
        os.environ["HF_ENDPOINT"] = ep
        try:
            onnx_asr.load_model("gigaam-v3-e2e-rnnt")
            say("      OK  %-44s %s" % ("gigaam-v3-e2e-rnnt", "俄语专用识别"))
            return True
        except Exception as exc:  # noqa: BLE001
            say("      .. gigaam-v3-e2e-rnnt 从 %s 失败：%s"
                % (ep.split("//")[-1], _short(exc)))
    say("      !! gigaam-v3-e2e-rnnt（俄语专用识别）没下成功")
    say("         俄语是这个项目的主力语种，建议搞定它。常见原因：")
    say("         网络抖动 —— 重新跑一次通常就好（已下好的会跳过）。")
    return False


def _endpoint_order(endpoint):
    """先试探测到的那个，再试另一个作为兜底。"""
    other = [u for u, _h in HF_ENDPOINTS if u != endpoint]
    return [endpoint] + other


def _short(exc, n: int = 110) -> str:
    s = str(exc).replace("\n", " ")
    return "%s: %s" % (type(exc).__name__, s[:n])


    return failed


def stage_samples() -> None:
    say("")
    say("[2/3] 生成示例音频（本机语音合成，无第三方版权）")
    script = os.path.join(ROOT, "tools", "benchmarks", "build_sample.py")
    if not os.path.exists(script):
        say("      跳过：找不到 tools/benchmarks/build_sample.py")
        return
    import subprocess
    r = subprocess.run([sys.executable, script], cwd=ROOT,
                       capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode == 0:
        for line in (r.stdout or "").strip().split("\n")[-6:]:
            say("      " + line.strip())
    else:
        say("      跳过（这台机器没有可用的语音合成，不影响使用）")


def stage_check() -> list[str]:
    say("")
    say("[3/3] 自检")
    bad = []
    for m in CHECKS:
        try:
            __import__(m)
            say("      OK   %s" % m)
        except Exception as exc:  # noqa: BLE001
            say("      FAIL %-14s %s" % (m, type(exc).__name__))
            bad.append(m)

    vad = os.path.join(MODELS, "vad", "silero_vad.onnx")
    if not os.path.exists(vad):
        say("      FAIL VAD 模型缺失：models/vad/silero_vad.onnx")
        bad.append("vad")
    else:
        try:
            import sherpa_onnx
            c = sherpa_onnx.VadModelConfig()
            c.silero_vad.model = vad
            c.sample_rate = 16000
            sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=10)
            say("      OK   VAD 模型可加载")
        except Exception as exc:  # noqa: BLE001
            say("      FAIL VAD 加载：%s" % str(exc)[:70])
            bad.append("vad")

    try:
        import tkinter  # noqa: F401
        say("      OK   tkinter（悬浮字幕窗需要）")
    except Exception:  # noqa: BLE001
        say("      FAIL tkinter  —— 订阅窗口起不来")
        if sys.platform == "darwin":
            say("           用 Homebrew 的 Python 的话：brew install python-tk")
        bad.append("tkinter")

    say("")
    say("      Python %s" % sys.version.split()[0])
    return bad


def main() -> int:
    _utf8_stdout()
    ap = argparse.ArgumentParser(description="首次运行引导（第二阶段）")
    ap.add_argument("--stage", default="all",
                    choices=["all", "models", "samples", "check"],
                    help="只跑其中一段（调试用）")
    ap.add_argument("--hf-endpoint", default=None,
                    help="强制指定 HF 源，不设就自动探测")
    ap.add_argument("--force", action="store_true",
                    help="忽略 .bootstrap_done 标记，重新走一遍")
    args = ap.parse_args()

    if os.path.exists(DONE) and not args.force and args.stage == "all":
        return 0

    endpoint = probe_endpoint(args.hf_endpoint)
    rule("=")
    say("  Yasno · 俄语实时双语字幕 —— 首次运行准备")
    say("  要下载约 1.6 GB 模型；中断了直接重跑本窗口，已下好的会跳过。")
    rule("=")

    t0 = time.time()
    failed: list[str] = []

    if args.stage in ("all", "models"):
        failed += stage_models(endpoint)
    if args.stage in ("all", "samples"):
        stage_samples()
    if args.stage in ("all", "check"):
        bad = stage_check()
        failed += [b for b in bad if b not in failed]

    rule("=")
    if failed:
        say("  有 %d 项没成功：%s" % (len(failed), ", ".join(failed[:8])))
        say("")
        say("  多数情况下重跑一次就好（网络抖动）。还是不行的话：")
        say("    · 模型源自动选的，连不上可以强制换：")
        say("        %s tools/bootstrap.py --hf-endpoint https://hf-mirror.com"
            % os.path.basename(sys.executable))
        say("    · 依赖问题：删掉 .venv 目录，重新双击启动脚本")
        rule("=")
        return 1

    # 只有跑完整流程才落标记。否则单独跑 --stage check 会把引导标记成"已完成"，
    # 之后启动时就再也不下载模型了。
    if args.stage == "all":
        with io.open(DONE, "w", encoding="utf-8") as f:
            f.write("ok %s\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    say("  准备完成，用时 %.0f 秒。" % (time.time() - t0))
    rule("=")
    return 0


if __name__ == "__main__":
    sys.exit(main())
