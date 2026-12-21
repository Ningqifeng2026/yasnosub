# -*- coding: utf-8 -*-
"""生成示例音频 —— 全部由本机语音合成，不含任何第三方版权音频。

为什么不用现成的公开数据集？
    之前测试用的 testaudio/ru.mp3 来自公开俄语数据集，许可为 CC-BY-NC-ND-4.0，
    与 GPL-3.0 不兼容，**不能随仓库分发**。所以发行包里放的是本脚本合成出来的
    自产音频，随便你怎么用。

语音后端（都用系统自带，无需装任何东西）：
    Windows : SAPI（System.Speech）—— 中文 Microsoft Huihui / 英文 Microsoft Zira
    macOS   : 系统自带的 say + afconvert —— Ting-Ting / Samantha / Milena

产物（16 kHz 单声道 WAV，放在 sampleaudio/）：
    zh.wav       中文一段（会议场景）
    en.wav       英文一段（同一段话）
    ru.wav       俄文一段（仅当系统有俄语语音时才生成）
    mixed.wav    zh -> en -> [ru] -> zh短 拼成的模拟会议，用来演示混语种切换

用法：
    python tools/benchmarks/build_sample.py            # 缺什么补什么
    python tools/benchmarks/build_sample.py --force    # 全部重新合成
    python tools/benchmarks/build_sample.py --out DIR  # 换个输出目录

合成结果每次都不会逐位相同（语音引擎本身有抖动），所以 ground truth 写在
下面 GT 里，文件名固定，脚本可重复运行。
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import wave

SR = 16000  # 采样率：和识别模型对齐，避免运行时再重采样

GT_ZH = ("我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，"
         "第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。")
GT_EN = ("Today we will cover three topics. First, project progress. "
         "Second, budget adjustments. Third, staffing arrangements. "
         "Please review the material first, and we will go through each item shortly.")
GT_RU = ("Сегодня мы обсудим три вопроса: сроки проекта, бюджет "
         "и распределение задач. Пожалуйста, сначала посмотрите материалы.")

# 每种语言：候选语音名（按优先级）、台词
LANGS = {
    "zh": {"voices": ["Ting-Ting", "Tingting", "Sinji", "Meijia"],
           "culture": "zh", "text": GT_ZH, "label": "中文"},
    "en": {"voices": ["Samantha", "Alex", "Ava", "Allison", "Kathy"],
           "culture": "en", "text": GT_EN, "label": "英文"},
    "ru": {"voices": ["Milena", "Yuri", "Katya"],
           "culture": "ru", "text": GT_RU, "label": "俄文"},
}

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DEFAULT_OUT = os.path.join(ROOT, "sampleaudio")


# ---------------------------------------------------------------- 工具

def log(msg: str = "") -> None:
    print(msg, flush=True)


def _read_wav_mono(path: str, sr: int = SR):
    """读任意位深/声道数的 WAV，返回 16k 单声道 int16 列表。"""
    import numpy as np
    import soundfile as sf

    data, got = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if got != sr:
        n = int(round(len(mono) * sr / got))
        idx = np.linspace(0, len(mono) - 1, n)
        mono = np.interp(idx, np.arange(len(mono)), mono).astype("float32")
    peak = float(abs(mono).max()) if len(mono) else 0.0
    if peak > 0:
        mono = mono / peak * 0.85  # 统一响度，免得某一段特别小
    return (mono * 32767.0).astype("int16")


def _write_wav(path: str, samples, sr: int = SR) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(samples.tobytes())


# ---------------------------------------------------------------- Windows

def _win_voices() -> dict[str, str]:
    """返回 {文化前缀: 语音名}，例如 {'zh': 'Microsoft Huihui Desktop'}。"""
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$s.GetInstalledVoices()|%{$i=$_.VoiceInfo;"
        "Write-Output ($i.Culture.Name + '|' + $i.Name)}"
    )
    # 用 -EncodedCommand 传 UTF-16LE base64：彻底绕开 PS 5.1 对无 BOM 脚本
    # 按 GBK 解读、把引号和中文全毁掉的老问题。
    b64 = ps.encode("utf-16-le")
    import base64
    enc = base64.b64encode(b64).decode("ascii")
    out = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
        capture_output=True, text=True, timeout=90,
    )
    found: dict[str, str] = {}
    for line in out.stdout.splitlines():
        line = line.strip()
        if "|" not in line:
            continue
        culture, _, name = line.partition("|")
        found.setdefault(culture.split("-")[0].lower(), name)
    return found


def synth_windows(text: str, voice: str, out_wav: str) -> bool:
    ps = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice({voice!r})
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(
    16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile({out_wav!r}, $fmt)
$s.Speak({text!r})
$s.Dispose()
"""
    import base64
    enc = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive",
                        "-EncodedCommand", enc],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0 or not os.path.exists(out_wav):
        log(f"     SAPI 失败: {r.stderr.strip()[:200]}")
        return False
    return True


# ---------------------------------------------------------------- macOS

def _mac_voices() -> dict[str, str]:
    """返回 {语言前缀: 语音名}，解析 say -v '?' 的输出。"""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True)
    found: dict[str, str] = {}
    for line in out.stdout.splitlines():
        # 形如: "Ting-Ting           zh_CN    # 您好，我叫Ting-Ting。"
        head = line.split("#")[0].strip()
        parts = head.split()
        if len(parts) < 2:
            continue
        name_tokens, locale = parts[:-1], parts[-1]
        if "_" not in locale:
            continue
        lang, _, region = locale.partition("_")
        key = f"{lang.lower()}_{region.upper()}"
        found.setdefault(key, " ".join(name_tokens))
        found.setdefault(lang.lower(), " ".join(name_tokens))
    return found


def synth_macos(text: str, voice: str, out_wav: str) -> bool:
    aiff = out_wav + ".aiff"
    try:
        r = subprocess.run(["say", "-v", voice, "-o", aiff, text],
                           capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not os.path.exists(aiff):
            log(f"     say 失败: {r.stderr.strip()[:200]}")
            return False
        # afconvert 把 aiff 转成 16k 单声道 16bit wav
        r = subprocess.run(
            ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, out_wav],
            capture_output=True, text=True, timeout=120,
        )
        if r.returncode != 0 or not os.path.exists(out_wav):
            log(f"     afconvert 失败: {r.stderr.strip()[:200]}")
            return False
    finally:
        if os.path.exists(aiff):
            try:
                os.remove(aiff)
            except OSError:
                pass
    return True


# ---------------------------------------------------------------- 主流程

def pick_backend():
    system = platform.system()
    if system == "Windows":
        return "windows", _win_voices()
    if system == "Darwin":
        if not shutil.which("say"):
            return None, {}
        return "macos", _mac_voices()
    return None, {}


def synthesize_all(out_dir: str, force: bool) -> dict[str, str]:
    backend, voices = pick_backend()
    if backend is None:
        log("  × 没有找到可用的语音合成后端（只支持 Windows SAPI 和 macOS say）。")
        log("    这没关系：下面会用仓库里已有的示例音频，或者你自己放音频进 sampleaudio/。")
        return {}

    log(f"  语音后端: {backend}")
    made: dict[str, str] = {}

    for code, spec in LANGS.items():
        dest = os.path.join(out_dir, f"{code}.wav")
        if os.path.exists(dest) and not force:
            log(f"     {code}: 已存在，跳过（--force 可重新合成）")
            made[code] = dest
            continue

        voice = None
        if backend == "windows":
            voice = voices.get(spec["culture"])
            if voice is None:
                # 退一步：按候选名硬找
                for cand in spec["voices"]:
                    if cand in voices.values():
                        voice = cand
                        break
        else:
            # mac 的语音表同时按 "ru" 和 "ru_RU" 两个键存了，随便命中哪个都行
            voice = voices.get(spec["culture"])
            if voice is None:
                for key, val in voices.items():
                    if key.startswith(spec["culture"]):
                        voice = val
                        break

        if voice is None:
            log(f"     {code}: 这台机器没有装{spec['label']}语音，跳过")
            log("         mac 上加语音：系统设置 → 辅助功能 → 朗读内容 → 系统声音 → 管理声音")
            continue

        log(f"     {code}: 用 {voice} 合成 ...")
        ok = (synth_windows if backend == "windows" else synth_macos)(
            spec["text"], voice, dest)
        if ok and backend == "macos":
            # say 写出来的采样率不定，统一成 16k
            try:
                _write_wav(dest, _read_wav_mono(dest))
            except Exception as exc:  # noqa: BLE001
                log(f"         重采样失败（不影响使用）: {exc}")
        if ok:
            made[code] = dest

    if not made:
        # 一个都没合成出来也别让脚本失败
        for code in LANGS:
            alt = os.path.join(out_dir, f"{code}.wav")
            if os.path.exists(alt):
                made[code] = alt
        return made

    # ---- 拼一条混合语种片段：zh -> en -> [ru] -> zh(短) ----
    import numpy as np

    gap = np.zeros(int(0.8 * SR), dtype=np.int16)
    order = [c for c in ("zh", "en", "ru") if c in made]
    parts = []
    log("  拼接 mixed.wav :")
    pos = 0.0
    for code in order:
        seg = _read_wav_mono(made[code])
        parts += [seg, gap]
        log(f"     {LANGS[code]['label']:4s} {pos:6.2f}s -> "
            f"{pos + len(seg) / SR:6.2f}s")
        pos += (len(seg) + len(gap)) / SR
    if "zh" in made:
        tail = _read_wav_mono(made["zh"])[: 8 * SR]  # 尾部再来一小段中文
        parts.append(tail)
        log(f"     中文(短) {pos:6.2f}s -> {pos + len(tail) / SR:6.2f}s")

    mixed = np.concatenate(parts)
    dest = os.path.join(out_dir, "mixed.wav")
    _write_wav(dest, mixed)
    log(f"     -> mixed.wav  {len(mixed) / SR:.2f}s")

    return made


def write_ground_truth(out_dir: str, made: dict[str, str]) -> None:
    """把台词写进 README，方便对照识别结果打分。"""
    lines = [
        "# sampleaudio —— 示例音频（自产，无第三方版权）",
        "",
        "这些音频由 `tools/benchmarks/build_sample.py` 用**本机语音合成**生成，",
        "不含任何第三方数据集音频。随便用。",
        "",
        "| 文件 | 语言 | 时长 |",
        "| --- | --- | --- |",
    ]
    for code in ("zh", "en", "ru", "mixed"):
        p = os.path.join(out_dir, f"{code}.wav")
        if not os.path.exists(p):
            continue
        with wave.open(p, "rb") as w:
            dur = w.getnframes() / float(w.getframerate())
        label = {"zh": "中文", "en": "英文", "ru": "俄文",
                 "mixed": "混合（中→英→俄→中）"}[code]
        lines.append(f"| `{code}.wav` | {label} | {dur:.1f}s |")
    lines += ["", "## Ground truth（对照用）", ""]
    if "zh" in made:
        lines += ["**中文 `zh.wav`**", "", f"> {GT_ZH}", ""]
    if "en" in made:
        lines += ["**英文 `en.wav`**", "", f"> {GT_EN}", ""]
    if "ru" in made:
        lines += ["**俄文 `ru.wav`**", "", f"> {GT_RU}", ""]
    lines += [
        "`mixed.wav` 就是上面几段按 中文 → 英文 → 俄文 → 中文 的顺序拼起来的，",
        "段与段之间留 0.8 秒静音，用来验证语种自动切换。",
        "",
        "## 用别的音频",
        "",
        "想试自己的材料，直接：",
        "",
        "```bash",
        "python live_subtitle.py --file 你的音频.wav --realtime",
        "```",
        "",
        "支持 wav / mp3 / flac / m4a（能解码多长就解多长）。",
    ]
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成示例音频（本机合成，无第三方版权）")
    ap.add_argument("--out", default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--force", action="store_true", help="已存在也重新合成")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log("=== 生成示例音频 ===")
    made = synthesize_all(args.out, args.force)

    if not made:
        log("")
        log("  没有生成任何音频。你可以自己丢几个 wav/mp3 到这个目录：")
        log(f"     {args.out}")
        log("  然后用 --file 指过去就行。")
        return 1

    write_ground_truth(args.out, made)
    log("")
    log(f"完成 -> {args.out}")
    for name in sorted(os.listdir(args.out)):
        if name.endswith(".wav"):
            p = os.path.join(args.out, name)
            log(f"   {name:12s} {os.path.getsize(p) / 1024:7.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
