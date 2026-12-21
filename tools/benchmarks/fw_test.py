"""Compare faster-whisper (CTranslate2) against the sherpa-onnx Whisper result.

focus: Chinese decoding quality + built-in language identification.
No audio is played -- file processing only.
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

HERE = r"C:\temp\asr"
GT = "我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。"

REPOS = [
    ("small", "Systran/faster-whisper-small"),
    ("large-v3-turbo", "deepdml/faster-whisper-large-v3-turbo-ct2"),
]

out = []
OUT_PATH = os.path.join(HERE, "fw_out.txt")


def L(s=""):
    print(s, flush=True)
    out.append(s)
    # flush incrementally so partial results survive an interrupt
    try:
        with open(OUT_PATH, "w", encoding="utf-8") as fh:
            fh.write("\n".join(out))
    except OSError:
        pass


def load(path):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    return d, sr


L("### 参照原文")
L(GT)
L()

CLIPS = {}
for n in ("zh.wav", "en.wav"):
    p = os.path.join(HERE, "testaudio", n)
    if os.path.exists(p):
        CLIPS[n] = load(p)

for name, repo in REPOS:
    L("=" * 78)
    L(f"faster-whisper  {name}   ({repo})")
    L("=" * 78)
    try:
        t0 = time.perf_counter()
        model = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=4)
        L(f"  模型加载 {time.perf_counter()-t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        L(f"  加载失败: {type(exc).__name__}: {exc}")
        L()
        continue

    # warm-up
    try:
        segs, _info = model.transcribe(list(CLIPS.values())[0][0][:16000 * 3], beam_size=1, language=None)
        list(segs)
    except Exception as exc:  # noqa: BLE001
        L(f"  预热失败: {exc}")

    for clip, (audio, sr) in CLIPS.items():
        for lang in (None, "zh"):
            t0 = time.perf_counter()
            segs, info = model.transcribe(audio, beam_size=1, language=lang)
            text = "".join(s.text for s in segs).strip()
            dt = time.perf_counter() - t0
            tag = "自动LID" if lang is None else f"强制{lang}"
            L(f"  [{clip} | {tag}] {dt*1000:.0f} ms  RTF={dt/(len(audio)/sr):.3f}")
            L(f"      LID 判定 = {info.language} (p={info.language_probability:.2f})")
            L(f"      {text}")
            L()

    L("  --- beam_size=5 对照（只测中文）---")
    if "zh.wav" in CLIPS:
        audio, sr = CLIPS["zh.wav"]
        t0 = time.perf_counter()
        segs, info = model.transcribe(audio, beam_size=5, language="zh")
        text = "".join(s.text for s in segs).strip()
        dt = time.perf_counter() - t0
        L(f"  [zh.wav | beam5 zh] {dt*1000:.0f} ms  RTF={dt/(len(audio)/sr):.3f}")
        L(f"      {text}")
    L()
    del model

with open(os.path.join(HERE, "fw_out.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
L("(已写入 fw_out.txt)")
