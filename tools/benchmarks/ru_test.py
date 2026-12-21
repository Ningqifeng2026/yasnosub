"""Russian + trilingual validation with faster-whisper across model sizes.

No audio is played -- file processing only.
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

HERE = r"C:\temp\asr"
OUT = os.path.join(HERE, "ru_out.txt")
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


MODELS = [
    ("small", "Systran/faster-whisper-small"),
    ("medium", "Systran/faster-whisper-medium"),
    ("large-v3-turbo", "deepdml/faster-whisper-large-v3-turbo-ct2"),
]

CLIPS = []
for name in ("zh.wav", "en.wav", "ru.mp3"):
    p = os.path.join(HERE, "testaudio", name)
    if os.path.exists(p):
        CLIPS.append((name, p))
    else:
        L(f"(缺少 {name})")
L(f"clips: {[c[0] for c in CLIPS]}")
L()

for tag, repo in MODELS:
    L("=" * 78)
    L(f"{tag}   ({repo})")
    L("=" * 78)
    try:
        t0 = time.perf_counter()
        model = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=4)
        L(f"  加载 {time.perf_counter()-t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        L(f"  加载失败: {type(exc).__name__}: {str(exc)[:200]}")
        L()
        continue

    # warm up
    try:
        segs, _ = model.transcribe(CLIPS[0][1], beam_size=1)
        list(segs)
    except Exception as exc:  # noqa: BLE001
        L(f"  预热失败: {exc}")

    for name, path in CLIPS:
        try:
            dur = sf.info(path).duration
        except Exception:  # noqa: BLE001
            dur = 0.0
        for lang in (None, "zh", "en", "ru"):
            label = "自动LID" if lang is None else f"强制{lang}"
            t0 = time.perf_counter()
            segs, info = model.transcribe(path, beam_size=1, language=lang)
            text = "".join(s.text for s in segs).strip()
            dt = time.perf_counter() - t0
            rtf = dt / dur if dur else 0.0
            L(f"  [{name} | {label:7s}] {dt*1000:6.0f} ms  RTF={rtf:.3f}  LID={info.language}({info.language_probability:.2f})")
            L(f"        {text}")
        L()
    del model

L("=== done ===")
