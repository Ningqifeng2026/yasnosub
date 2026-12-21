"""Trilingual validation (zh/en/ru) with faster-whisper, decoding audio ourselves.

Works around the faster-whisper 1.2.1 / PyAV 19 incompatibility by never passing a
file path to transcribe(): we decode to a numpy array first.
No audio is played -- file processing only.
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

HERE = r"C:\temp\asr"
SR = 16000
OUT = os.path.join(HERE, "tri_out.txt")
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


def decode(path):
    """-> mono float32 @16kHz. soundfile first, PyAV fallback."""
    src_sr = SR
    arr = None
    try:
        d, src_sr = sf.read(path, dtype="float32", always_2d=False)
        if d.ndim > 1:
            d = d.mean(axis=1)
        arr = d.astype(np.float32)
        L(f"    (decoded by soundfile: {src_sr} Hz)")
    except Exception as exc:  # noqa: BLE001
        L(f"    (soundfile failed: {type(exc).__name__}, using PyAV)")
        import av

        with av.open(path) as container:
            stream = container.streams.audio[0]
            src_sr = stream.rate
            chunks = []
            for frame in container.decode(stream):
                a = frame.to_ndarray()
                if a.dtype == np.int16:
                    a = a.astype(np.float32) / 32768.0
                elif a.dtype == np.int32:
                    a = a.astype(np.float32) / 2147483648.0
                else:
                    a = a.astype(np.float32)
                if a.ndim > 1:
                    a = a.mean(axis=0)
                chunks.append(a)
            arr = np.concatenate(chunks)
        L(f"    (decoded by PyAV: {src_sr} Hz, {arr.dtype})")

    if src_sr != SR:
        n = int(round(len(arr) * SR / src_sr))
        arr = np.interp(np.linspace(0, len(arr) - 1, n), np.arange(len(arr)), arr).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    return arr, peak


CLIPS = []
for name in ("zh.wav", "en.wav", "ru.mp3"):
    p = os.path.join(HERE, "testaudio", name)
    if not os.path.exists(p):
        continue
    L(f"decoding {name} ...")
    a, pk = decode(p)
    L(f"  {name}: {len(a)/SR:.2f} s @16k  peak={pk:.4f}")
    CLIPS.append((name, a, name.split(".")[0]))
L()

MODELS = [
    ("small", "Systran/faster-whisper-small"),
    ("large-v3-turbo", "deepdml/faster-whisper-large-v3-turbo-ct2"),
    ("medium", "Systran/faster-whisper-medium"),
]

for tag, repo in MODELS:
    L("=" * 78)
    L(f"{tag}   ({repo})")
    L("=" * 78)
    try:
        t0 = time.perf_counter()
        model = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=4)
        L(f"  加载 {time.perf_counter()-t0:.1f} s")
    except Exception as exc:  # noqa: BLE001
        L(f"  加载失败: {type(exc).__name__}: {str(exc)[:180]}")
        L()
        continue

    try:
        segs, _ = model.transcribe(CLIPS[0][1], beam_size=1)
        list(segs)
    except Exception as exc:  # noqa: BLE001
        L(f"  预热失败: {exc}")

    for name, audio, native in CLIPS:
        dur = len(audio) / SR
        for lang in (None, native):
            label = "自动LID" if lang is None else f"强制{lang}"
            t0 = time.perf_counter()
            segs, info = model.transcribe(audio, beam_size=1, language=lang)
            text = "".join(s.text for s in segs).strip()
            dt = time.perf_counter() - t0
            L(f"  [{name} | {label:7s}] {dt*1000:6.0f} ms  RTF={dt/dur:.3f}  LID={info.language}({info.language_probability:.2f})")
            L(f"        {text}")
        L()
    del model

L("=== tri_out done ===")
