"""M1 benchmark: measure real ASR latency/RTF on this CPU with sherpa-onnx Whisper.

Answers the core question: can ASR keep up with a 5s end-to-end budget?
"""
import glob
import inspect
import os
import sys
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = r"C:\temp\asr"
TARGET_SR = 16000


def line(s=""):
    print(s, flush=True)


def load_wav(path):
    data, sr = sf.read(path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != TARGET_SR:
        n = int(round(len(data) * TARGET_SR / sr))
        idx = np.linspace(0, len(data) - 1, n)
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    return data


def pad_to(data, seconds):
    need = int(seconds * TARGET_SR)
    if len(data) >= need:
        return data[:need]
    reps = int(np.ceil(need / max(len(data), 1)))
    return np.tile(data, reps)[:need]


line("=== sherpa-onnx version / API ===")
line(f"sherpa_onnx file: {sherpa_onnx.__file__}")
try:
    sig = inspect.signature(sherpa_onnx.OfflineRecognizer.from_whisper)
    line("from_whisper params: " + ", ".join(sig.parameters))
except Exception as exc:  # noqa: BLE001
    line(f"introspect failed: {exc}")
line()

MODELS = {
    "whisper-tiny(int8)": dict(
        d=os.path.join(HERE, "models", "whisper-tiny"),
        enc="tiny-encoder.int8.onnx",
        dec="tiny-decoder.int8.onnx",
        tok="tiny-tokens.txt",
    ),
    "whisper-small(int8)": dict(
        d=os.path.join(HERE, "models", "whisper-small"),
        enc="small-encoder.int8.onnx",
        dec="small-decoder.int8.onnx",
        tok="small-tokens.txt",
    ),
}

CLIPS = {}
for p in sorted(glob.glob(os.path.join(HERE, "testaudio", "*.wav"))):
    CLIPS[os.path.basename(p)] = load_wav(p)
for p in sorted(glob.glob(os.path.join(HERE, "models", "whisper-tiny", "*.wav"))):
    CLIPS["tiny_" + os.path.basename(p)] = load_wav(p)

line("=== test clips ===")
for k, v in CLIPS.items():
    line(f"  {k:14s} {len(v)/TARGET_SR:6.2f} s")
line()


def build(cfg, threads, lang):
    """Try a few call signatures so this works across sherpa-onnx versions."""
    common = dict(
        encoder=os.path.join(cfg["d"], cfg["enc"]),
        decoder=os.path.join(cfg["d"], cfg["dec"]),
        tokens=os.path.join(cfg["d"], cfg["tok"]),
        num_threads=threads,
    )
    attempts = [
        dict(common, language=lang, task="transcribe"),
        dict(common, language=lang),
        dict(common),
    ]
    last = None
    for kw in attempts:
        try:
            return sherpa_onnx.OfflineRecognizer.from_whisper(**kw)
        except TypeError as exc:
            last = exc
    raise last


def run(rec, samples):
    st = rec.create_stream()
    st.accept_waveform(TARGET_SR, samples)
    t0 = time.perf_counter()
    rec.decode_stream(st)
    dt = time.perf_counter() - t0
    return dt, st.result.text


results = []
for name, cfg in MODELS.items():
    if not os.path.exists(os.path.join(cfg["d"], cfg["enc"])):
        line(f"--- {name}: NOT DOWNLOADED, skip ---")
        continue

    for threads in (4, 8, 10):
        line("=" * 72)
        line(f"MODEL {name}   threads={threads}")
        line("=" * 72)
        try:
            rec = build(cfg, threads, "en")
        except Exception as exc:  # noqa: BLE001
            line(f"  build failed: {type(exc).__name__}: {exc}")
            break

        # warm-up (avoid counting model-load / first-call overhead)
        try:
            run(rec, pad_to(CLIPS.get("en.wav", np.zeros(TARGET_SR)), 5.0))
        except Exception as exc:  # noqa: BLE001
            line(f"  warmup failed: {exc}")
            break

        # the operationally relevant measurement: cost of ONE 30s whisper window
        audio30 = pad_to(CLIPS.get("en.wav", np.zeros(TARGET_SR)), 30.0)
        dts = []
        for _ in range(3):
            dt, txt = run(rec, audio30)
            dts.append(dt)
        best30 = min(dts)
        line(f"  30s window : {best30*1000:7.0f} ms  (best of 3)  RTF={best30/30:.3f}")

        # short chunk: does sherpa-onnx avoid padding to 30s?
        for secs in (3.0, 5.0, 10.0):
            audio = pad_to(CLIPS.get("en.wav", np.zeros(TARGET_SR)), secs)
            dt, _ = run(rec, audio)
            line(f"  {secs:4.0f}s window : {dt*1000:7.0f} ms   RTF={dt/secs:.3f}")

        results.append((name, threads, best30))
        line()
        del rec

line("=" * 72)
line("SUMMARY: cost of one 30s whisper window (lower is better)")
line("=" * 72)
for name, threads, best in results:
    line(f"  {name:22s} threads={threads:2d}  {best*1000:7.0f} ms")
line()
line("NOTE: whisper always processes a padded 30s window, so this is the")
line("      per-chunk cost floor for any chunked realtime setup.")
line()
line("=== M1 benchmark done ===")
