"""M1b: transcription QUALITY + auto language detection across models.

Covers the three target languages as far as test audio is available (zh / en).
"""
import glob
import os
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = r"C:\temp\asr"
SR = 16000
THREADS = 4


def line(s=""):
    print(s, flush=True)


def load(path):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
    return d


CANDIDATES = [
    ("whisper-tiny", "tiny", 0),
    ("whisper-base", "base", 0),
    ("whisper-small", "small", 0),
    ("whisper-medium", "medium", 0),
]

CLIPS = []
for p in sorted(glob.glob(os.path.join(HERE, "testaudio", "*.wav"))):
    CLIPS.append((os.path.basename(p), load(p)))
for p in sorted(glob.glob(os.path.join(HERE, "models", "whisper-tiny", "*.wav"))):
    CLIPS.append(("repo_" + os.path.basename(p), load(p)))

line("=== clips ===")
for n, d in CLIPS:
    line(f"  {n:14s} {len(d)/SR:6.2f} s")
line()


def build(tag, threads, language):
    d = os.path.join(HERE, "models", tag)
    enc = os.path.join(d, f"{tag.split('-')[1]}-encoder.int8.onnx")
    dec = os.path.join(d, f"{tag.split('-')[1]}-decoder.int8.onnx")
    tok = os.path.join(d, f"{tag.split('-')[1]}-tokens.txt")
    if not os.path.exists(enc):
        return None
    kw = dict(encoder=enc, decoder=dec, tokens=tok, num_threads=threads, task="transcribe")
    if language:
        kw["language"] = language
    try:
        return sherpa_onnx.OfflineRecognizer.from_whisper(**kw)
    except TypeError:
        kw.pop("task", None)
        return sherpa_onnx.OfflineRecognizer.from_whisper(**kw)


def rec(recognizer, samples):
    st = recognizer.create_stream()
    st.accept_waveform(SR, samples)
    t0 = time.perf_counter()
    recognizer.decode_stream(st)
    return time.perf_counter() - t0, st.result.text


for tag, short, _ in CANDIDATES:
    d = os.path.join(HERE, "models", tag)
    if not os.path.exists(os.path.join(d, f"{short}-encoder.int8.onnx")):
        line(f"########## {tag}: SKIPPED (not downloaded) ##########")
        line()
        continue

    for lang in ("", "zh", "en"):
        label = lang if lang else "auto-detect"
        r = build(tag, THREADS, lang)
        if r is None:
            continue
        line("=" * 74)
        line(f"{tag}   language={label}   threads={THREADS}")
        line("=" * 74)
        # warmup
        rec(r, CLIPS[0][1])
        for name, samples in CLIPS:
            dt, txt = rec(r, samples)
            line(f"  [{name}] {dt*1000:6.0f} ms  RTF={dt/(len(samples)/SR):.3f}")
            line(f"      -> {txt.strip()}")
        line()
        del r

line("=== M1b done ===")
