"""M2c: characterize faster-whisper cost vs audio length.

Separates the fixed 30s-encoder cost from the length-dependent decoder cost, and
quantifies what auto language detection (LID) adds on top.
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
OUT = os.path.join(HERE, "m2c_out.txt")
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


def load(p):
    d, sr = sf.read(p, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
    return d.astype(np.float32)


src = load(os.path.join(HERE, "testaudio", "en.wav"))
pool = np.tile(src, 4)

DURATIONS = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 30.0]

model = WhisperModel("Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4)
L("=== M2c: faster-whisper 耗时 vs 音频长度 (whisper-small int8, 4 线程) ===")
L()

# warm up
s, _ = model.transcribe(pool[: SR * 2], beam_size=1, language="en")
list(s)

L(f"{'时长':>7} {'强制en':>9} {'RTF':>7} {'自动LID':>9} {'RTF':>7} {'LID':>5} {'LID开销':>8}")
L("-" * 62)
rows = []
for dur in DURATIONS:
    a = pool[: int(SR * dur)]

    best_forced = None
    for _ in range(2):
        t0 = time.perf_counter()
        s, _ = model.transcribe(a, beam_size=1, language="en")
        list(s)
        dt = time.perf_counter() - t0
        best_forced = dt if best_forced is None else min(best_forced, dt)

    t0 = time.perf_counter()
    s, info = model.transcribe(a, beam_size=1, language=None)
    list(s)
    dt_auto = time.perf_counter() - t0

    rows.append((dur, best_forced, dt_auto))
    L(f"{dur:>6.1f}s {best_forced:>8.2f}s {best_forced/dur:>7.2f} {dt_auto:>8.2f}s "
      f"{dt_auto/dur:>7.2f} {info.language:>5} {dt_auto-best_forced:>7.2f}s")

L()
L("=== 线性拟合 耗时 = a + b*时长（强制语言，用于分离固定/可变成本）===")
x = np.array([r[0] for r in rows], dtype=np.float64)
y = np.array([r[1] for r in rows], dtype=np.float64)
b, a = np.polyfit(x, y, 1)
L(f"  固定开销 a = {a:.2f} s   （与音频长度无关，= 30s 编码器的代价）")
L(f"  可变系数 b = {b:.3f} s/秒（解码器随长度增长的部分）")
L(f"  推论：RTF = a/时长 + b ；时长 →∞ 时 RTF ≈ {b:.3f}")
L()
L("  推导出的等效 RTF：")
for dur in (1.0, 2.0, 3.0, 5.0, 10.0, 30.0):
    L(f"    {dur:>5.1f}s 音频 -> {a + b*dur:>6.2f}s  RTF={(a+b*dur)/dur:>6.2f}   (+LID约+{rows[-1][2]-rows[-1][1]:.1f}s)")
