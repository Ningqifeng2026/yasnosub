"""Build a simulated multilingual meeting clip: zh -> en -> ru -> zh, separated by pauses.

Ground truth for each part is known, so this lets us check both segmentation and
language switching. No audio is played.
"""
import os

import numpy as np
import soundfile as sf

HERE = r"C:\temp\asr"
SR = 16000


def load(path):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
    return d.astype(np.float32)


def silence(sec):
    return np.zeros(int(SR * sec), dtype=np.float32)


zh = load(os.path.join(HERE, "testaudio", "zh.wav"))
en = load(os.path.join(HERE, "testaudio", "en.wav"))
ru_full = load(os.path.join(HERE, "testaudio", "ru.mp3"))

# trim the russian part at a quiet point so we do not cut mid-word
RU_SEC = 12.0
ru = ru_full[: int(SR * RU_SEC)]
win = int(SR * 0.05)
best, best_i = None, 0
for i in range(0, len(ru) - win, win):
    rms = float(np.sqrt(np.mean(ru[i : i + win] ** 2)))
    if best is None or rms < best:
        best, best_i = rms, i
# only trim if there is a reasonably quiet spot in the last third
if best_i > len(ru) * 0.66 and best < 0.01:
    ru = ru[:best_i]
    cut = f"trimmed at {best_i/SR:.2f}s (rms={best:.5f})"
else:
    cut = f"kept full {len(ru)/SR:.2f}s (quietest rms={best:.5f})"

parts = [
    ("zh#1", zh),
    ("gap", silence(1.0)),
    ("en#1", en),
    ("gap", silence(1.0)),
    ("ru#1", ru),
    ("gap", silence(1.0)),
    ("zh#2", zh[: int(SR * 6.0)]),
]
mixed = np.concatenate([p[1] for p in parts])
out = os.path.join(HERE, "testaudio", "mixed.wav")
sf.write(out, mixed, SR)

print(f"russian part: {cut}")
print(f"wrote {out}")
print(f"total {len(mixed)/SR:.2f} s")
pos = 0.0
for name, d in parts:
    print(f"  {name:6s} {pos:6.2f}s -> {pos+len(d)/SR:6.2f}s  ({len(d)/SR:5.2f}s)")
    pos += len(d) / SR
print()
print("GROUND TRUTH")
print(" zh#1 : 我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。")
print(" en#1 : Today we will cover three topics. First, project progress. Second, budget adjustments. Third, staffing arrangements. Please review the material first, and we will go through each item shortly.")
print(" ru#1 : Это набор голосовых аудиоданных, который можно использовать для обучения систем искусственного интеллекта. ...")
print(" zh#2 : 我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。")
